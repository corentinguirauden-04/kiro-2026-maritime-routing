"""Tests unitaires validant l'infrastructure d'optimisation KIRO 2026."""

import ast
import json
import random
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from src.core.interface import CheckResult, ProblemAdapter
from src.core.manager import SolutionManager
from src.meta.alns import ALNS, ALNSConfig
from src.meta.cpsat_utils import cpsat_lns, solve_cpsat_with_callback
from src.meta.mip_utils import fix_and_optimize, solve_mip_with_callback
from src.meta.pool import ColumnPool
from src.meta.set_partitioning import solve_set_partitioning
from src.meta.simulated_annealing import SAConfig, SimulatedAnnealing
from src.meta.vnd import run_vnd
from scripts.autopilot import InstanceTracker, run_autopilot_loop, select_next_instance
from scripts.benchmark import run_benchmark_trial
from scripts.export_code import build_minimal_package
from scripts.merge_solutions import merge_directory
from scripts.profile_solver import profile_callable
from scripts.run_batch import invoke_solver
from scripts.ssh_x import (
    get_candidate_hosts,
    normalize_host,
    parse_probe_output,
)


@dataclass
class _ToyInstance:
    target: list[int]


@dataclass
class _ToySolution:
    values: list[int]


class _ToyAdapter(ProblemAdapter[_ToyInstance, _ToySolution]):
    """Adaptateur jouet JSON où le coût est la distance L1 vers un vecteur cible."""

    solution_extension = ".json"

    def load_instance(self, instance_path: Path) -> _ToyInstance:
        data = json.loads(instance_path.read_text(encoding="utf-8"))
        return _ToyInstance(target=data["target"])

    def write_solution(
        self, instance: _ToyInstance, solution: _ToySolution, output_path: Path
    ) -> None:
        output_path.write_text(
            json.dumps({"values": solution.values}), encoding="utf-8"
        )

    def read_solution(self, instance: _ToyInstance, solution_path: Path) -> _ToySolution:
        data = json.loads(solution_path.read_text(encoding="utf-8"))
        return _ToySolution(values=list(data["values"]))

    def check_solution(
        self, instance: _ToyInstance, solution: _ToySolution
    ) -> CheckResult:
        if len(solution.values) != len(instance.target):
            return CheckResult(False, float("inf"), "Longueur invalide")
        if any(v < 0 for v in solution.values):
            return CheckResult(False, float("inf"), "Valeur négative interdite")
        cost = float(
            sum(abs(a - b) for a, b in zip(solution.values, instance.target))
        )
        return CheckResult(True, cost)


class TestSolutionManager(unittest.TestCase):
    """Vérifie la persistance monotone, l'extension automatique et le warm-start."""

    def test_monotone_acceptance_extension_and_load_best(self) -> None:
        adapter = _ToyAdapter()
        instance = _ToyInstance(target=[10, 20, 30])

        with tempfile.TemporaryDirectory() as tmp:
            best_dir = Path(tmp)
            manager = SolutionManager(adapter, instance, "toy_01", best_dir)
            self.assertEqual(manager.best_path.suffix, ".json")
            self.assertEqual(manager.current_best_cost(), float("inf"))
            self.assertIsNone(manager.load_best())

            # Première solution faisable acceptée.
            accepted, res = manager.submit(_ToySolution([5, 20, 30]), "baseline")
            self.assertTrue(accepted)
            self.assertTrue(res.feasible)
            self.assertAlmostEqual(res.cost, 5.0)
            self.assertAlmostEqual(manager.current_best_cost(), 5.0)

            loaded, loaded_cost = manager.load_best_with_cost()
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.values, [5, 20, 30])
            self.assertAlmostEqual(loaded_cost, 5.0)

            meta = json.loads(manager.meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["solver"], "baseline")
            self.assertAlmostEqual(meta["cost"], 5.0)

            # Solution infaisable rejetée sans altérer le record.
            accepted, res = manager.submit(_ToySolution([-1, 20, 30]), "bad_solver")
            self.assertFalse(accepted)
            self.assertFalse(res.feasible)
            self.assertAlmostEqual(manager.current_best_cost(), 5.0)

            # Solution faisable mais plus chère rejetée.
            accepted, res = manager.submit(_ToySolution([0, 20, 30]), "worse_solver")
            self.assertFalse(accepted)
            self.assertTrue(res.feasible)
            self.assertAlmostEqual(manager.current_best_cost(), 5.0)

            # Solution strictement meilleure promue atomiquement.
            accepted, res = manager.submit(_ToySolution([10, 20, 29]), "alns")
            self.assertTrue(accepted)
            self.assertAlmostEqual(res.cost, 1.0)
            self.assertAlmostEqual(manager.current_best_cost(), 1.0)
            meta = json.loads(manager.meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["solver"], "alns")

            # Aucun fichier temporaire résiduel ne doit subsister.
            leftovers = [p.name for p in best_dir.iterdir() if p.name.startswith(".tmp_")]
            self.assertEqual(leftovers, [])

    def test_merge_directory_keeps_strictly_better_valid_solutions(self) -> None:
        adapter = _ToyAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            best_dir = root / "best"
            cand_dir = root / "candidates"
            data_dir.mkdir()
            best_dir.mkdir()
            cand_dir.mkdir()

            inst_a = data_dir / "inst_a.json"
            inst_b = data_dir / "inst_b.json"
            inst_a.write_text(json.dumps({"target": [10, 10]}), encoding="utf-8")
            inst_b.write_text(json.dumps({"target": [5, 5]}), encoding="utf-8")

            # Records initiaux : coût 6 sur inst_a, coût 2 sur inst_b.
            mgr_a = SolutionManager(adapter, adapter.load_instance(inst_a), "inst_a", best_dir)
            mgr_b = SolutionManager(adapter, adapter.load_instance(inst_b), "inst_b", best_dir)
            mgr_a.submit(_ToySolution([7, 7]), "baseline")
            mgr_b.submit(_ToySolution([4, 4]), "baseline")

            # Candidats : meilleur (coût 1) sur inst_a, pire (coût 4) sur inst_b.
            (cand_dir / "inst_a.json").write_text(json.dumps({"values": [10, 9]}), encoding="utf-8")
            (cand_dir / "inst_b.json").write_text(json.dumps({"values": [3, 3]}), encoding="utf-8")

            promoted, skipped, invalid = merge_directory(
                candidate_dir=cand_dir,
                adapter=adapter,
                instance_paths=[inst_a, inst_b],
                best_dir=best_dir,
                source_label="teammate",
            )
            self.assertEqual((promoted, skipped, invalid), (1, 1, 0))
            self.assertAlmostEqual(mgr_a.current_best_cost(), 1.0)
            self.assertAlmostEqual(mgr_b.current_best_cost(), 2.0)


class TestALNS(unittest.TestCase):
    """Vérifie la convergence et la monotonie des callbacks du moteur ALNS."""

    def test_alns_improves_solution_and_fires_callbacks(self) -> None:
        target = [3, 7, 2, 9, 5, 1]

        def destroy_one(state: list[int], rng: random.Random) -> list[int]:
            idx = rng.randrange(len(state))
            state[idx] = -1
            return state

        def repair_random(state: list[int], rng: random.Random) -> list[int]:
            for idx, val in enumerate(state):
                if val == -1:
                    state[idx] = rng.randint(0, 10)
            return state

        def cost_fn(state: list[int]) -> float:
            return float(sum(abs(a - b) for a, b in zip(state, target)))

        recorded_costs: list[float] = []
        engine = ALNS(
            destroy_ops=[destroy_one],
            repair_ops=[repair_random],
            cost_fn=cost_fn,
            clone_fn=list,
            config=ALNSConfig(time_limit=0.15, segment_size=20, seed=7),
            on_new_best=lambda _sol, cost: recorded_costs.append(cost),
        )

        initial = [10, 0, 10, 0, 10, 10]
        initial_cost = cost_fn(initial)
        best_sol, best_cost = engine.run(initial)

        self.assertLess(best_cost, initial_cost)
        self.assertAlmostEqual(best_cost, cost_fn(best_sol))
        self.assertGreaterEqual(len(recorded_costs), 2)
        for earlier, later in zip(recorded_costs, recorded_costs[1:]):
            self.assertLess(later, earlier)


class TestSimulatedAnnealing(unittest.TestCase):
    """Vérifie le Recuit Simulé incrémental sur un problème de séquencement jouet."""

    def test_incremental_sa_reaches_low_cost(self) -> None:
        # Minimiser le nombre d'inversions (tri d'une permutation via swaps élémentaires).
        def cost_fn(perm: list[int]) -> float:
            return float(sum(abs(val - idx) for idx, val in enumerate(perm)))

        def propose_swap(
            perm: list[int], rng: random.Random
        ) -> tuple[tuple[int, int], float]:
            i, j = rng.sample(range(len(perm)), 2)
            old_contrib = abs(perm[i] - i) + abs(perm[j] - j)
            new_contrib = abs(perm[j] - i) + abs(perm[i] - j)
            return (i, j), float(new_contrib - old_contrib)

        def apply_swap(perm: list[int], move: tuple[int, int]) -> None:
            i, j = move
            perm[i], perm[j] = perm[j], perm[i]

        initial = [7, 6, 5, 4, 3, 2, 1, 0]
        sa = SimulatedAnnealing(
            propose_move=propose_swap,
            apply_move=apply_swap,
            cost_fn=cost_fn,
            clone_fn=list,
            config=SAConfig(time_limit=0.15, reheat_stagnation_iters=200, seed=11),
        )
        best_perm, best_cost = sa.run(initial)
        self.assertAlmostEqual(best_cost, 0.0)
        self.assertEqual(best_perm, [0, 1, 2, 3, 4, 5, 6, 7])


class TestExactAndMatheuristicUtils(unittest.TestCase):
    """Vérifie Set Partitioning, Gurobi callbacks/Fix-and-Optimize et OR-Tools CP-SAT."""

    def test_exact_partition_and_incumbent_callback(self) -> None:
        items = [1, 2, 3, 4]
        pool = {
            frozenset([1, 2]): (10.0, "route_12"),
            frozenset([3, 4]): (12.0, "route_34"),
            frozenset([1, 2, 3]): (20.0, "route_123"),
            frozenset([4]): (5.0, "route_4"),
            frozenset([1]): (8.0, "route_1"),
            frozenset([2, 3, 4]): (11.0, "route_234"),
        }
        incumbents: list[tuple[list[str], float]] = []

        try:
            obj, chosen = solve_set_partitioning(
                items=items,
                pool=pool,
                time_limit=10.0,
                covering=False,
                mip_start_subsets=[frozenset([1, 2]), frozenset([3, 4])],
                on_incumbent=lambda payloads, val: incumbents.append((payloads, val)),
            )
        except Exception as exc:
            if "license" in str(exc).lower() or "gurobi" in type(exc).__name__.lower():
                self.skipTest(f"Licence Gurobi indisponible : {exc}")
            raise

        self.assertAlmostEqual(obj, 19.0)
        self.assertEqual(set(chosen), {"route_1", "route_234"})
        self.assertGreaterEqual(len(incumbents), 1)

    def test_gurobi_callback_and_fix_and_optimize(self) -> None:
        try:
            import gurobipy as gp
            from gurobipy import GRB

            model = gp.Model("toy_mip")
            x = {i: model.addVar(vtype=GRB.BINARY, obj=float(i + 1), name=f"x_{i}") for i in range(6)}
            model.addConstr(gp.quicksum(x.values()) >= 3)
            model.update()

            incumbents: list[float] = []
            obj, sol = solve_mip_with_callback(
                model=model,
                extract_incumbent=lambda get: {i: get(v) for i, v in x.items()},
                on_incumbent=lambda _s, val: incumbents.append(val),
                time_limit=5.0,
            )
            self.assertAlmostEqual(obj, 6.0)  # 1 + 2 + 3
            self.assertIsNotNone(sol)
            self.assertGreaterEqual(len(incumbents), 1)

            # Test Fix-and-Optimize en partant d'une solution sous-optimale (indices 3, 4, 5 -> coût 15).
            initial_vals = {0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0, 4: 1.0, 5: 1.0}
            neighborhoods = [[0, 3], [1, 4], [2, 5]]
            f_obj, f_vals = fix_and_optimize(
                model=model,
                decision_vars=x,
                initial_values=initial_vals,
                neighborhood_generator=lambda it: neighborhoods[it % len(neighborhoods)],
                time_limit=0.5,
                subproblem_time_limit=0.2,
            )
            self.assertAlmostEqual(f_obj, 6.0)
            self.assertEqual(round(f_vals[0] + f_vals[1] + f_vals[2]), 3)
        except Exception as exc:
            if "license" in str(exc).lower() or "gurobi" in type(exc).__name__.lower():
                self.skipTest(f"Licence Gurobi indisponible : {exc}")
            raise

    def test_cpsat_with_incumbent_callback(self) -> None:
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        vars_x = [model.new_bool_var(f"x_{i}") for i in range(5)]
        model.add(sum(vars_x) >= 2)
        weights = [10, 4, 7, 2, 9]
        model.minimize(sum(w * v for w, v in zip(weights, vars_x)))

        seen: list[float] = []
        status, obj, sol = solve_cpsat_with_callback(
            model=model,
            extract_solution=lambda val: [val(v) for v in vars_x],
            on_incumbent=lambda _s, cost: seen.append(cost),
            time_limit=5.0,
            workers=2,
        )
        self.assertEqual(status, "OPTIMAL")
        self.assertAlmostEqual(obj, 6.0)  # 4 + 2
        self.assertEqual(sol, [0, 1, 0, 1, 0])
        self.assertGreaterEqual(len(seen), 1)


class TestSSHHelper(unittest.TestCase):
    """Vérifie le catalogue des salles X et le parsing de la sonde SSH (hors ligne)."""

    def test_host_catalog_and_normalization(self) -> None:
        all_hosts = get_candidate_hosts()
        self.assertEqual(len(all_hosts), 169)
        self.assertIn("renault.polytechnique.fr", get_candidate_hosts(room=36))
        self.assertEqual(normalize_host("renault"), "renault.polytechnique.fr")
        self.assertEqual(
            normalize_host("renault.polytechnique.fr"), "renault.polytechnique.fr"
        )
        with self.assertRaises(ValueError):
            get_candidate_hosts(room=99)

    def test_parse_probe_output(self) -> None:
        st = parse_probe_output("renault.polytechnique.fr", "0|0.40|8|16777216\n")
        self.assertTrue(st.reachable)
        self.assertEqual(st.users, 0)
        self.assertAlmostEqual(st.load_ratio, 0.05)
        self.assertAlmostEqual(st.free_mem_gb, 16.0)

        bad = parse_probe_output("renault.polytechnique.fr", "invalid")
        self.assertFalse(bad.reachable)


class TestVNDAndHighsAndBatch(unittest.TestCase):
    """Vérifie VND, Set Partitioning via HiGHS (sans licence) et invoke_solver."""

    def test_vnd_reaches_local_optimum(self) -> None:
        # Minimiser (x - 4)^2 à l'aide de deux voisinages : pas de +/-1 puis pas de +/-3.
        def cost_fn(val: int) -> float:
            return float((val - 4) ** 2)

        def step_one(val: int) -> tuple[int, float] | None:
            for cand in (val - 1, val + 1):
                if cost_fn(cand) < cost_fn(val):
                    return cand, cost_fn(cand)
            return None

        def step_three(val: int) -> tuple[int, float] | None:
            for cand in (val - 3, val + 3):
                if cost_fn(cand) < cost_fn(val):
                    return cand, cost_fn(cand)
            return None

        history: list[float] = []
        best_val, best_cost = run_vnd(
            initial_solution=15,
            neighborhoods=[step_one, step_three],
            cost_fn=cost_fn,
            time_limit=2.0,
            on_new_best=lambda _v, c: history.append(c),
        )
        self.assertEqual(best_val, 4)
        self.assertAlmostEqual(best_cost, 0.0)
        self.assertGreaterEqual(len(history), 3)

    def test_set_partitioning_and_covering_highs_backend(self) -> None:
        items = [1, 2, 3, 4]
        pool = {
            frozenset([1, 2]): (10.0, "c_12"),
            frozenset([3, 4]): (12.0, "c_34"),
            frozenset([1]): (8.0, "c_1"),
            frozenset([2, 3, 4]): (11.0, "c_234"),
            frozenset([1, 2, 3]): (9.0, "c_123"),
        }
        # Partitionnement exact : {1} + {2,3,4} = 19.0
        obj_part, chosen_part = solve_set_partitioning(
            items=items, pool=pool, time_limit=5.0, covering=False, backend="highs"
        )
        self.assertAlmostEqual(obj_part, 19.0)
        self.assertEqual(set(chosen_part), {"c_1", "c_234"})

        # Set Covering : {1,2,3} (9) + {2,3,4} (11) = 20 vs {1} (8) + {2,3,4} (11) = 19
        pool_cov = dict(pool)
        pool_cov[frozenset([1, 2, 3])] = (5.0, "c_123_cheap")
        obj_cov, chosen_cov = solve_set_partitioning(
            items=items, pool=pool_cov, time_limit=5.0, covering=True, backend="highs"
        )
        self.assertAlmostEqual(obj_cov, 16.0)
        self.assertEqual(set(chosen_cov), {"c_123_cheap", "c_234"})

    def test_invoke_solver_forwards_seed_conditionally(self) -> None:
        calls: list[tuple[float, int | None]] = []

        def solver_without_seed(_inst, _mgr, time_limit: float = 10.0) -> None:
            calls.append((time_limit, None))

        def solver_with_seed(_inst, _mgr, time_limit: float = 10.0, seed: int = 0) -> None:
            calls.append((time_limit, seed))

        invoke_solver(solver_without_seed, None, None, time_limit=12.0, seed=99)  # type: ignore[arg-type]
        invoke_solver(solver_with_seed, None, None, time_limit=15.0, seed=99)  # type: ignore[arg-type]
        self.assertEqual(calls, [(12.0, None), (15.0, 99)])


class TestAutonomousTools(unittest.TestCase):
    """Vérifie ColumnPool, cost_breakdown, benchmark et profileur."""

    def test_column_pool_dedup_merge_prune_and_persistence(self) -> None:
        pool_a = ColumnPool()
        self.assertTrue(pool_a.add([1, 2], 10.0, "r12_slow"))
        self.assertFalse(pool_a.add([1, 2], 12.0, "r12_worse"))
        self.assertTrue(pool_a.add([2, 1], 8.0, "r12_fast"))
        self.assertEqual(len(pool_a), 1)
        self.assertEqual(pool_a.to_dict()[frozenset([1, 2])], (8.0, "r12_fast"))

        pool_b = ColumnPool()
        pool_b.add([3, 4], 9.0, "r34")
        pool_b.add([1, 2, 3], 30.0, "r123")
        pool_b.add([4], 20.0, "r4")
        self.assertEqual(pool_a.merge(pool_b), 3)
        self.assertEqual(len(pool_a), 4)

        # Prune à 2 colonnes en protégeant {4} même si son coût unitaire est élevé.
        removed = pool_a.prune(max_size=2, keep_subsets=[frozenset([4])])
        self.assertEqual(removed, 2)
        self.assertIn(frozenset([4]), pool_a.to_dict())
        self.assertIn(frozenset([1, 2]), pool_a.to_dict())

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.pkl"
            pool_a.save(path)
            reloaded = ColumnPool.load(path)
            self.assertEqual(reloaded.to_dict(), pool_a.to_dict())

    def test_cost_breakdown_benchmark_and_profiler(self) -> None:
        adapter = _ToyAdapter()
        instance = _ToyInstance(target=[10, 20])
        self.assertEqual(
            adapter.cost_breakdown(instance, _ToySolution([7, 20])),
            {"total": 3.0},
        )

        def toy_solver(
            inst: _ToyInstance,
            manager: SolutionManager[_ToyInstance, _ToySolution],
            time_limit: float = 1.0,
            seed: int = 0,
        ) -> None:
            manager.submit(_ToySolution([inst.target[0] - 1, inst.target[1]]), f"s_{seed}")

        with tempfile.TemporaryDirectory() as tmp:
            best_dir = Path(tmp)
            # Dry-run ne modifie pas best_dir.
            dry = run_benchmark_trial(
                adapter, instance, "toy", toy_solver, best_dir, 1.0, seed=5, dry_run=True
            )
            self.assertTrue(dry["feasible"])
            self.assertAlmostEqual(dry["cost"], 1.0)
            self.assertFalse((best_dir / "toy.json").exists())

            # Run réel enregistre le meilleur coût.
            real = run_benchmark_trial(
                adapter, instance, "toy", toy_solver, best_dir, 1.0, seed=5, dry_run=False
            )
            self.assertAlmostEqual(real["cost"], 1.0)
            self.assertTrue((best_dir / "toy.json").exists())

        report = profile_callable(lambda: sum(range(1000)), top=5)
        self.assertIn("TOP PAR TEMPS CUMULÉ", report)
        self.assertIn("TOP PAR TEMPS PROPRE", report)

    def test_orchestrator_workflow_scripts_syntax_valid(self) -> None:
        """Vérifie la syntaxe Python (avec top-level await) des scripts `run_workflow`."""
        scripts_dir = (
            Path(__file__).resolve().parent.parent
            / ".agents"
            / "skills"
            / "kiro-orchestrator"
            / "scripts"
        )
        for name in (
            "kiro_full_pipeline.py",
            "kiro_optimize_round.py",
            "kiro_continuous_loop.py",
        ):
            script_path = scripts_dir / name
            self.assertTrue(script_path.exists(), f"Workflow manquant : {script_path}")
            source = script_path.read_text(encoding="utf-8")
            # Compile avec support top-level await identique au moteur `run_workflow`.
            compile(source, str(script_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    def test_cpsat_lns_and_alns_reheat(self) -> None:
        """Vérifie CP-SAT LNS sur sous-problèmes successifs et ALNS avec réchauffage."""
        from ortools.sat.python import cp_model

        # Minimiser sum(weights[i] * x[i]) s.c. sum(x) >= 3 en libérant des paires (i, i+3).
        weights = [1, 2, 3, 10, 11, 12]
        initial = [0, 0, 0, 1, 1, 1]  # Coût 33 -> optimal = [1,1,1,0,0,0] (coût 6)

        def build_sub(sol: list[int], it: int):
            free = {it % 3, (it % 3) + 3}
            model = cp_model.CpModel()
            xs = []
            for idx in range(6):
                v = model.new_bool_var(f"x_{idx}")
                if idx not in free:
                    model.add(v == sol[idx])
                else:
                    model.add_hint(v, sol[idx])
                xs.append(v)
            model.add(sum(xs) >= 3)
            model.minimize(sum(w * v for w, v in zip(weights, xs)))
            return model, lambda val_fn: [val_fn(v) for v in xs]

        best_sol, best_cost = cpsat_lns(
            initial_solution=initial,
            cost_fn=lambda s: float(sum(w * b for w, b in zip(weights, s))),
            build_subproblem=build_sub,
            time_limit=1.0,
            subproblem_time_limit=0.3,
            workers=2,
        )
        self.assertAlmostEqual(best_cost, 6.0)
        self.assertEqual(best_sol, [1, 1, 1, 0, 0, 0])

        # Vérifie qu'ALNS supporte restart_from_best_iters et reheat_stagnation_iters sans erreur.
        engine = ALNS(
            destroy_ops=[lambda s, rng: [s[0] + rng.choice([-1, 1])]],
            repair_ops=[lambda s, _rng: [max(0, s[0])]],
            cost_fn=lambda s: float(s[0]),
            clone_fn=list,
            config=ALNSConfig(
                time_limit=0.05,
                reheat_stagnation_iters=5,
                restart_from_best_iters=10,
                seed=3,
            ),
        )
        _, alns_cost = engine.run([10])
        self.assertLessEqual(alns_cost, 10.0)

    def test_autopilot_priority_and_loop(self) -> None:
        """Vérifie le filtrage des instances optimales et la boucle continue Autopilot."""
        t_opt = InstanceTracker("small", Path("small.json"), cost=100.0, lower_bound=100.0)
        t_big = InstanceTracker("large", Path("large.json"), cost=900.0, lower_bound=500.0)
        t_med = InstanceTracker("medium", Path("medium.json"), cost=200.0, lower_bound=None)
        self.assertTrue(t_opt.is_proven_optimal)
        self.assertEqual(select_next_instance([t_opt, t_big, t_med]), t_big)
        self.assertIsNone(select_next_instance([t_opt]))

        adapter = _ToyAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            best_dir = root / "best"
            runs_dir = root / "runs"
            data_dir.mkdir()
            best_dir.mkdir()

            inst_path = data_dir / "toy_large.json"
            inst_path.write_text(json.dumps({"target": [10, 10]}), encoding="utf-8")

            def step_solver(
                inst: _ToyInstance,
                manager: SolutionManager[_ToyInstance, _ToySolution],
                time_limit: float = 1.0,
                seed: int = 0,
            ) -> None:
                cur = manager.load_best()
                if cur is None:
                    manager.submit(_ToySolution([5, 5]), "step")
                else:
                    nxt = [min(t, v + 1) for v, t in zip(cur.values, inst.target)]
                    manager.submit(_ToySolution(nxt), "step")

            summary = run_autopilot_loop(
                adapter=adapter,
                instance_paths=[inst_path],
                best_dir=best_dir,
                solver_resolver=lambda: {"step": step_solver},
                duration_seconds=0.8,
                step_time_limit=0.2,
                finisher_name=None,
                state_path=runs_dir / "autopilot_state.json",
                progress_csv=runs_dir / "progress.csv",
                board_path=runs_dir / "strategy_board.json",
                quiet=True,
            )
            self.assertGreaterEqual(summary["total_improvements"], 2)
            self.assertAlmostEqual(summary["final_total_cost"], 0.0)
            self.assertTrue((runs_dir / "autopilot_state.json").exists())
            self.assertTrue((runs_dir / "progress.csv").exists())

    def test_export_code_tree_shaking_under_3000_lines(self) -> None:
        """Vérifie que export_code n'embarque que les modules utilisés et respecte < 3000 lignes."""
        project_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "code_bundle"
            zip_file = Path(tmp) / "code_bundle.zip"
            report = build_minimal_package(
                project_root=project_root,
                output_dir=out_dir,
                solver_modules=["baseline"],
                max_lines=3000,
                zip_path=zip_file,
            )
            self.assertTrue(report["within_limit"])
            self.assertLess(report["total_lines"], 1500)
            self.assertTrue(zip_file.exists())
            exported_names = {rel for rel, _, _ in report["files"]}
            # Seuls core, problem/adapter, solvers/baseline et main.py doivent être présents
            # (aucun module src/meta/* non importé par baseline).
            self.assertIn("main.py", exported_names)
            self.assertIn("src/problem/adapter.py", exported_names)
            self.assertIn("src/solvers/baseline.py", exported_names)
            self.assertFalse(any(name.startswith("src/meta/") for name in exported_names))
            # Vérifie la syntaxe du main.py généré.
            compile(
                (out_dir / "main.py").read_text(encoding="utf-8"),
                "main.py",
                "exec",
            )


if __name__ == "__main__":
    unittest.main()
