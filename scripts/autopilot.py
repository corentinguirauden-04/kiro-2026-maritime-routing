"""Pilote automatique CPU continu (0 token LLM) — allocation par part de score et bandit adaptatif.

Tourne en continu (ex. 10 min à 5h30) pour faire baisser le score sans consommer
de quota IA :
- découvre automatiquement les solveurs disponibles dans ``src/solvers/`` (hot-reload) ;
- alloue le budget CPU proportionnellement à la part ``PART`` de chaque instance ;
- exclut automatiquement les instances prouvées optimales dans ``runs/strategy_board.json`` ;
- sélectionne le solveur le plus rentable via score UCB/gain récent et fait tourner les graines ;
- déclenche périodiquement un ``finisher`` dès que de nouveaux records tombent ;
- écrit la télémétrie en direct dans ``runs/autopilot_state.json`` et ``runs/progress.csv``.
"""

import argparse
import csv
import importlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Permet l'exécution directe via `python scripts/autopilot.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.interface import ProblemAdapter
from src.core.manager import SolutionManager
from src.problem.adapter import build_adapter, list_instance_paths
from scripts.run_batch import invoke_solver

DEFAULT_STATE_PATH = Path("runs/autopilot_state.json")
DEFAULT_PROGRESS_CSV = Path("runs/progress.csv")
DEFAULT_BOARD_PATH = Path("runs/strategy_board.json")


@dataclass
class SolverStats:
    """Statistiques cumulées d'un solveur pour le pilotage adaptatif (bandit UCB)."""

    runs: int = 0
    improvements: int = 0
    total_gain_pct: float = 0.0
    total_time: float = 0.0
    consecutive_errors: int = 0

    def score(self, total_runs: int) -> float:
        """Calcule un indice de priorité combinant gain moyen observé et bonus d'exploration."""
        if self.consecutive_errors >= 3:
            return -1e9
        if self.runs == 0:
            return 1e6  # Toujours tester un solveur nouvellement ajouté au moins une fois.
        mean_gain = self.total_gain_pct / self.runs
        exploration = 0.5 * math.sqrt(math.log(max(total_runs, 2)) / self.runs)
        return mean_gain + exploration


@dataclass
class InstanceTracker:
    """Suivi d'état d'une instance pendant l'exécution continue."""

    name: str
    path: Path
    cost: float = float("inf")
    lower_bound: float | None = None
    runs: int = 0
    last_improved_at: float = field(default_factory=time.perf_counter)

    @property
    def is_proven_optimal(self) -> bool:
        """Vrai si la borne inférieure connue prouve l'optimalité à 1e-4 près."""
        if self.lower_bound is None or self.cost >= float("inf"):
            return False
        return self.cost <= self.lower_bound * (1.0 + 1e-4) + 1e-6


def discover_solvers(
    solvers_dir: Path,
    exclude: set[str] | None = None,
) -> list[str]:
    """Découvre dynamiquement tous les modules solveurs Python dans ``src/solvers/``."""
    excluded = exclude or set()
    if not solvers_dir.exists():
        return []
    found: list[str] = []
    for path in sorted(solvers_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        if path.stem in excluded:
            continue
        found.append(path.stem)
    return found


def load_lower_bounds(board_path: Path) -> dict[str, float]:
    """Lit les bornes inférieures prouvées dans ``runs/strategy_board.json`` si présent."""
    if not board_path.exists():
        return {}
    try:
        payload = json.loads(board_path.read_text(encoding="utf-8"))
        raw = payload.get("lower_bounds", {})
        return {str(k): float(v) for k, v in raw.items() if v is not None}
    except Exception:
        return {}


def select_next_instance(trackers: list[InstanceTracker]) -> InstanceTracker | None:
    """Choisit l'instance non optimale à plus fort impact potentiel (part de coût / nb de runs)."""
    active = [t for t in trackers if not t.is_proven_optimal]
    if not active:
        return None

    # Priorité absolue aux instances sans solution faisable.
    missing = [t for t in active if t.cost >= float("inf")]
    if missing:
        return min(missing, key=lambda t: t.runs)

    total_cost = sum(t.cost for t in active)
    if total_cost <= 0.0:
        return min(active, key=lambda t: t.runs)

    def priority(tracker: InstanceTracker) -> float:
        share = tracker.cost / total_cost
        gap_weight = 1.0
        if tracker.lower_bound is not None and tracker.cost > 0:
            gap = max(0.0, (tracker.cost - tracker.lower_bound) / tracker.cost)
            gap_weight = 0.25 + gap
        # Favorise les grosses parts de coût tout en assurant une rotation douce.
        return (share * gap_weight) / (1.0 + 0.35 * tracker.runs)

    return max(active, key=priority)


def run_autopilot_loop(
    adapter: ProblemAdapter[Any, Any],
    instance_paths: list[Path],
    best_dir: Path,
    solver_resolver: Any,
    duration_seconds: float,
    step_time_limit: float = 30.0,
    seed_start: int = 100,
    finisher_name: str | None = "finisher",
    finisher_every_improvements: int = 3,
    state_path: Path = DEFAULT_STATE_PATH,
    progress_csv: Path = DEFAULT_PROGRESS_CSV,
    board_path: Path = DEFAULT_BOARD_PATH,
    quiet: bool = False,
) -> dict[str, Any]:
    """Exécute la boucle continue de portefeuille CPU pendant ``duration_seconds``.

    Args:
        adapter: Adaptateur métier du concours.
        instance_paths: Liste des fichiers d'instances à optimiser.
        best_dir: Dossier ``best_solutions/``.
        solver_resolver: Callable ``() -> dict[str, Callable]`` renvoyant les solveurs
            actifs ``{nom: solve_fn}`` (permet le hot-reload dynamique).
        duration_seconds: Durée totale de la boucle continue en secondes.
        step_time_limit: Budget temps de base par appel solveur (ajusté selon ``PART``).
        seed_start: Première graine aléatoire (incrémentée à chaque exécution).
        finisher_name: Nom optionnel d'un solveur matheuristique déclenché après
            ``finisher_every_improvements`` améliorations.
        finisher_every_improvements: Fréquence de déclenchement du finisher.
        state_path: Chemin JSON de télémétrie lue par l'orchestrateur LLM.
        progress_csv: Historique CSV des améliorations horodatées.
        board_path: Chemin ``runs/strategy_board.json`` fournissant ``lower_bounds``.
        quiet: Réduit les sorties console si True (pratique pour les tests).

    Returns:
        Dictionnaire récapitulatif (coûts avant/après, nb de runs, stagnation, stats solveurs).
    """
    start_time = time.perf_counter()
    lower_bounds = load_lower_bounds(board_path)

    instances_cache: dict[str, Any] = {}
    trackers: list[InstanceTracker] = []
    for path in instance_paths:
        inst = adapter.load_instance(path)
        instances_cache[path.stem] = inst
        mgr = SolutionManager(adapter, inst, path.stem, best_dir)
        trackers.append(
            InstanceTracker(
                name=path.stem,
                path=path,
                cost=mgr.current_best_cost(),
                lower_bound=lower_bounds.get(path.stem),
                last_improved_at=start_time,
            )
        )

    initial_total = sum(t.cost for t in trackers if t.cost < float("inf"))
    solver_stats: dict[str, SolverStats] = {}
    total_runs = 0
    improvements_since_finisher = 0
    total_improvements = 0
    last_global_improvement = start_time
    seed = seed_start

    state_path.parent.mkdir(parents=True, exist_ok=True)
    progress_csv.parent.mkdir(parents=True, exist_ok=True)
    if not progress_csv.exists():
        with progress_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                ["timestamp", "elapsed_s", "instance", "solver", "seed", "old_cost", "new_cost", "total_cost"]
            )

    try:
        while True:
            elapsed = time.perf_counter() - start_time
            remaining = duration_seconds - elapsed
            if remaining <= 0.5:
                break

            # Rafraîchit les bornes inférieures et les solveurs disponibles (hot-reload).
            lower_bounds = load_lower_bounds(board_path)
            for tracker in trackers:
                tracker.lower_bound = lower_bounds.get(tracker.name)
                mgr = SolutionManager(adapter, instances_cache[tracker.name], tracker.name, best_dir)
                tracker.cost = mgr.current_best_cost()

            available_solvers: dict[str, Any] = solver_resolver()
            if not available_solvers:
                break

            for name in available_solvers:
                solver_stats.setdefault(name, SolverStats())

            target = select_next_instance(trackers)
            if target is None:
                if not quiet:
                    print("[AUTOPILOT] Toutes les instances sont prouvées optimales !")
                break

            # Décide s'il faut lancer le finisher ou un solveur du portefeuille.
            use_finisher = (
                finisher_name is not None
                and finisher_name in available_solvers
                and improvements_since_finisher >= finisher_every_improvements
            )
            if use_finisher:
                chosen_solver = finisher_name
                improvements_since_finisher = 0
            else:
                candidates = [
                    name
                    for name in available_solvers
                    if name != finisher_name or len(available_solvers) == 1
                ]
                chosen_solver = max(
                    candidates,
                    key=lambda name: solver_stats[name].score(total_runs),
                )
                if solver_stats[chosen_solver].consecutive_errors >= 3:
                    # Tous les solveurs ont échoué à répétition : arrêt propre.
                    break

            # Adapte légèrement le budget au poids de l'instance dans le score total.
            finite_sum = sum(t.cost for t in trackers if t.cost < float("inf"))
            share = (
                target.cost / finite_sum
                if finite_sum > 0 and target.cost < float("inf")
                else 1.0 / max(len(trackers), 1)
            )
            budget = min(remaining, max(2.0, step_time_limit * (0.5 + 1.5 * share)))

            mgr = SolutionManager(adapter, instances_cache[target.name], target.name, best_dir)
            before = mgr.current_best_cost()
            run_start = time.perf_counter()
            stats = solver_stats[chosen_solver]

            try:
                invoke_solver(
                    available_solvers[chosen_solver],
                    instances_cache[target.name],
                    mgr,
                    time_limit=budget,
                    seed=seed,
                )
                run_elapsed = time.perf_counter() - run_start
                after = mgr.current_best_cost()
                stats.runs += 1
                stats.total_time += run_elapsed
                stats.consecutive_errors = 0
                target.runs += 1
                target.cost = after
                total_runs += 1
                seed += 1

                if after < before - 1e-9:
                    gain_pct = (
                        100.0 * (before - after) / abs(before)
                        if before < float("inf") and before != 0.0
                        else 10.0
                    )
                    stats.improvements += 1
                    stats.total_gain_pct += gain_pct
                    target.last_improved_at = time.perf_counter()
                    last_global_improvement = target.last_improved_at
                    total_improvements += 1
                    if chosen_solver != finisher_name:
                        improvements_since_finisher += 1

                    cur_total = sum(t.cost for t in trackers if t.cost < float("inf"))
                    with progress_csv.open("a", newline="", encoding="utf-8") as handle:
                        csv.writer(handle).writerow([
                            time.strftime("%Y-%m-%d %H:%M:%S"),
                            round(time.perf_counter() - start_time, 1),
                            target.name,
                            chosen_solver,
                            seed - 1,
                            before,
                            after,
                            cur_total,
                        ])
                    if not quiet:
                        print(
                            f"[GAIN] {target.name:<20} ({chosen_solver}, s={seed - 1}) "
                            f"{before:.2f} -> {after:.2f} (-{gain_pct:.2f}%) | TOTAL={cur_total:.2f}"
                        )
                elif not quiet:
                    print(
                        f"[RUN]  {target.name:<20} ({chosen_solver}, s={seed - 1}) "
                        f"inchangé={after:.2f} ({run_elapsed:.1f}s)"
                    )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                stats.consecutive_errors += 1
                if not quiet:
                    print(f"[ERR]  {target.name:<20} ({chosen_solver}) : {exc}")

            # Persiste la télémétrie compacte pour l'orchestrateur LLM (0 token pour la produire).
            now = time.perf_counter()
            cur_total = sum(t.cost for t in trackers if t.cost < float("inf"))
            telemetry = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_seconds": round(now - start_time, 1),
                "total_runs": total_runs,
                "total_improvements": total_improvements,
                "seconds_since_last_improvement": round(now - last_global_improvement, 1),
                "initial_total_cost": initial_total,
                "current_total_cost": cur_total,
                "instances": {
                    t.name: {
                        "cost": t.cost,
                        "lower_bound": t.lower_bound,
                        "proven_optimal": t.is_proven_optimal,
                        "runs": t.runs,
                        "stagnation_s": round(now - t.last_improved_at, 1),
                    }
                    for t in trackers
                },
                "solvers": {
                    name: {
                        "runs": st.runs,
                        "improvements": st.improvements,
                        "total_gain_pct": round(st.total_gain_pct, 3),
                        "errors": st.consecutive_errors,
                    }
                    for name, st in solver_stats.items()
                },
            }
            state_path.write_text(
                json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    except KeyboardInterrupt:
        if not quiet:
            print("\n[AUTOPILOT] Interruption propre demandée.")

    final_total = sum(t.cost for t in trackers if t.cost < float("inf"))
    return {
        "initial_total_cost": initial_total,
        "final_total_cost": final_total,
        "total_runs": total_runs,
        "total_improvements": total_improvements,
        "seconds_since_last_improvement": round(
            time.perf_counter() - last_global_improvement, 1
        ),
    }


def _make_module_resolver(
    explicit_solvers: list[str] | None,
    exclude: set[str],
) -> Any:
    """Construit un résolveur de modules ``src.solvers.<nom>`` avec rechargement à chaud."""
    solvers_dir = PROJECT_ROOT / "src" / "solvers"

    def resolve() -> dict[str, Any]:
        names = (
            explicit_solvers
            if explicit_solvers
            else discover_solvers(solvers_dir, exclude=exclude)
        )
        loaded: dict[str, Any] = {}
        for name in names:
            try:
                full_mod = f"src.solvers.{name}"
                if full_mod in sys.modules:
                    mod = importlib.reload(sys.modules[full_mod])
                else:
                    mod = importlib.import_module(full_mod)
                if hasattr(mod, "solve"):
                    loaded[name] = mod.solve
            except Exception:
                continue
        return loaded

    return resolve


def main() -> None:
    """Point d'entrée CLI du pilote automatique CPU continu."""
    parser = argparse.ArgumentParser(
        description="Pilote automatique CPU continu (0 token LLM) répartissant le budget par part de score."
    )
    parser.add_argument(
        "--solvers",
        nargs="*",
        default=None,
        help="Liste explicite de solveurs sous src/solvers/ (défaut : découverte automatique + hot-reload).",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=["baseline"],
        help="Solveurs exclus en découverte automatique (défaut : baseline).",
    )
    parser.add_argument("--filter", type=str, default="", help="Filtre sur le nom des instances.")
    parser.add_argument(
        "--duration",
        type=float,
        default=600.0,
        help="Durée totale de la boucle continue en secondes (ex. 18000 = 5h).",
    )
    parser.add_argument(
        "--step-time",
        type=float,
        default=45.0,
        help="Budget de base par exécution solveur en secondes (modulé selon PART).",
    )
    parser.add_argument("--seed-start", type=int, default=100, help="Graine aléatoire initiale.")
    parser.add_argument(
        "--finisher",
        type=str,
        default="finisher",
        help="Nom du solveur matheuristique appelé périodiquement après gains.",
    )
    args = parser.parse_args()

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    adapter = build_adapter(data_dir)
    instances = [p for p in list_instance_paths(data_dir) if args.filter in p.stem]
    if not instances:
        print(f"Aucune instance trouvée dans '{data_dir}' pour le filtre '{args.filter}'.")
        return

    print(
        f"=== Autopilot CPU KIRO 2026 | durée={args.duration:.0f}s | "
        f"step={args.step_time:.0f}s | {len(instances)} instance(s) ==="
    )
    summary = run_autopilot_loop(
        adapter=adapter,
        instance_paths=instances,
        best_dir=best_dir,
        solver_resolver=_make_module_resolver(args.solvers, exclude=set(args.exclude)),
        duration_seconds=args.duration,
        step_time_limit=args.step_time,
        seed_start=args.seed_start,
        finisher_name=args.finisher or None,
    )
    print(
        f"\n[AUTOPILOT FIN] runs={summary['total_runs']} | gains={summary['total_improvements']} | "
        f"total {summary['initial_total_cost']:.2f} -> {summary['final_total_cost']:.2f}"
    )


if __name__ == "__main__":
    main()
