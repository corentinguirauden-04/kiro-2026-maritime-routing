"""Banc d'essai multi-solveurs / multi-graines avec journalisation JSONL des expériences.

Permet de comparer objectivement plusieurs approches ou variantes d'hyperparamètres
sur un sous-ensemble d'instances, en mesurant coût min/moyen, écart relatif au
record actuel et temps d'exécution, sans polluer Git (logs dans ``runs/experiments.jsonl``).
"""

import argparse
import importlib
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Permet l'exécution directe via `python scripts/benchmark.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.interface import ProblemAdapter
from src.core.manager import SolutionManager
from src.problem.adapter import build_adapter, list_instance_paths
from scripts.run_batch import invoke_solver


def run_benchmark_trial(
    adapter: ProblemAdapter[Any, Any],
    instance: Any,
    instance_name: str,
    solve_fn: Any,
    best_dir: Path,
    time_limit: float,
    seed: int,
    dry_run: bool = False,
    warm_start: bool = True,
) -> dict[str, Any]:
    """Exécute un essai isolé ou réel d'un solveur sur une instance et retourne ses métriques."""
    real_manager = SolutionManager(adapter, instance, instance_name, best_dir)
    baseline_cost = real_manager.current_best_cost()

    if dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            if warm_start and real_manager.best_path.exists():
                shutil.copy2(real_manager.best_path, tmp_dir / real_manager.best_path.name)
            trial_manager = SolutionManager(adapter, instance, instance_name, tmp_dir)
            start = time.perf_counter()
            invoke_solver(solve_fn, instance, trial_manager, time_limit=time_limit, seed=seed)
            elapsed = time.perf_counter() - start
            cost = trial_manager.current_best_cost()
    else:
        start = time.perf_counter()
        invoke_solver(solve_fn, instance, real_manager, time_limit=time_limit, seed=seed)
        elapsed = time.perf_counter() - start
        cost = real_manager.current_best_cost()

    delta_pct: float | None = None
    if baseline_cost < float("inf") and cost < float("inf") and baseline_cost != 0.0:
        delta_pct = 100.0 * (cost - baseline_cost) / abs(baseline_cost)

    return {
        "instance": instance_name,
        "seed": seed,
        "baseline_cost": baseline_cost,
        "cost": cost,
        "delta_pct": delta_pct,
        "elapsed": elapsed,
        "feasible": cost < float("inf"),
    }


def main() -> None:
    """Compare un ou plusieurs solveurs et journalise les résultats dans ``runs/experiments.jsonl``."""
    parser = argparse.ArgumentParser(
        description="Compare un ou plusieurs solveurs sur plusieurs graines et journalise les scores."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        required=True,
        help="Un ou plusieurs noms de modules sous src/solvers/ (ex. baseline alns sa).",
    )
    parser.add_argument("--filter", type=str, default="", help="Filtre sur le nom des instances.")
    parser.add_argument("--time-limit", type=float, default=15.0, help="Budget temps par essai (s).")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Liste de graines aléatoires testées pour chaque (solveur, instance).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exécute dans un dossier temporaire sans modifier best_solutions/.",
    )
    parser.add_argument(
        "--cold-start",
        action="store_true",
        help="En mode --dry-run, démarre sans copier le record actuel (test à froid).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("runs/experiments.jsonl"),
        help="Fichier JSONL où consigner chaque essai.",
    )
    args = parser.parse_args()

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    adapter = build_adapter(data_dir)
    instances = [p for p in list_instance_paths(data_dir) if args.filter in p.stem]
    if not instances:
        print(f"Aucune instance trouvée dans '{data_dir}' pour le filtre '{args.filter}'.")
        return

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"{'SOLVEUR':<18} {'INSTANCE':<20} {'MIN':>12} {'MOY':>12} {'Δ RECORD':>10} {'TEMPS':>8}  OK"
    )
    print("-" * 88)

    for solver_name in args.solvers:
        mod = importlib.import_module(f"src.solvers.{solver_name}")
        for inst_path in instances:
            instance = adapter.load_instance(inst_path)
            trials: list[dict[str, Any]] = []
            for seed in args.seeds:
                try:
                    trial = run_benchmark_trial(
                        adapter=adapter,
                        instance=instance,
                        instance_name=inst_path.stem,
                        solve_fn=mod.solve,
                        best_dir=best_dir,
                        time_limit=args.time_limit,
                        seed=seed,
                        dry_run=args.dry_run,
                        warm_start=not args.cold_start,
                    )
                    trial["solver"] = solver_name
                    trial["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    trial["dry_run"] = args.dry_run
                    trials.append(trial)
                    with args.log_file.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(trial, ensure_ascii=False) + "\n")
                except Exception as exc:
                    print(f"[ERREUR] {solver_name:<16} {inst_path.stem:<20} seed={seed} : {exc}")

            feasible_costs = [t["cost"] for t in trials if t["feasible"]]
            avg_time = statistics.mean(t["elapsed"] for t in trials) if trials else 0.0
            if feasible_costs:
                best_c = min(feasible_costs)
                mean_c = statistics.mean(feasible_costs)
                base_c = trials[0]["baseline_cost"]
                if base_c < float("inf") and base_c != 0.0:
                    delta_str = f"{100.0 * (best_c - base_c) / abs(base_c):+9.2f}%"
                else:
                    delta_str = "      nouv"
                print(
                    f"{solver_name:<18} {inst_path.stem:<20} {best_c:>12.2f} {mean_c:>12.2f} "
                    f"{delta_str:>10} {avg_time:>7.1f}s  {len(feasible_costs)}/{len(trials)}"
                )
            else:
                print(
                    f"{solver_name:<18} {inst_path.stem:<20} {'-':>12} {'-':>12} "
                    f"{'-':>10} {avg_time:>7.1f}s  0/{len(trials)}"
                )


if __name__ == "__main__":
    main()
