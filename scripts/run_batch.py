"""Lanceur batch parallélisé exécutant un solveur sur les instances avec budget temps."""

import argparse
import importlib
import inspect
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Permet l'exécution directe via `python scripts/run_batch.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.manager import SolutionManager
from src.problem.adapter import build_adapter, list_instance_paths


def invoke_solver(
    solve_fn: Any,
    instance: Any,
    manager: SolutionManager[Any, Any],
    time_limit: float,
    seed: int | None = None,
) -> None:
    """Appelle ``solve_fn`` en transmettant ``seed`` uniquement si sa signature l'accepte."""
    params = inspect.signature(solve_fn).parameters
    kwargs: dict[str, Any] = {"time_limit": time_limit}
    if seed is not None and (
        "seed" in params
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        kwargs["seed"] = seed
    solve_fn(instance, manager, **kwargs)


def _run_one(
    solver_module: str,
    data_dir: Path,
    best_dir: Path,
    instance_path: Path,
    time_limit: float,
    seed: int | None,
) -> tuple[str, float, float, float]:
    """Charge une instance, exécute ``src.solvers.<solver_module>.solve`` et mesure le gain."""
    adapter = build_adapter(data_dir)
    instance = adapter.load_instance(instance_path)
    manager = SolutionManager(adapter, instance, instance_path.stem, best_dir)
    before = manager.current_best_cost()

    start = time.perf_counter()
    mod = importlib.import_module(f"src.solvers.{solver_module}")
    invoke_solver(mod.solve, instance, manager, time_limit=time_limit, seed=seed)
    elapsed = time.perf_counter() - start
    after = manager.current_best_cost()
    return instance_path.stem, before, after, elapsed


def _format_run_line(name: str, before: float, after: float, elapsed: float) -> str:
    """Formate une ligne de résumé claire indiquant le gain éventuel et la durée."""
    if after < before - 1e-9:
        if before < float("inf") and before != 0.0:
            pct = 100.0 * (after - before) / abs(before)
            return f"[GAIN]   {name:<24} {before:.2f} -> {after:.2f} ({pct:+.2f}%) en {elapsed:.1f}s"
        return f"[NOUV]   {name:<24} {after:.2f} en {elapsed:.1f}s"
    return f"[ÉGAL]   {name:<24} meilleur={after:.2f} en {elapsed:.1f}s"


def main() -> None:
    """Analyse les arguments CLI et répartit les instances sur un pool de processus."""
    parser = argparse.ArgumentParser(
        description="Lance un solveur en parallèle sur les instances du concours."
    )
    parser.add_argument(
        "--solver",
        required=True,
        help="Nom du module dans src/solvers/ (ex. 'baseline').",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=60.0,
        help="Budget temps horloge par instance en secondes.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Nombre maximal de processus parallèles (1 = exécution directe idéale pour déboguer).",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Filtre optionnel (sous-chaîne) sur le nom des fichiers d'instances.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Graine aléatoire optionnelle transmise à solve(..., seed=...) si supportée.",
    )
    args = parser.parse_args()

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    instances = [
        path for path in list_instance_paths(data_dir) if args.filter in path.stem
    ]
    if not instances:
        print(
            f"Aucune instance trouvée dans '{data_dir}' pour le filtre '{args.filter}'."
        )
        return

    # Mode 1 worker : exécution directe sans sous-processus (logs et tracebacks immédiats).
    if args.workers <= 1 or len(instances) == 1:
        for inst in instances:
            try:
                name, before, after, elapsed = _run_one(
                    args.solver, data_dir, best_dir, inst, args.time_limit, args.seed
                )
                print(_format_run_line(name, before, after, elapsed))
            except KeyboardInterrupt:
                print("\nInterruption demandée par l'utilisateur.")
                break
            except Exception as exc:
                print(f"[ERREUR] {inst.stem:<24} détail={exc}")
        return

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _run_one,
                args.solver,
                data_dir,
                best_dir,
                inst,
                args.time_limit,
                args.seed,
            ): inst.stem
            for inst in instances
        }
        try:
            for future in as_completed(futures):
                name = futures[future]
                try:
                    inst_name, before, after, elapsed = future.result()
                    print(_format_run_line(inst_name, before, after, elapsed))
                except Exception as exc:
                    print(f"[ERREUR] {name:<24} détail={exc}")
        except KeyboardInterrupt:
            print("\nInterruption demandée : annulation des instances en attente...")
            for future in futures:
                future.cancel()


if __name__ == "__main__":
    main()
