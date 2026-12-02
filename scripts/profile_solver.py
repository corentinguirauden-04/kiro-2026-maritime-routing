"""Profileur CPU (cProfile) pour repérer en quelques secondes les goulots d'un solveur."""

import argparse
import cProfile
import importlib
import io
import pstats
import shutil
import sys
import tempfile
from pathlib import Path

# Permet l'exécution directe via `python scripts/profile_solver.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.manager import SolutionManager
from src.problem.adapter import build_adapter, list_instance_paths
from scripts.run_batch import invoke_solver


def profile_callable(func: object, *args: object, top: int = 20, **kwargs: object) -> str:
    """Profile un appel Python via ``cProfile`` et renvoie le tableau des fonctions les plus coûteuses."""
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        func(*args, **kwargs)  # type: ignore[operator]
    finally:
        profiler.disable()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).strip_dirs()
    stream.write("=== TOP PAR TEMPS CUMULÉ (cumtime) ===\n")
    stats.sort_stats("cumtime").print_stats(top)
    stream.write("\n=== TOP PAR TEMPS PROPRE (tottime) ===\n")
    stats.sort_stats("tottime").print_stats(top)
    return stream.getvalue()


def main() -> None:
    """Profile un solveur sur une instance cible dans un dossier temporaire isolé."""
    parser = argparse.ArgumentParser(
        description="Profile un solveur sur une instance pour identifier les fonctions lentes."
    )
    parser.add_argument("--solver", required=True, help="Module solveur dans src/solvers/.")
    parser.add_argument(
        "--instance",
        type=str,
        default="",
        help="Sous-chaîne identifiant l'instance à profiler (première correspondance retenue).",
    )
    parser.add_argument("--time-limit", type=float, default=10.0, help="Durée du profilage (s).")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire optionnelle.")
    parser.add_argument("--top", type=int, default=20, help="Nombre de fonctions affichées.")
    args = parser.parse_args()

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    matches = [p for p in list_instance_paths(data_dir) if args.instance in p.stem]
    if not matches:
        print(f"Aucune instance trouvée dans '{data_dir}' pour le filtre '{args.instance}'.")
        return

    inst_path = matches[0]
    adapter = build_adapter(data_dir)
    instance = adapter.load_instance(inst_path)
    mod = importlib.import_module(f"src.solvers.{args.solver}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        real_best = best_dir / f"{inst_path.stem}{adapter.solution_extension}"
        if real_best.exists():
            shutil.copy2(real_best, tmp_dir / real_best.name)
        manager = SolutionManager(adapter, instance, inst_path.stem, tmp_dir)

        print(f"Profilage de '{args.solver}' sur '{inst_path.stem}' ({args.time_limit}s)...")
        report = profile_callable(
            invoke_solver,
            mod.solve,
            instance,
            manager,
            time_limit=args.time_limit,
            seed=args.seed,
            top=args.top,
        )
        print(report)
        print(f"Meilleur coût atteint pendant le profilage : {manager.current_best_cost():.2f}")


if __name__ == "__main__":
    main()
