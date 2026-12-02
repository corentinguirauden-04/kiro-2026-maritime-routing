"""Vérifie et exporte proprement les meilleures solutions prêtes à être déposées sur KIRO.

Ce script re-valide chaque fichier de ``best_solutions/`` via ``adapter.check_solution``,
copie uniquement les fichiers de solution valides (sans ``.meta.json`` ni ``.gitkeep``)
dans un dossier propre ``submission/`` et crée en option une archive ``.zip``.
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

# Permet l'exécution directe via `python scripts/export_submission.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.problem.adapter import build_adapter, list_instance_paths


def main() -> None:
    """Valide toutes les solutions et génère le dossier (et éventuel zip) de soumission."""
    parser = argparse.ArgumentParser(
        description="Vérifie et exporte les meilleures solutions valides pour soumission."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("submission"),
        help="Dossier cible propre contenant uniquement les fichiers à déposer.",
    )
    parser.add_argument(
        "--zip",
        dest="zip_path",
        type=Path,
        default=None,
        help="Chemin optionnel d'une archive .zip à générer (ex. submission.zip).",
    )
    args = parser.parse_args()

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    adapter = build_adapter(data_dir)
    extension = adapter.solution_extension
    instance_paths = list_instance_paths(data_dir)

    if not instance_paths:
        print(f"Aucune instance trouvée dans '{data_dir}'.")
        return

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    exported_files: list[Path] = []
    total_cost = 0.0
    has_errors = False

    for inst_path in instance_paths:
        name = inst_path.stem
        sol_path = best_dir / f"{name}{extension}"
        if not sol_path.exists():
            print(f"[MANQUANT] {name}{extension}")
            has_errors = True
            continue

        instance = adapter.load_instance(inst_path)
        solution = adapter.read_solution(instance, sol_path)
        result = adapter.check_solution(instance, solution)
        if not result.feasible:
            print(f"[INVALIDE] {name}{extension} : {result.message}")
            has_errors = True
            continue

        dest = args.output_dir / sol_path.name
        shutil.copy2(sol_path, dest)
        exported_files.append(dest)
        total_cost += result.cost
        print(f"[EXPORTÉ]  {dest.name:<28} coût={result.cost:.2f}")

    if args.zip_path is not None and exported_files:
        with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file_path in exported_files:
                archive.write(file_path, arcname=file_path.name)
        print(f"\nArchive créée : {args.zip_path} ({len(exported_files)} fichiers)")

    print(
        f"\nRésumé : {len(exported_files)}/{len(instance_paths)} solutions valides "
        f"| coût total = {total_cost:.2f}"
    )
    if has_errors:
        print("ATTENTION : certaines instances sont manquantes ou invalides !")


if __name__ == "__main__":
    main()
