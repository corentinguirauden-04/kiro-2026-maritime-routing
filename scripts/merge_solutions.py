"""Fusion sécurisée de solutions candidates externes dans ``best_solutions/``.

Utile en équipe après un conflit Git, un transfert depuis une autre machine ou
l'exécution sur un poste dédié : chaque fichier candidat est re-vérifié par le
checker et promu uniquement s'il est faisable et strictement meilleur.
"""

import argparse
import sys
from pathlib import Path

# Permet l'exécution directe via `python scripts/merge_solutions.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.interface import ProblemAdapter
from src.core.manager import SolutionManager
from src.problem.adapter import build_adapter, list_instance_paths


def merge_directory(
    candidate_dir: Path,
    adapter: ProblemAdapter,
    instance_paths: list[Path],
    best_dir: Path,
    source_label: str = "merge",
) -> tuple[int, int, int]:
    """Soumet tous les fichiers solutions présents dans ``candidate_dir`` à ``SolutionManager``.

    Args:
        candidate_dir: Dossier contenant des solutions candidates (ex. d'un coéquipier).
        adapter: Adaptateur métier utilisé pour lire et vérifier les solutions.
        instance_paths: Liste des chemins d'instances connues.
        best_dir: Dossier cible ``best_solutions/``.
        source_label: Nom enregistré dans ``.meta.json`` pour les solutions promues.

    Returns:
        Un triplet ``(nb_promues, nb_ignorees, nb_invalides)``.
    """
    extension = adapter.solution_extension
    promoted = 0
    skipped = 0
    invalid = 0

    for inst_path in instance_paths:
        name = inst_path.stem
        cand_path = candidate_dir / f"{name}{extension}"
        if not cand_path.exists():
            continue

        instance = adapter.load_instance(inst_path)
        manager = SolutionManager(adapter, instance, name, best_dir)
        old_cost = manager.current_best_cost()

        try:
            candidate_sol = adapter.read_solution(instance, cand_path)
        except Exception as exc:
            print(f"[INVALIDE] {name:<24} lecture impossible : {exc}")
            invalid += 1
            continue

        accepted, result = manager.submit(candidate_sol, solver_name=source_label)
        if accepted:
            print(f"[PROMUE]   {name:<24} {old_cost:.2f} -> {result.cost:.2f}")
            promoted += 1
        elif not result.feasible:
            print(f"[INVALIDE] {name:<24} {result.message}")
            invalid += 1
        else:
            print(f"[GARDÉE]   {name:<24} record={old_cost:.2f} <= candidat={result.cost:.2f}")
            skipped += 1

    return promoted, skipped, invalid


def main() -> None:
    """Point d'entrée CLI pour fusionner un dossier de solutions dans ``best_solutions/``."""
    parser = argparse.ArgumentParser(
        description="Fusionne des solutions candidates dans best_solutions/ en ne gardant que les meilleurs coûts valides."
    )
    parser.add_argument(
        "candidate_dir",
        type=Path,
        help="Dossier contenant les fichiers solutions candidats à comparer.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="merge",
        help="Étiquette enregistrée comme solveur dans .meta.json en cas d'amélioration.",
    )
    args = parser.parse_args()

    if not args.candidate_dir.exists():
        print(f"Dossier candidat introuvable : {args.candidate_dir}")
        return

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    adapter = build_adapter(data_dir)
    instance_paths = list_instance_paths(data_dir)

    promoted, skipped, invalid = merge_directory(
        candidate_dir=args.candidate_dir,
        adapter=adapter,
        instance_paths=instance_paths,
        best_dir=best_dir,
        source_label=args.label,
    )
    print(
        f"\nBilan fusion : {promoted} promue(s), {skipped} non améliorante(s), {invalid} invalide(s)."
    )


if __name__ == "__main__":
    main()
