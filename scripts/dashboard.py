"""Tableau de bord CLI validant toutes les meilleures solutions et leur poids dans le score."""

import argparse
import json
import sys
from pathlib import Path

# Permet l'exécution directe via `python scripts/dashboard.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.problem.adapter import build_adapter, list_instance_paths


def main() -> None:
    """Re-vérifie chaque instance dans ``best_solutions/`` et affiche un récapitulatif."""
    parser = argparse.ArgumentParser(
        description="Valide toutes les solutions de best_solutions/ et affiche le score global."
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Affiche aussi la décomposition par composante de coût (adapter.cost_breakdown).",
    )
    args = parser.parse_args()

    data_dir = Path("data")
    best_dir = Path("best_solutions")
    adapter = build_adapter(data_dir)
    instance_paths = list_instance_paths(data_dir)
    extension = adapter.solution_extension

    rows: list[tuple[str, str, float | None, str, dict[str, float]]] = []
    total_cost = 0.0
    all_valid = True

    for inst_path in instance_paths:
        name = inst_path.stem
        sol_path = best_dir / f"{name}{extension}"
        meta_path = best_dir / f"{name}.meta.json"
        solver = "-"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            solver = f"{meta.get('solver', '-')} ({meta.get('author', '-')})"

        if not sol_path.exists():
            rows.append((name, "MANQUANT", None, solver, {}))
            all_valid = False
            continue

        instance = adapter.load_instance(inst_path)
        solution = adapter.read_solution(instance, sol_path)
        result = adapter.check_solution(instance, solution)
        if result.feasible:
            total_cost += result.cost
            breakdown = (
                adapter.cost_breakdown(instance, solution) if args.breakdown else {}
            )
            rows.append((name, "OK", result.cost, solver, breakdown))
        else:
            rows.append((name, f"INVALIDE : {result.message}", None, solver, {}))
            all_valid = False

    print(f"{'INSTANCE':<24} {'STATUT':<12} {'COÛT':>14} {'PART':>8}  SOLVEUR")
    print("-" * 82)
    for name, status, cost, solver, breakdown in rows:
        if cost is not None:
            share = 100.0 * cost / total_cost if total_cost > 0 else 0.0
            print(f"{name:<24} {status:<12} {cost:>14.2f} {share:>7.1f}%  {solver}")
            if args.breakdown and breakdown:
                details = "  |  ".join(
                    f"{comp}={val:.2f} ({100.0 * val / cost:.1f}%)"
                    if cost > 0
                    else f"{comp}={val:.2f}"
                    for comp, val in breakdown.items()
                )
                print(f"    ↳ {details}")
        else:
            print(f"{name:<24} {status:<12} {'-':>14} {'-':>8}  {solver}")

    print("-" * 82)
    flag = "COMPLET" if all_valid and bool(instance_paths) else "INCOMPLET"
    print(f"{'TOTAL':<24} {flag:<12} {total_cost:>14.2f}")


if __name__ == "__main__":
    main()
