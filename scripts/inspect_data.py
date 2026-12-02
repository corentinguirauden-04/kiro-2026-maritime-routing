"""Inspection exploratoire rapide des fichiers d'instances (JSON / CSV) dans ``data/``.

Permet de visualiser rapidement les tailles d'instances, les clés JSON ou colonnes
CSV, les valeurs manquantes et les ordres de grandeur numériques.
"""

import argparse
import json
from pathlib import Path
from typing import Any


def _summarize_json(path: Path) -> None:
    """Affiche la structure de haut niveau et la cardinalité des collections d'un JSON."""
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, list):
                sample_keys = ""
                if value and isinstance(value[0], dict):
                    sample_keys = f" | clés={list(value[0].keys())}"
                elif value and isinstance(value[0], list):
                    sample_keys = f" | matrice {len(value)}x{len(value[0])}"
                print(f"    - {key}: liste[{len(value)}]{sample_keys}")
            elif isinstance(value, dict):
                print(f"    - {key}: dict({list(value.keys())})")
            else:
                print(f"    - {key}: {value!r}")
    elif isinstance(payload, list):
        print(f"    - racine: liste[{len(payload)}]")
    else:
        print(f"    - racine: {type(payload).__name__}")


def _summarize_csv(path: Path) -> None:
    """Affiche le nombre de lignes, colonnes, valeurs manquantes et bornes numériques."""
    import pandas as pd

    df = pd.read_csv(path)
    print(f"    - forme: {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print(f"    - colonnes: {list(df.columns)}")
    missing = df.isna().sum()
    missing_cols = {col: int(cnt) for col, cnt in missing.items() if cnt > 0}
    if missing_cols:
        print(f"    - valeurs manquantes: {missing_cols}")
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols[:8]:
        series = df[col].dropna()
        if not series.empty:
            print(
                f"      * {col}: min={series.min():.3g}, "
                f"max={series.max():.3g}, somme={series.sum():.3g}"
            )


def main() -> None:
    """Parcourt ``data/`` et résume chaque fichier trouvé."""
    parser = argparse.ArgumentParser(
        description="Inspecte rapidement les fichiers d'instances dans data/."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Dossier contenant les fichiers d'instances.",
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Dossier introuvable : {args.data_dir}")
        return

    files = sorted(
        path
        for path in args.data_dir.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    if not files:
        print(f"Aucun fichier trouvé dans {args.data_dir}.")
        return

    for path in files:
        size_kb = path.stat().st_size / 1024.0
        print(f"\n=== {path.name} ({size_kb:.1f} Ko) ===")
        suffix = path.suffix.lower()
        try:
            if suffix == ".json":
                _summarize_json(path)
            elif suffix == ".csv":
                _summarize_csv(path)
            else:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                print(f"    - fichier texte : {len(lines)} lignes")
                for preview in lines[:3]:
                    print(f"      > {preview[:100]}")
        except Exception as exc:
            print(f"    - impossible d'inspecter ({exc})")


if __name__ == "__main__":
    main()
