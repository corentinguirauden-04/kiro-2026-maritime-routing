"""Exporte un bundle de code autonome et minimal (< 3 000 lignes) pour remise au jury KIRO.

Ce script applique un *tree-shaking* statique (AST) à partir de ``src/problem/adapter.py``
et des seuls solveurs gagnants :
- n'inclut que les modules ``src/`` réellement importés (élimine automatiquement les
  métaheuristiques non utilisées, les solveurs expérimentaux abandonnés, ``scripts/``,
  ``docs/``, ``tests/`` et ``.agents/``) ;
- génère un point d'entrée autonome ``main.py`` reproductible (~45 lignes) ;
- compte le nombre exact de lignes Python de tout le bundle et vérifie la limite
  officielle de **< 3 000 lignes** ;
- produit en option une archive ``.zip`` propre prête à remettre au jury.
"""

import argparse
import ast
import json
import shutil
import sys
import zipfile
from collections import deque
from pathlib import Path
from typing import Any

# Permet l'exécution directe via `python scripts/export_code.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_init_reexports(init_path: Path) -> dict[str, str]:
    """Associe chaque symbole ré-exporté dans un ``__init__.py`` à son module source ``src.xxx``."""
    mapping: dict[str, str] = {}
    if not init_path.exists():
        return mapping
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
            for alias in node.names:
                exported_name = alias.asname or alias.name
                mapping[exported_name] = node.module
    return mapping


def _module_to_file(project_root: Path, module_name: str) -> Path | None:
    """Convertit un nom de module ``src.a.b`` en chemin de fichier ``.py`` existant."""
    parts = module_name.split(".")
    py_file = project_root.joinpath(*parts).with_suffix(".py")
    if py_file.is_file():
        return py_file
    pkg_init = project_root.joinpath(*parts, "__init__.py")
    if pkg_init.is_file():
        return pkg_init
    return None


def collect_required_src_files(
    project_root: Path,
    solver_modules: list[str],
) -> list[Path]:
    """Parcourt l'AST pour collecter uniquement les fichiers ``src/`` utiles aux solveurs retenus."""
    meta_reexports = _parse_init_reexports(project_root / "src" / "meta" / "__init__.py")
    core_reexports = _parse_init_reexports(project_root / "src" / "core" / "__init__.py")

    entry_modules = [
        "src.core.interface",
        "src.core.manager",
        "src.problem.adapter",
        *[f"src.solvers.{name}" for name in solver_modules],
    ]

    visited: set[Path] = set()
    queue: deque[Path] = deque()

    for mod_name in entry_modules:
        path = _module_to_file(project_root, mod_name)
        if path is None:
            raise FileNotFoundError(f"Module introuvable : {mod_name}")
        if path not in visited:
            visited.add(path)
            queue.append(path)

    while queue:
        current_file = queue.popleft()
        tree = ast.parse(current_file.read_text(encoding="utf-8"), filename=str(current_file))
        for node in ast.walk(tree):
            target_modules: list[str] = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src."):
                        target_modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src"):
                # Résolution fine des ré-exports `from src.meta import ALNS` pour éviter
                # d'embarquer les 6 autres modules de src/meta/ non utilisés.
                if node.module == "src.meta":
                    for alias in node.names:
                        submod = meta_reexports.get(alias.name)
                        if submod:
                            target_modules.append(submod)
                        else:
                            target_modules.append(f"src.meta.{alias.name}")
                elif node.module == "src.core":
                    for alias in node.names:
                        submod = core_reexports.get(alias.name)
                        if submod:
                            target_modules.append(submod)
                        else:
                            target_modules.append(f"src.core.{alias.name}")
                else:
                    target_modules.append(node.module)
                    for alias in node.names:
                        cand = _module_to_file(project_root, f"{node.module}.{alias.name}")
                        if cand is not None:
                            target_modules.append(f"{node.module}.{alias.name}")

            for mod_name in target_modules:
                resolved = _module_to_file(project_root, mod_name)
                if resolved is not None and resolved.name != "__init__.py" and resolved not in visited:
                    visited.add(resolved)
                    queue.append(resolved)

    return sorted(visited)


def _generate_minimal_init(init_source: Path, included_modules: set[str]) -> str:
    """Filtre un ``__init__.py`` pour ne ré-exporter que les sous-modules réellement embarqués."""
    if not init_source.exists():
        return ""
    lines: list[str] = []
    tree = ast.parse(init_source.read_text(encoding="utf-8"), filename=str(init_source))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in included_modules:
            names = ", ".join(
                f"{a.name} as {a.asname}" if a.asname else a.name for a in node.names
            )
            lines.append(f"from {node.module} import {names}")
    return ("\n".join(lines) + "\n") if lines else ""


def _generate_standalone_main(solver_modules: list[str], default_time_limit: float) -> str:
    """Génère un script ``main.py`` concis et autonome reproduisant le pipeline gagnant."""
    solvers_literal = repr(solver_modules)
    return f'''"""Point d'entrée autonome KIRO 2026 pour reproduire les solutions."""

import argparse
import importlib
import inspect
from pathlib import Path

from src.core.manager import SolutionManager
from src.problem.adapter import build_adapter, list_instance_paths

SOLVERS = {solvers_literal}


def run_solver(solve_fn, instance, manager, time_limit: float, seed: int) -> None:
    params = inspect.signature(solve_fn).parameters
    kwargs = {{"time_limit": time_limit}}
    if "seed" in params:
        kwargs["seed"] = seed
    solve_fn(instance, manager, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécute le pipeline de résolution KIRO 2026.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("solutions"))
    parser.add_argument("--time-limit", type=float, default={default_time_limit})
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adapter = build_adapter(args.data_dir)
    instances = list_instance_paths(args.data_dir)
    per_solver_budget = args.time_limit / max(len(SOLVERS), 1)
    total_cost = 0.0

    for inst_path in instances:
        instance = adapter.load_instance(inst_path)
        manager = SolutionManager(adapter, instance, inst_path.stem, args.output_dir)
        for solver_name in SOLVERS:
            mod = importlib.import_module(f"src.solvers.{{solver_name}}")
            run_solver(mod.solve, instance, manager, per_solver_budget, args.seed)
        cost = manager.current_best_cost()
        total_cost += cost
        print(f"{{inst_path.stem:<24}} cost={{cost:.2f}}")

    print(f"TOTAL = {{total_cost:.2f}}")


if __name__ == "__main__":
    main()
'''


def detect_solvers_from_best(project_root: Path, best_dir: Path) -> list[str]:
    """Détecte les modules ``src/solvers/*.py`` référencés dans ``best_solutions/*.meta.json``."""
    available = {
        p.stem for p in (project_root / "src" / "solvers").glob("*.py") if not p.name.startswith("_")
    }
    detected: list[str] = []
    if best_dir.exists():
        for meta_file in sorted(best_dir.glob("*.meta.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                solver_name = str(meta.get("solver", ""))
                if solver_name in available and solver_name not in detected:
                    detected.append(solver_name)
            except Exception:
                continue
    return detected


def build_minimal_package(
    project_root: Path,
    output_dir: Path,
    solver_modules: list[str],
    default_time_limit: float = 300.0,
    max_lines: int = 3000,
    zip_path: Path | None = None,
) -> dict[str, Any]:
    """Construit un dossier de code autonome minimal et vérifie la limite de lignes."""
    required_files = collect_required_src_files(project_root, solver_modules)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    included_modules: set[str] = set()
    package_dirs: set[Path] = set()

    for src_file in required_files:
        rel = src_file.relative_to(project_root)
        dest = output_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dest)
        mod_name = ".".join(rel.with_suffix("").parts)
        included_modules.add(mod_name)
        # Marque tous les dossiers parents sous src/ comme packages Python.
        cur = rel.parent
        while cur != Path("."):
            package_dirs.add(cur)
            cur = cur.parent

    # Génère des __init__.py minimaux ne ré-exportant que les modules inclus.
    for rel_dir in sorted(package_dirs):
        init_dest = output_dir / rel_dir / "__init__.py"
        init_src = project_root / rel_dir / "__init__.py"
        if rel_dir in (Path("src/meta"), Path("src/core")):
            content = _generate_minimal_init(init_src, included_modules)
        else:
            content = ""
        init_dest.write_text(content, encoding="utf-8")

    # Génère main.py autonome + requirements.txt + court README d'exécution.
    main_path = output_dir / "main.py"
    main_path.write_text(
        _generate_standalone_main(solver_modules, default_time_limit),
        encoding="utf-8",
    )

    req_src = project_root / "requirements.txt"
    if req_src.exists():
        shutil.copy2(req_src, output_dir / "requirements.txt")

    readme_text = (
        "# KIRO 2026 — Code de résolution\n\n"
        "## Installation\n\n"
        "```bash\n"
        "pip install -r requirements.txt\n"
        "```\n\n"
        "## Exécution\n\n"
        "```bash\n"
        f"python main.py --data-dir data --output-dir solutions --time-limit {int(default_time_limit)}\n"
        "```\n"
    )
    (output_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # Compte exact des lignes Python de tout le bundle remis.
    file_counts: list[tuple[str, int, int]] = []
    total_lines = 0
    total_non_empty = 0
    for py_file in sorted(output_dir.rglob("*.py")):
        raw_lines = py_file.read_text(encoding="utf-8").splitlines()
        non_empty = sum(1 for line in raw_lines if line.strip())
        rel_str = py_file.relative_to(output_dir).as_posix()
        file_counts.append((rel_str, len(raw_lines), non_empty))
        total_lines += len(raw_lines)
        total_non_empty += non_empty

    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(output_dir.rglob("*")):
                if item.is_file():
                    archive.write(item, arcname=item.relative_to(output_dir).as_posix())

    return {
        "output_dir": str(output_dir),
        "zip_path": str(zip_path) if zip_path is not None else None,
        "solvers": list(solver_modules),
        "files": file_counts,
        "total_lines": total_lines,
        "total_non_empty_lines": total_non_empty,
        "max_lines": max_lines,
        "within_limit": total_lines < max_lines,
    }


def main() -> None:
    """Point d'entrée CLI pour générer le bundle de code minimal (< 3 000 lignes)."""
    parser = argparse.ArgumentParser(
        description="Exporte le code minimal reproductible (< 3000 lignes) pour remise au jury KIRO."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=None,
        help="Modules gagnants sous src/solvers/ (ex. baseline meta_solver finisher). "
        "Si omis, détection automatique depuis best_solutions/*.meta.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code_submission"),
        help="Dossier cible du bundle minimal (ignoré par Git).",
    )
    parser.add_argument(
        "--zip",
        dest="zip_path",
        type=Path,
        default=Path("code_submission.zip"),
        help="Archive .zip à produire (défaut : code_submission.zip).",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Ne génère que le dossier code_submission/ sans archive .zip.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=300.0,
        help="Budget temps par défaut écrit dans main.py (en secondes).",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=3000,
        help="Plafond de lignes Python autorisé par le règlement.",
    )
    args = parser.parse_args()

    solvers = args.solvers or detect_solvers_from_best(PROJECT_ROOT, Path("best_solutions"))
    if not solvers:
        solvers = ["baseline"]
        print("Aucun solveur spécifié ou détecté dans best_solutions/ -> utilisation de ['baseline'].")

    zip_target = None if args.no_zip else args.zip_path
    report = build_minimal_package(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        solver_modules=solvers,
        default_time_limit=args.time_limit,
        max_lines=args.max_lines,
        zip_path=zip_target,
    )

    print(f"{'FICHIER PYTHON EXPORTÉ':<40} {'LIGNES':>8} {'NON-VIDES':>10}")
    print("-" * 62)
    for rel, n_lines, n_non_empty in report["files"]:
        print(f"{rel:<40} {n_lines:>8} {n_non_empty:>10}")
    print("-" * 62)
    status = "OK (< 3000)" if report["within_limit"] else "DÉPASSE LA LIMITE !"
    print(
        f"{'TOTAL':<40} {report['total_lines']:>8} {report['total_non_empty_lines']:>10}  [{status}]"
    )
    if report["zip_path"]:
        print(f"\nBundle prêt : {report['output_dir']}/ et {report['zip_path']}")
    if not report["within_limit"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
