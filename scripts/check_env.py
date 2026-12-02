"""Diagnostic de l'environnement local (paquets, Gurobi, CP-SAT, Numba).

Vérifie que les bibliothèques, la licence Gurobi complète et les solveurs sont
opérationnels sur le poste de travail.
"""

import importlib
import os
import platform
import sys
from pathlib import Path


def _check_package(module_name: str) -> tuple[bool, str]:
    """Tente d'importer un module et renvoie son numéro de version."""
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "installé")
        return True, str(version)
    except Exception as exc:
        return False, f"absent ({exc})"


def _check_gurobi_full_license() -> tuple[bool, str]:
    """Vérifie qu'une licence Gurobi non restreinte (> 2000 variables) est active."""
    try:
        import gurobipy as gp

        model = gp.Model("env_check")
        model.Params.OutputFlag = 0
        # 2500 variables dépassent volontairement la limite (2000) de la licence pip restreinte.
        model.addVars(2500)
        model.optimize()
        version = ".".join(str(x) for x in gp.gurobi.version())
        lic_env = os.environ.get("GRB_LICENSE_FILE", "emplacement par défaut")
        return True, f"OK (v{version}, licence complète >2000 vars, source={lic_env})"
    except Exception as exc:
        return False, f"ÉCHEC ({exc})"


def _check_cpsat() -> tuple[bool, str]:
    """Exécute un mini-modèle OR-Tools CP-SAT."""
    try:
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        x = model.new_bool_var("x")
        model.maximize(x)
        solver = cp_model.CpSolver()
        status = solver.solve(model)
        if status == cp_model.OPTIMAL and solver.value(x) == 1:
            return True, "OK"
        return False, f"statut inattendu ({solver.status_name(status)})"
    except Exception as exc:
        return False, f"ÉCHEC ({exc})"


def _check_numba() -> tuple[bool, str]:
    """Vérifie la compilation JIT Numba si le paquet est installé."""
    try:
        from numba import njit

        @njit
        def _add(a: int, b: int) -> int:
            return a + b

        assert _add(2, 3) == 5
        return True, "OK (@njit opérationnel)"
    except ImportError:
        return False, "non installé (optionnel : `pip install numba`)"
    except Exception as exc:
        return False, f"ÉCHEC ({exc})"


def main() -> None:
    """Affiche un rapport complet de diagnostic de la machine."""
    print("=== Diagnostic environnement KIRO 2026 ===")
    print(f"Python  : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"CPU     : {os.cpu_count() or 1} cœurs logiques")
    print(f"Dossier : {Path.cwd()}")

    print("\n--- Paquets Python ---")
    packages = [
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "networkx",
        "numba",
        "gurobipy",
        "ortools",
    ]
    for pkg in packages:
        ok, info = _check_package(pkg)
        tag = "[OK]  " if ok else "[MANQ]"
        print(f"  {tag} {pkg:<12} {info}")

    print("\n--- Tests solveurs et accélération ---")
    checks = [
        ("Gurobi (licence)", _check_gurobi_full_license()),
        ("OR-Tools CP-SAT", _check_cpsat()),
        ("Numba JIT", _check_numba()),
    ]
    for label, (ok, info) in checks:
        tag = "[OK]  " if ok else "[ATTN]"
        print(f"  {tag} {label:<18} {info}")

    print("\n--- Dossiers du projet ---")
    for folder in ("data", "best_solutions", "src/problem", "src/solvers"):
        exists = Path(folder).exists()
        tag = "[OK]  " if exists else "[MANQ]"
        print(f"  {tag} {folder}")


if __name__ == "__main__":
    main()
