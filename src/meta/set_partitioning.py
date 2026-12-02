"""Matheuristique de Set Partitioning / Set Covering (Gurobi ou secours HiGHS/SciPy)."""

from collections import defaultdict
from typing import Any, Callable, Hashable, Sequence


def _solve_with_highs(
    items: Sequence[Hashable],
    keys: list[frozenset[Hashable]],
    costs: list[float],
    payloads: list[Any],
    time_limit: float,
    covering: bool,
) -> tuple[float, list[Any]]:
    """Résout le Set Partitioning / Covering via HiGHS (``scipy.optimize.milp``), sans licence."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    num_rows = len(items)
    num_cols = len(keys)
    item_to_row = {item: row for row, item in enumerate(items)}

    rows: list[int] = []
    cols: list[int] = []
    for col_idx, subset in enumerate(keys):
        for item in subset:
            row_idx = item_to_row.get(item)
            if row_idx is not None:
                rows.append(row_idx)
                cols.append(col_idx)

    matrix = csc_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(num_rows, num_cols),
    )
    lower = np.ones(num_rows, dtype=np.float64)
    upper = np.full(num_rows, np.inf if covering else 1.0, dtype=np.float64)

    result = milp(
        c=np.asarray(costs, dtype=np.float64),
        integrality=np.ones(num_cols, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": time_limit},
    )
    if result.x is None or not result.success and result.fun is None:
        return float("inf"), []

    chosen_payloads = [
        payloads[i] for i in range(num_cols) if result.x[i] > 0.5
    ]
    return float(result.fun), chosen_payloads


def _solve_with_gurobi(
    items: Sequence[Hashable],
    keys: list[frozenset[Hashable]],
    costs: list[float],
    payloads: list[Any],
    time_limit: float,
    covering: bool,
    mip_start_subsets: Sequence[frozenset[Hashable]] | None,
    threads: int,
    verbose: bool,
    on_incumbent: Callable[[list[Any], float], None] | None,
) -> tuple[float, list[Any]]:
    """Résout le Set Partitioning / Covering via Gurobi avec MIPStart et callback live."""
    import gurobipy as gp
    from gurobipy import GRB

    model = gp.Model("set_partitioning")
    model.Params.OutputFlag = 1 if verbose else 0
    model.Params.TimeLimit = time_limit
    if threads > 0:
        model.Params.Threads = threads

    selection_vars = model.addVars(len(keys), obj=costs, vtype=GRB.BINARY, name="x")

    item_to_columns: dict[Hashable, list[int]] = defaultdict(list)
    for col_idx, subset in enumerate(keys):
        for item in subset:
            item_to_columns[item].append(col_idx)

    for item in items:
        columns = item_to_columns.get(item, [])
        coverage_expr = gp.quicksum(selection_vars[col] for col in columns)
        if covering:
            model.addConstr(coverage_expr >= 1, name=f"cov_{item}")
        else:
            model.addConstr(coverage_expr == 1, name=f"part_{item}")

    if mip_start_subsets is not None:
        start_set = set(mip_start_subsets)
        for col_idx, subset in enumerate(keys):
            selection_vars[col_idx].Start = 1.0 if subset in start_set else 0.0

    var_list = [selection_vars[i] for i in range(len(keys))]

    def incumbent_callback(current_model: gp.Model, where: int) -> None:
        if where == GRB.Callback.MIPSOL and on_incumbent is not None:
            values = current_model.cbGetSolution(var_list)
            objective = float(current_model.cbGet(GRB.Callback.MIPSOL_OBJ))
            chosen = [payloads[i] for i, val in enumerate(values) if val > 0.5]
            on_incumbent(chosen, objective)

    model.optimize(incumbent_callback if on_incumbent is not None else None)

    if model.SolCount == 0:
        return float("inf"), []

    chosen_payloads = [
        payloads[i] for i in range(len(keys)) if selection_vars[i].X > 0.5
    ]
    return float(model.ObjVal), chosen_payloads


def solve_set_partitioning(
    items: Sequence[Hashable],
    pool: dict[frozenset[Hashable], tuple[float, Any]],
    time_limit: float = 60.0,
    covering: bool = False,
    mip_start_subsets: Sequence[frozenset[Hashable]] | None = None,
    threads: int = 0,
    verbose: bool = False,
    on_incumbent: Callable[[list[Any], float], None] | None = None,
    backend: str = "auto",
) -> tuple[float, list[Any]]:
    """Recombine un pool de colonnes/tournées/camions via un PLNE binaire.

    Toutes les non-linéarités métier (temps de trajet, pénalités de rayon, règles
    d'empilement ou de chargement d'un camion) sont absorbées dans le coût précalculé
    de chaque colonne du ``pool``, laissant au solveur un pur problème linéaire.

    Args:
        items: Univers des éléments à couvrir (commandes, lots, pièces, etc.).
        pool: Dictionnaire ``{sous_ensemble: (cout, payload)}`` conservant le meilleur
            payload pour chaque sous-ensemble d'éléments.
        time_limit: Limite de temps en secondes.
        covering: Si True, résout un Set Covering (``>= 1``) au lieu d'un
            Set Partitioning exact (``== 1``).
        mip_start_subsets: Sélection faisable initiale passée en MIPStart (Gurobi).
        threads: Nombre de threads Gurobi (``0`` = réglage automatique).
        verbose: Affiche les logs du solveur si True.
        on_incumbent: Callback ``(payloads_choisis, objectif)`` déclenché à chaque
            nouvel incumbent entier (Gurobi) ou sur la solution finale (HiGHS).
        backend: Solveur utilisé : ``"auto"`` (essaie Gurobi puis bascule sur HiGHS
            si Gurobi est absent ou bridé en taille), ``"gurobi"`` ou ``"highs"``.

    Returns:
        Un couple ``(valeur_objectif, payloads_choisis)``, ou ``(inf, [])`` si aucune
        solution réalisable n'est trouvée.
    """
    if not pool or not items:
        return float("inf"), []

    keys = list(pool.keys())
    costs = [pool[subset][0] for subset in keys]
    payloads = [pool[subset][1] for subset in keys]

    if backend not in ("auto", "gurobi", "highs"):
        raise ValueError(f"Backend inconnu : {backend!r} (attendu 'auto', 'gurobi' ou 'highs').")

    if backend in ("auto", "gurobi"):
        try:
            return _solve_with_gurobi(
                items=items,
                keys=keys,
                costs=costs,
                payloads=payloads,
                time_limit=time_limit,
                covering=covering,
                mip_start_subsets=mip_start_subsets,
                threads=threads,
                verbose=verbose,
                on_incumbent=on_incumbent,
            )
        except Exception as exc:
            # En mode auto, bascule proprement sur HiGHS (SciPy) si la licence Gurobi
            # est absente ou limitée à 2000 variables (ex. sur les PC Linux distants).
            is_license_or_import = isinstance(exc, ImportError) or (
                "license" in str(exc).lower()
                or "size-limited" in str(exc).lower()
                or "gurobi" in type(exc).__name__.lower()
            )
            if backend == "gurobi" or not is_license_or_import:
                raise

    obj, chosen = _solve_with_highs(
        items=items,
        keys=keys,
        costs=costs,
        payloads=payloads,
        time_limit=time_limit,
        covering=covering,
    )
    if on_incumbent is not None and chosen:
        on_incumbent(chosen, obj)
    return obj, chosen
