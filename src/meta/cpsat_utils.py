"""Assistant OR-Tools CP-SAT avec export live des incumbents et CP-SAT LNS.

CP-SAT excelle sur les problèmes d'ordonnancement (contraintes ``AddNoOverlap``,
``AddCumulative``), de séquencement de chaînes d'assemblage (car sequencing) et
de chargement/bin-packing à variables entières — sans aucune licence, en local
(16 cœurs) comme sur les PC Linux de l'X (28 cœurs).
"""

import time
from typing import Any, Callable, TypeVar

SolutionT = TypeVar("SolutionT")


def solve_cpsat_with_callback(
    model: Any,
    extract_solution: Callable[[Callable[[Any], int]], Any],
    on_incumbent: Callable[[Any, float], None] | None = None,
    time_limit: float = 60.0,
    workers: int = 8,
    log_progress: bool = False,
) -> tuple[str, float, Any | None]:
    """Résout un ``CpModel`` OR-Tools en sauvegardant chaque solution améliorante en direct.

    Args:
        model: Instance ``ortools.sat.python.cp_model.CpModel`` déjà construite.
        extract_solution: Fonction ``(value_fn) -> solution`` où ``value_fn(var)``
            retourne la valeur entière d'une variable CP-SAT.
        on_incumbent: Callback optionnel ``(solution, objectif)`` appelé à chaque
            nouvel incumbent trouvé pendant la recherche.
        time_limit: Budget temps horloge en secondes.
        workers: Nombre de workers parallèles CP-SAT.
        log_progress: Active les logs détaillés CP-SAT si True.

    Returns:
        Un triplet ``(status_name, objectif, meilleure_solution)``. Si aucune
        solution réalisable n'est trouvée, renvoie ``(status_name, inf, None)``.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise ImportError(
            "ortools est requis pour solve_cpsat_with_callback. "
            "Installez-le via `pip install ortools`."
        ) from exc

    class _IncumbentCallback(cp_model.CpSolverSolutionCallback):
        def __init__(self) -> None:
            super().__init__()
            self.best_obj = float("inf")
            self.best_sol: Any | None = None

        def on_solution_callback(self) -> None:
            obj = float(self.objective_value)
            if obj < self.best_obj - 1e-9 or self.best_sol is None:
                sol = extract_solution(self.value)
                self.best_obj = obj
                self.best_sol = sol
                if on_incumbent is not None:
                    on_incumbent(sol, obj)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.log_search_progress = log_progress

    callback = _IncumbentCallback() if on_incumbent is not None else None
    status = solver.solve(model, callback)
    status_name = solver.status_name(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return status_name, float("inf"), None

    best_solution = extract_solution(solver.value)
    return status_name, float(solver.objective_value), best_solution


def cpsat_lns(
    initial_solution: SolutionT,
    cost_fn: Callable[[SolutionT], float],
    build_subproblem: Callable[
        [SolutionT, int],
        tuple[Any, Callable[[Callable[[Any], int]], SolutionT]] | None,
    ],
    time_limit: float = 120.0,
    subproblem_time_limit: float = 5.0,
    workers: int = 8,
    on_new_best: Callable[[SolutionT, float], None] | None = None,
) -> tuple[SolutionT, float]:
    """Matheuristique Large Neighborhood Search pilotée par OR-Tools CP-SAT.

    À chaque itération, ``build_subproblem(best_sol, iteration)`` fige la majorité
    de la solution et construit un sous-modèle ``CpModel`` sur un voisinage structuré
    (fenêtre temporelle, bloc de véhicules, groupe de camions ou de machines) en
    fournissant idéalement des ``add_hint`` depuis ``best_sol``. CP-SAT résout le
    sous-problème en quelques secondes et toute amélioration stricte est promue.

    Args:
        initial_solution: Solution réalisable initiale.
        cost_fn: Fonction de coût exacte (minimisation).
        build_subproblem: Fabrique ``(solution, iteration) -> (cp_model, extract_fn) | None``.
        time_limit: Budget temps global en secondes.
        subproblem_time_limit: Temps maximal par sous-problème CP-SAT (s).
        workers: Nombre de workers parallèles CP-SAT.
        on_new_best: Callback ``(solution, cout)`` appelé à chaque amélioration.

    Returns:
        Un couple ``(meilleure_solution, meilleur_cout)``.
    """
    best_solution = initial_solution
    best_cost = cost_fn(best_solution)
    if on_new_best is not None:
        on_new_best(best_solution, best_cost)

    start_time = time.perf_counter()
    iteration = 0

    try:
        while True:
            remaining = time_limit - (time.perf_counter() - start_time)
            if remaining <= 0.25:
                break

            built = build_subproblem(best_solution, iteration)
            iteration += 1
            if built is None:
                continue

            sub_model, extract_fn = built
            sub_budget = min(subproblem_time_limit, remaining)
            _, _, candidate = solve_cpsat_with_callback(
                model=sub_model,
                extract_solution=extract_fn,
                time_limit=sub_budget,
                workers=workers,
            )
            if candidate is None:
                continue

            cand_cost = cost_fn(candidate)
            if cand_cost < best_cost - 1e-9:
                best_solution = candidate
                best_cost = cand_cost
                if on_new_best is not None:
                    on_new_best(best_solution, best_cost)
    except KeyboardInterrupt:
        pass

    return best_solution, best_cost
