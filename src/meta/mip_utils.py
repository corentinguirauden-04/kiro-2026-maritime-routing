"""Utilitaires Gurobi : résolution avec callback live et matheuristique Fix-and-Optimize."""

import time
from typing import Any, Callable, Hashable, Sequence


def solve_mip_with_callback(
    model: Any,
    extract_incumbent: Callable[[Any], Any],
    on_incumbent: Callable[[Any, float], None] | None = None,
    time_limit: float = 60.0,
    mip_gap: float = 1e-4,
    mip_focus: int = 1,
    threads: int = 0,
    verbose: bool = False,
) -> tuple[float, Any | None]:
    """Lance un modèle Gurobi avec sauvegarde en direct de chaque nouvel incumbent.

    Args:
        model: Modèle ``gurobipy.Model`` déjà construit (avec éventuel MIPStart).
        extract_incumbent: Fonction ``(getter) -> solution`` où ``getter(var)``
            renvoie la valeur courante d'une variable (fonctionne à la fois en
            callback ``cbGetSolution`` et en fin de résolution via ``var.X``).
        on_incumbent: Callback ``(solution, objectif)`` appelé dès qu'une meilleure
            solution entière est trouvée (typiquement connecté à ``SolutionManager.submit``).
        time_limit: Budget temps en secondes.
        mip_gap: Gap relatif d'arrêt (ex. ``1e-4``).
        mip_focus: Stratégie Gurobi (``1`` privilégie la recherche de solutions
            faisables rapidement, idéal en hackathon).
        threads: Nombre de threads (``0`` = automatique).
        verbose: Affiche la sortie Gurobi si True.

    Returns:
        Un couple ``(meilleur_objectif, meilleure_solution)``, ou ``(inf, None)``
        si aucune solution réalisable n'a été trouvée.
    """
    from gurobipy import GRB

    model.Params.OutputFlag = 1 if verbose else 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mip_gap
    model.Params.MIPFocus = mip_focus
    if threads > 0:
        model.Params.Threads = threads

    def callback(current_model: Any, where: int) -> None:
        if where == GRB.Callback.MIPSOL and on_incumbent is not None:
            objective = float(current_model.cbGet(GRB.Callback.MIPSOL_OBJ))
            solution = extract_incumbent(current_model.cbGetSolution)
            on_incumbent(solution, objective)

    model.optimize(callback if on_incumbent is not None else None)

    if model.SolCount == 0:
        return float("inf"), None

    best_solution = extract_incumbent(lambda var: var.X)
    return float(model.ObjVal), best_solution


def fix_and_optimize(
    model: Any,
    decision_vars: dict[Hashable, Any],
    initial_values: dict[Hashable, float],
    neighborhood_generator: Callable[[int], Sequence[Hashable]],
    time_limit: float = 120.0,
    subproblem_time_limit: float = 5.0,
    on_improvement: Callable[[dict[Hashable, float], float], None] | None = None,
    verbose: bool = False,
) -> tuple[float, dict[Hashable, float]]:
    """Matheuristique Fix-and-Optimize (MIP-LNS) sur un modèle Gurobi existant.

    À chaque itération, toutes les variables de ``decision_vars`` sont fixées à
    leur valeur courante sauf le sous-ensemble renvoyé par ``neighborhood_generator``
    (par exemple : une fenêtre temporelle, une usine, ou un petit groupe de camions).
    Le sous-PLNE est résolu rapidement et tout gain est immédiatement conservé.

    Args:
        model: Modèle ``gurobipy.Model`` complet du problème.
        decision_vars: Dictionnaire ``{cle: gurobipy.Var}`` des variables à fixer/libérer.
        initial_values: Affectation réalisable de départ ``{cle: valeur}``.
        neighborhood_generator: Fonction ``(iteration) -> cles_liberees``.
        time_limit: Budget temps global en secondes.
        subproblem_time_limit: Temps maximal par sous-PLNE en secondes.
        on_improvement: Callback ``(valeurs_courantes, objectif)`` appelé à chaque gain.
        verbose: Affiche les logs Gurobi si True.

    Returns:
        Un couple ``(meilleur_objectif, meilleures_valeurs)``.
    """
    model.Params.OutputFlag = 1 if verbose else 0
    model.Params.MIPFocus = 1

    # Mémorise les bornes d'origine pour les restaurer proprement sur les variables libérées.
    original_bounds = {
        key: (var.LB, var.UB) for key, var in decision_vars.items()
    }
    current_values = dict(initial_values)
    best_cost = float("inf")

    start_time = time.perf_counter()
    iteration = 0

    try:
        while True:
            remaining = time_limit - (time.perf_counter() - start_time)
            if remaining <= 0.2:
                break

            free_keys = set(neighborhood_generator(iteration))
            for key, var in decision_vars.items():
                if key in free_keys:
                    lb, ub = original_bounds[key]
                    var.LB = lb
                    var.UB = ub
                else:
                    val = current_values[key]
                    var.LB = val
                    var.UB = val
                # Passe toujours la solution courante en MIPStart pour garantir la monotonie.
                var.Start = current_values[key]

            model.Params.TimeLimit = min(subproblem_time_limit, remaining)
            model.optimize()

            if model.SolCount > 0 and model.ObjVal < best_cost - 1e-7:
                best_cost = float(model.ObjVal)
                current_values = {key: float(var.X) for key, var in decision_vars.items()}
                if on_improvement is not None:
                    on_improvement(dict(current_values), best_cost)

            iteration += 1
    except KeyboardInterrupt:
        pass
    finally:
        # Restaure les bornes initiales du modèle pour laisser l'objet propre.
        for key, (lb, ub) in original_bounds.items():
            decision_vars[key].LB = lb
            decision_vars[key].UB = ub

    return best_cost, current_values
