"""Descente à Voisinage Variable (VND) pour l'intensification locale déterministe."""

import time
from typing import Callable, Sequence, TypeVar

SolutionT = TypeVar("SolutionT")


def run_vnd(
    initial_solution: SolutionT,
    neighborhoods: Sequence[Callable[[SolutionT], tuple[SolutionT, float] | None]],
    cost_fn: Callable[[SolutionT], float],
    time_limit: float = 30.0,
    on_new_best: Callable[[SolutionT, float], None] | None = None,
) -> tuple[SolutionT, float]:
    """Explore séquentiellement une liste ordonnée de voisinages (du plus rapide au plus riche).

    Principe VND : on parcourt les voisinages ``N_0, N_1, ..., N_{k-1}``. Dès que
    ``N_i`` trouve une amélioration stricte, on adopte la nouvelle solution et on
    repart immédiatement de ``N_0`` (le voisinage le moins coûteux). La descente
    s'arrête lorsqu'aucun voisinage n'améliore la solution ou que ``time_limit``
    est atteint.

    Args:
        initial_solution: Solution de départ.
        neighborhoods: Fonctions ``(solution) -> (voisin_ameliore, nouveau_cout) | None``.
            Chaque opérateur renvoie ``None`` (ou un coût non améliorant) s'il ne
            trouve pas de mouvement améliorant.
        cost_fn: Fonction calculant le coût initial exact.
        time_limit: Budget temps horloge en secondes.
        on_new_best: Callback optionnel ``(solution, cout)`` appelé à chaque amélioration.

    Returns:
        Un couple ``(meilleure_solution, meilleur_cout)`` (optimum local pour tous
        les voisinages si le budget temps n'est pas épuisé).
    """
    current = initial_solution
    current_cost = cost_fn(current)
    start_time = time.perf_counter()

    idx = 0
    try:
        while idx < len(neighborhoods):
            if time.perf_counter() - start_time >= time_limit:
                break

            proposal = neighborhoods[idx](current)
            if proposal is not None:
                candidate, candidate_cost = proposal
                if candidate_cost < current_cost - 1e-9:
                    current = candidate
                    current_cost = candidate_cost
                    if on_new_best is not None:
                        on_new_best(current, current_cost)
                    # Retour au premier voisinage (le plus rapide) après toute amélioration.
                    idx = 0
                    continue
            idx += 1
    except KeyboardInterrupt:
        pass

    return current, current_cost
