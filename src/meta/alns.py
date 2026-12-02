"""Recherche à Grand Voisinage Adaptatif (ALNS) avec Recuit Simulé piloté par le temps."""

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Generic, Sequence, TypeVar

SolutionT = TypeVar("SolutionT")


@dataclass
class ALNSConfig:
    """Hyperparamètres pilotant le budget temps, le refroidissement et les poids ALNS.

    Attributes:
        time_limit: Budget temps horloge en secondes.
        start_temp_ratio: Fraction du coût initial acceptée avec probabilité 0.5 à t=0.
        end_temp_ratio: Rapport température finale / température initiale à t=time_limit.
        segment_size: Nombre d'itérations entre deux mises à jour des poids d'opérateurs.
        reaction_factor: Facteur de lissage exponentiel (rho dans [0, 1]) des poids.
        score_new_best: Récompense lorsqu'une paire d'opérateurs bat le record global.
        score_better: Récompense lorsqu'une paire améliore la solution courante.
        score_accepted: Récompense lorsqu'une dégradation est acceptée par recuit.
        min_weight: Poids plancher empêchant l'extinction définitive d'un opérateur.
        reheat_stagnation_iters: Nombre d'itérations sans nouveau record avant un
            réchauffage partiel de la température (``0`` = désactivé).
        reheat_factor: Fraction de la température initiale rétablie lors d'un réchauffage.
        restart_from_best_iters: Nombre d'itérations sans nouveau record avant de
            repartir depuis la meilleure solution connue (``0`` = désactivé).
        seed: Graine aléatoire pour la reproductibilité.
    """

    time_limit: float = 60.0
    start_temp_ratio: float = 0.05
    end_temp_ratio: float = 1e-4
    segment_size: int = 100
    reaction_factor: float = 0.2
    score_new_best: float = 10.0
    score_better: float = 5.0
    score_accepted: float = 1.0
    min_weight: float = 0.1
    reheat_stagnation_iters: int = 0
    reheat_factor: float = 0.25
    restart_from_best_iters: int = 0
    seed: int = 42


class ALNS(Generic[SolutionT]):
    """Moteur ALNS indépendant du problème, calibré automatiquement en température."""

    def __init__(
        self,
        destroy_ops: Sequence[Callable[[SolutionT, random.Random], SolutionT]],
        repair_ops: Sequence[Callable[[SolutionT, random.Random], SolutionT]],
        cost_fn: Callable[[SolutionT], float],
        clone_fn: Callable[[SolutionT], SolutionT],
        config: ALNSConfig | None = None,
        local_search_fn: Callable[[SolutionT], SolutionT] | None = None,
        on_new_best: Callable[[SolutionT, float], None] | None = None,
    ) -> None:
        """Initialise le moteur ALNS.

        Args:
            destroy_ops: Opérateurs de destruction ``(solution, rng) -> solution_partielle``.
            repair_ops: Opérateurs de réparation ``(solution_partielle, rng) -> solution``.
            cost_fn: Fonction d'évaluation exacte (ou pénalisée) à minimiser.
            clone_fn: Fonction de copie profonde d'une solution.
            config: Configuration optionnelle ``ALNSConfig``.
            local_search_fn: Intensification locale optionnelle appliquée après réparation.
            on_new_best: Callback ``(meilleure_solution, meilleur_cout)`` appelé à chaque record.
        """
        if not destroy_ops or not repair_ops:
            raise ValueError(
                "ALNS nécessite au moins un opérateur de destruction et un de réparation."
            )

        self.destroy_ops = list(destroy_ops)
        self.repair_ops = list(repair_ops)
        self.cost_fn = cost_fn
        self.clone_fn = clone_fn
        self.config = config or ALNSConfig()
        self.local_search_fn = local_search_fn
        self.on_new_best = on_new_best

    @staticmethod
    def _select_index(weights: list[float], rng: random.Random) -> int:
        """Tire un indice d'opérateur par roulette proportionnelle aux poids."""
        total_weight = sum(weights)
        threshold = rng.uniform(0.0, total_weight)
        cumulative = 0.0
        for index, weight in enumerate(weights):
            cumulative += weight
            if threshold <= cumulative:
                return index
        return len(weights) - 1

    def _update_weights(
        self, weights: list[float], scores: list[float], uses: list[int]
    ) -> None:
        """Met à jour les poids adaptatifs en fin de segment puis réinitialise les compteurs."""
        reaction = self.config.reaction_factor
        for index in range(len(weights)):
            if uses[index] > 0:
                avg_score = scores[index] / uses[index]
                weights[index] = max(
                    self.config.min_weight,
                    (1.0 - reaction) * weights[index] + reaction * avg_score,
                )
            scores[index] = 0.0
            uses[index] = 0

    def run(self, initial_solution: SolutionT) -> tuple[SolutionT, float]:
        """Exécute la boucle ALNS jusqu'à expiration de ``config.time_limit`` ou interruption.

        Args:
            initial_solution: Solution de départ (non modifiée sur place).

        Returns:
            Un couple ``(meilleure_solution, meilleur_cout)``.
        """
        cfg = self.config
        rng = random.Random(cfg.seed)

        current = self.clone_fn(initial_solution)
        current_cost = self.cost_fn(current)
        best = self.clone_fn(current)
        best_cost = current_cost

        if self.on_new_best is not None:
            self.on_new_best(best, best_cost)

        # Calibration automatique : une dégradation de start_temp_ratio * échelle
        # est acceptée avec probabilité 0.5 au début de la recherche.
        base_scale = max(abs(current_cost), 1.0)
        start_temp = max(-base_scale * cfg.start_temp_ratio / math.log(0.5), 1e-6)
        end_temp = max(start_temp * cfg.end_temp_ratio, 1e-9)

        destroy_weights = [1.0] * len(self.destroy_ops)
        repair_weights = [1.0] * len(self.repair_ops)
        destroy_scores = [0.0] * len(self.destroy_ops)
        repair_scores = [0.0] * len(self.repair_ops)
        destroy_uses = [0] * len(self.destroy_ops)
        repair_uses = [0] * len(self.repair_ops)

        start_time = time.perf_counter()
        iteration = 0
        stagnation = 0
        reheat_floor = 0.0

        try:
            while True:
                elapsed = time.perf_counter() - start_time
                if elapsed >= cfg.time_limit:
                    break

                # Refroidissement géométrique piloté par le temps écoulé pour rester
                # indépendant de la vitesse d'itération selon la taille de l'instance.
                progress = min(elapsed / max(cfg.time_limit, 1e-9), 1.0)
                temperature = max(
                    start_temp * ((end_temp / start_temp) ** progress),
                    reheat_floor,
                )
                reheat_floor *= 0.995

                destroy_idx = self._select_index(destroy_weights, rng)
                repair_idx = self._select_index(repair_weights, rng)
                destroy_uses[destroy_idx] += 1
                repair_uses[repair_idx] += 1

                candidate = self.clone_fn(current)
                candidate = self.destroy_ops[destroy_idx](candidate, rng)
                candidate = self.repair_ops[repair_idx](candidate, rng)
                if self.local_search_fn is not None:
                    candidate = self.local_search_fn(candidate)

                candidate_cost = self.cost_fn(candidate)
                delta = candidate_cost - current_cost

                accepted = False
                reward = 0.0
                if delta < -1e-9:
                    accepted = True
                    reward = cfg.score_better
                elif temperature > 1e-12 and delta < 50.0 * temperature:
                    # Borne delta/T < 50 pour éviter tout underflow inutile de math.exp.
                    if rng.random() < math.exp(-delta / temperature):
                        accepted = True
                        reward = cfg.score_accepted

                new_global_best = False
                if accepted:
                    current = candidate
                    current_cost = candidate_cost
                    if current_cost < best_cost - 1e-9:
                        best = self.clone_fn(current)
                        best_cost = current_cost
                        reward = cfg.score_new_best
                        new_global_best = True
                        stagnation = 0
                        if self.on_new_best is not None:
                            self.on_new_best(best, best_cost)

                if not new_global_best:
                    stagnation += 1
                    if (
                        cfg.restart_from_best_iters > 0
                        and stagnation % cfg.restart_from_best_iters == 0
                    ):
                        current = self.clone_fn(best)
                        current_cost = best_cost
                    if (
                        cfg.reheat_stagnation_iters > 0
                        and stagnation % cfg.reheat_stagnation_iters == 0
                    ):
                        reheat_floor = start_temp * cfg.reheat_factor

                destroy_scores[destroy_idx] += reward
                repair_scores[repair_idx] += reward
                iteration += 1

                if iteration % cfg.segment_size == 0:
                    self._update_weights(destroy_weights, destroy_scores, destroy_uses)
                    self._update_weights(repair_weights, repair_scores, repair_uses)
        except KeyboardInterrupt:
            # Restitue proprement le meilleur record atteint en cas d'arrêt manuel.
            pass

        return best, best_cost
