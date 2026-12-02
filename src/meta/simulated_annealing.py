"""Recuit Simulé rapide à mouvements incrémentaux (sans copie à chaque itération)."""

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

SolutionT = TypeVar("SolutionT")
MoveT = TypeVar("MoveT")


@dataclass
class SAConfig:
    """Hyperparamètres du Recuit Simulé piloté par le temps.

    Attributes:
        time_limit: Budget temps horloge en secondes.
        start_temp_ratio: Fraction du coût initial acceptée avec probabilité 0.5 à t=0.
        end_temp_ratio: Rapport température finale / température initiale.
        reheat_stagnation_iters: Nombre d'itérations sans record avant réchauffage
            partiel (``0`` pour désactiver le réchauffage).
        reheat_factor: Fraction de la température initiale rétablie lors d'un réchauffage.
        seed: Graine aléatoire pour la reproductibilité.
    """

    time_limit: float = 60.0
    start_temp_ratio: float = 0.03
    end_temp_ratio: float = 1e-4
    reheat_stagnation_iters: int = 0
    reheat_factor: float = 0.25
    seed: int = 42


class SimulatedAnnealing(Generic[SolutionT, MoveT]):
    """Moteur de Recuit Simulé à évaluation incrémentale en O(1) / O(k).

    Particulièrement adapté aux problèmes d'ordonnancement de chaînes (car sequencing),
    de chargement de camions (bin packing) ou d'affectation où tester un échange
    élémentaire (swap, relocate, 2-opt) sans cloner la solution complète permet
    d'explorer des millions de voisins en quelques minutes.
    """

    def __init__(
        self,
        propose_move: Callable[[SolutionT, random.Random], tuple[MoveT, float] | None],
        apply_move: Callable[[SolutionT, MoveT], None],
        cost_fn: Callable[[SolutionT], float],
        clone_fn: Callable[[SolutionT], SolutionT],
        config: SAConfig | None = None,
        on_new_best: Callable[[SolutionT, float], None] | None = None,
    ) -> None:
        """Initialise le moteur de Recuit Simulé incrémental.

        Args:
            propose_move: Fonction ``(solution, rng) -> (move, delta_cost)`` ou ``None``
                si le mouvement tiré est infaisable (rejet immédiat sans modification).
            apply_move: Fonction ``(solution, move) -> None`` appliquant le mouvement
                sur place uniquement lorsqu'il est accepté.
            cost_fn: Fonction calculant le coût exact de départ (et utilisé pour
                resynchroniser le coût courant à chaque record).
            clone_fn: Fonction de copie profonde appelée uniquement lors d'un nouveau record.
            config: Configuration optionnelle ``SAConfig``.
            on_new_best: Callback ``(meilleure_solution, meilleur_cout)`` appelé à chaque record.
        """
        self.propose_move = propose_move
        self.apply_move = apply_move
        self.cost_fn = cost_fn
        self.clone_fn = clone_fn
        self.config = config or SAConfig()
        self.on_new_best = on_new_best

    def run(self, initial_solution: SolutionT) -> tuple[SolutionT, float]:
        """Exécute le Recuit Simulé jusqu'à expiration de ``config.time_limit``.

        Args:
            initial_solution: Solution initiale (non modifiée sur place).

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

        base_scale = max(abs(current_cost), 1.0)
        start_temp = max(-base_scale * cfg.start_temp_ratio / math.log(0.5), 1e-6)
        end_temp = max(start_temp * cfg.end_temp_ratio, 1e-9)

        start_time = time.perf_counter()
        stagnation = 0
        reheat_floor = 0.0

        try:
            while True:
                elapsed = time.perf_counter() - start_time
                if elapsed >= cfg.time_limit:
                    break

                progress = min(elapsed / max(cfg.time_limit, 1e-9), 1.0)
                temperature = max(
                    start_temp * ((end_temp / start_temp) ** progress),
                    reheat_floor,
                )
                # Décroissance rapide du palier de réchauffage pour laisser converger.
                reheat_floor *= 0.999

                proposal = self.propose_move(current, rng)
                if proposal is None:
                    stagnation += 1
                    continue

                move, delta = proposal
                accepted = delta < -1e-9 or (
                    temperature > 1e-12
                    and delta < 50.0 * temperature
                    and rng.random() < math.exp(-delta / temperature)
                )

                if accepted:
                    self.apply_move(current, move)
                    current_cost += delta
                    if current_cost < best_cost - 1e-9:
                        # Recalcul exact au record pour éliminer toute dérive flottante cumulée.
                        exact_cost = self.cost_fn(current)
                        current_cost = exact_cost
                        if exact_cost < best_cost - 1e-9:
                            best = self.clone_fn(current)
                            best_cost = exact_cost
                            stagnation = 0
                            if self.on_new_best is not None:
                                self.on_new_best(best, best_cost)
                            continue

                stagnation += 1
                if (
                    cfg.reheat_stagnation_iters > 0
                    and stagnation >= cfg.reheat_stagnation_iters
                ):
                    reheat_floor = start_temp * cfg.reheat_factor
                    stagnation = 0
        except KeyboardInterrupt:
            pass

        return best, best_cost
