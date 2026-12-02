"""Interface générique d'adaptateur métier."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

InstanceT = TypeVar("InstanceT")
SolutionT = TypeVar("SolutionT")


@dataclass(frozen=True)
class CheckResult:
    """Résultat renvoyé par le vérificateur exact de faisabilité et de coût.

    Attributes:
        feasible: True si toutes les contraintes du sujet sont satisfaites (avec marge).
        cost: Coût exact de l'objectif (à minimiser) ; ``inf`` en cas d'infaisabilité.
        message: Diagnostic optionnel expliquant la contrainte violée.
    """

    feasible: bool
    cost: float
    message: str = ""


class ProblemAdapter(ABC, Generic[InstanceT, SolutionT]):
    """Contrat abstrait découplant l'infrastructure générale du problème métier.

    Implémenté dans ``src/problem/adapter.py`` afin de brancher le problème sur
    ``SolutionManager``, ``scripts/dashboard.py``, ``scripts/run_batch.py`` et
    ``scripts/export_submission.py``.

    Attributes:
        solution_extension: Extension des fichiers solutions attendus par la
            plateforme (par exemple ``".json"`` ou ``".csv"``). Définie ici en
            un seul endroit pour éviter toute divergence entre les scripts.
    """

    solution_extension: str = ".json"

    @abstractmethod
    def load_instance(self, instance_path: Path) -> InstanceT:
        """Charge une instance depuis le disque et précalcule ses structures utiles."""

    @abstractmethod
    def write_solution(
        self, instance: InstanceT, solution: SolutionT, output_path: Path
    ) -> None:
        """Sérialise une solution sur disque au format exact attendu par la plateforme."""

    @abstractmethod
    def read_solution(self, instance: InstanceT, solution_path: Path) -> SolutionT:
        """Relit une solution depuis le disque pour vérification ou warm-start."""

    @abstractmethod
    def check_solution(self, instance: InstanceT, solution: SolutionT) -> CheckResult:
        """Vérifie toutes les contraintes et calcule la valeur exacte de l'objectif."""

    def cost_breakdown(
        self, instance: InstanceT, solution: SolutionT
    ) -> dict[str, float]:
        """Décompose optionnellement le coût total par composante métier (ex. fixe, transport, retard).

        Par défaut, renvoie simplement ``{"total": cost}``. Surcharger cette méthode
        dans ``src/problem/adapter.py`` permet d'utiliser ``python scripts/dashboard.py --breakdown``
        pour identifier immédiatement quel terme de l'objectif domine le score.
        """
        result = self.check_solution(instance, solution)
        return {"total": result.cost if result.feasible else float("inf")}
