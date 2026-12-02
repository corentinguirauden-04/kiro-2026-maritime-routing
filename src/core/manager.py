"""Gestionnaire monotone et atomique des meilleures solutions avec relecture disque."""

import getpass
import json
import os
import time
import uuid
from pathlib import Path
from typing import Generic, TypeVar

from src.core.interface import CheckResult, ProblemAdapter

InstanceT = TypeVar("InstanceT")
SolutionT = TypeVar("SolutionT")


class SolutionManager(Generic[InstanceT, SolutionT]):
    """Sauvegarde de manière sécurisée les solutions strictement améliorantes.

    Chaque solution candidate est écrite dans un fichier temporaire, relue depuis
    le disque puis validée par le checker avant tout remplacement atomique
    (``os.replace``). Ce cycle évite qu'un bug de sérialisation ou une coupure
    en cours d'écriture n'écrase un record valide.
    """

    def __init__(
        self,
        adapter: ProblemAdapter[InstanceT, SolutionT],
        instance: InstanceT,
        instance_name: str,
        best_dir: Path,
        extension: str | None = None,
    ) -> None:
        """Initialise le gestionnaire pour une instance donnée.

        Args:
            adapter: Adaptateur métier fournissant les entrées/sorties et le checker.
            instance: Instance chargée en mémoire.
            instance_name: Nom de base (sans extension) des fichiers enregistrés.
            best_dir: Dossier contenant les meilleures solutions et leurs métadonnées.
            extension: Extension du fichier solution ; si omise, utilise
                ``adapter.solution_extension``.
        """
        self.adapter = adapter
        self.instance = instance
        self.instance_name = instance_name
        self.best_dir = Path(best_dir)
        self.best_dir.mkdir(parents=True, exist_ok=True)
        resolved_extension = (
            extension if extension is not None else adapter.solution_extension
        )
        self.best_path = self.best_dir / f"{instance_name}{resolved_extension}"
        self.meta_path = self.best_dir / f"{instance_name}.meta.json"

    def load_best_with_cost(self) -> tuple[SolutionT | None, float]:
        """Charge la meilleure solution valide et son coût exact en une seule lecture.

        Returns:
            Un couple ``(solution, cout)``, ou ``(None, inf)`` si aucune solution
            valide n'est enregistrée.
        """
        if not self.best_path.exists():
            return None, float("inf")
        try:
            solution = self.adapter.read_solution(self.instance, self.best_path)
            result = self.adapter.check_solution(self.instance, solution)
            if result.feasible:
                return solution, result.cost
            return None, float("inf")
        except Exception:
            return None, float("inf")

    def load_best(self) -> SolutionT | None:
        """Charge la meilleure solution valide actuelle pour amorcer (warm-start) un solveur.

        Returns:
            La solution sauvegardée si elle existe et passe le checker, sinon ``None``.
        """
        solution, _ = self.load_best_with_cost()
        return solution

    def current_best_cost(self) -> float:
        """Renvoie le coût vérifié de la meilleure solution sauvegardée, ou ``inf``."""
        _, cost = self.load_best_with_cost()
        return cost

    @staticmethod
    def _atomic_replace(src: Path, dst: Path, retries: int = 3) -> None:
        """Remplace ``dst`` par ``src`` avec courte reprise en cas de verrou transitoire Windows."""
        for attempt in range(retries):
            try:
                os.replace(src, dst)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(0.05)

    def submit(
        self, solution: SolutionT, solver_name: str
    ) -> tuple[bool, CheckResult]:
        """Valide une solution via aller-retour disque et l'enregistre si elle améliore le record.

        Args:
            solution: Solution candidate produite par un solveur.
            solver_name: Nom du solveur consigné dans ``.meta.json`` en cas d'acceptation.

        Returns:
            Un couple ``(accepted, check_result)`` où ``accepted`` vaut True
            uniquement si la solution est faisable et strictement meilleure.
        """
        unique_suffix = f"{self.instance_name}_{os.getpid()}_{uuid.uuid4().hex}"
        tmp_solution_path = self.best_dir / f".tmp_{unique_suffix}"
        tmp_meta_path = self.best_dir / f".tmp_meta_{unique_suffix}"

        try:
            # Aller-retour complet sur disque pour détecter tout bug de format avant promotion.
            self.adapter.write_solution(self.instance, solution, tmp_solution_path)
            reloaded_solution = self.adapter.read_solution(
                self.instance, tmp_solution_path
            )
            result = self.adapter.check_solution(self.instance, reloaded_solution)
            if not result.feasible:
                tmp_solution_path.unlink(missing_ok=True)
                return False, result

            best_cost = self.current_best_cost()
            # Tolérance stricte pour éviter de réécrire sur du bruit numérique flottant.
            if result.cost < best_cost - 1e-9:
                self._atomic_replace(tmp_solution_path, self.best_path)
                metadata = {
                    "instance": self.instance_name,
                    "cost": result.cost,
                    "solver": solver_name,
                    "author": getpass.getuser(),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                tmp_meta_path.write_text(
                    json.dumps(metadata, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                self._atomic_replace(tmp_meta_path, self.meta_path)
                return True, result

            tmp_solution_path.unlink(missing_ok=True)
            return False, result
        except Exception as exc:
            tmp_solution_path.unlink(missing_ok=True)
            tmp_meta_path.unlink(missing_ok=True)
            return False, CheckResult(
                feasible=False, cost=float("inf"), message=str(exc)
            )
