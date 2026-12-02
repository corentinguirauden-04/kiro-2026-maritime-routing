"""Pool dédupliqué et persistant de colonnes/groupes pour le Set Partitioning / Covering."""

import pickle
from pathlib import Path
from typing import Any, Hashable, Iterable, Sequence


class ColumnPool:
    """Stocke la meilleure colonne (coût minimal) pour chaque sous-ensemble d'éléments.

    Conçu pour accumuler des tournées, chargements de camions ou groupes valides
    au fil des itérations d'ALNS / VND / Recuit Simulé (voire entre plusieurs runs
    ou graines via ``save()`` / ``load()`` / ``merge()``), puis alimenter directement
    ``solve_set_partitioning(..., pool=column_pool.to_dict())``.
    """

    def __init__(self) -> None:
        self._entries: dict[frozenset[Hashable], tuple[float, Any]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, items: Iterable[Hashable], cost: float, payload: Any) -> bool:
        """Enregistre une colonne si le sous-ensemble est inédit ou strictement moins cher.

        Args:
            items: Éléments couverts par la colonne (convertis en ``frozenset``).
            cost: Coût exact précalculé de cette colonne.
            payload: Représentation sérialisable permettant de reconstruire la colonne.

        Returns:
            True si le pool a été enrichi ou amélioré, False sinon.
        """
        key = items if isinstance(items, frozenset) else frozenset(items)
        if not key:
            return False
        existing = self._entries.get(key)
        if existing is None or cost < existing[0] - 1e-9:
            self._entries[key] = (float(cost), payload)
            return True
        return False

    def merge(self, other: "ColumnPool") -> int:
        """Fusionne un autre ``ColumnPool`` en conservant le coût minimal par sous-ensemble."""
        updates = 0
        for key, (cost, payload) in other._entries.items():
            if self.add(key, cost, payload):
                updates += 1
        return updates

    def prune(
        self,
        max_size: int,
        keep_subsets: Sequence[frozenset[Hashable]] | None = None,
    ) -> int:
        """Limite la taille du pool en conservant les colonnes les moins chères par élément.

        Les sous-ensembles listés dans ``keep_subsets`` (typiquement la solution
        incumbent utilisée comme ``MIPStart``) sont toujours protégés afin de
        garantir que le problème de Set Partitioning reste réalisable.

        Args:
            max_size: Nombre maximal de colonnes à conserver.
            keep_subsets: Sous-ensembles protégés contre l'éviction.

        Returns:
            Nombre de colonnes supprimées.
        """
        if len(self._entries) <= max_size:
            return 0

        protected = set(keep_subsets or ())
        kept: dict[frozenset[Hashable], tuple[float, Any]] = {
            k: self._entries[k] for k in protected if k in self._entries
        }
        remaining_slots = max(0, max_size - len(kept))

        # Trie les colonnes non protégées par coût unitaire (coût / taille) croissant.
        candidates = [
            (cost / max(len(key), 1), cost, key, payload)
            for key, (cost, payload) in self._entries.items()
            if key not in kept
        ]
        candidates.sort(key=lambda item: (item[0], item[1]))
        for _, cost, key, payload in candidates[:remaining_slots]:
            kept[key] = (cost, payload)

        removed = len(self._entries) - len(kept)
        self._entries = kept
        return removed

    def to_dict(self) -> dict[frozenset[Hashable], tuple[float, Any]]:
        """Renvoie le dictionnaire directement compatible avec ``solve_set_partitioning``."""
        return dict(self._entries)

    def save(self, path: Path) -> None:
        """Sauvegarde le pool sur disque (ex. dans ``runs/pools/<instance>.pkl``)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self._entries, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "ColumnPool":
        """Recharge un pool sauvegardé (renvoie un pool vide si le fichier n'existe pas)."""
        pool = cls()
        source = Path(path)
        if not source.exists():
            return pool
        with source.open("rb") as handle:
            pool._entries = pickle.load(handle)
        return pool
