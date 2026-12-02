# Guide méthodologique et organisation — KIRO 2026

Notes d'organisation et de stratégie algorithmique pour le hackathon **KIRO 2026** (format 6 heures, contexte logistique **Renault Group**).

---

## 1. Feuille de route sur 6 heures (Équipe de 3)

| Créneau | Priorité | Répartition |
|---|---|---|
| **0h00 – 0h20** | Lire l'énoncé en détail, lancer `python scripts/inspect_data.py`, vérifier le format exact des entrées/sorties (`.json` vs `.csv`), figer `Instance`, `Solution` et `solution_extension` dans `src/problem/adapter.py`. | **Toute l'équipe** |
| **0h20 – 1h00** | Implémenter `load_instance`, `write_solution`, `read_solution`, `check_solution` et vérifier le coût exact sur l'exemple de référence (`tiny`). Effectuer une **première soumission test** sur la plateforme KIRO pour confirmer un écart nul. | **M1** : `adapter.py` <br> **M2** : `baseline.py` (glouton simple) <br> **M3** : Analyse des goulots + premier modèle exact (PLNE/CP-SAT) sur `small` |
| **1h00 – 2h00** | Obtenir **100 % d'instances faisables** dans `best_solutions/` via `run_batch.py --solver baseline` et lancer `dashboard.py` pour identifier les instances qui pèsent le plus dans le score total. | **M1** : Accélération / évaluation incrémentale <br> **M2** : Amélioration constructive (Regret / tri) <br> **M3** : Solveur exact (Gurobi / CP-SAT) sur `small` et `medium` |
| **2h00 – 4h30** | Monter en puissance sur les grosses instances (`large`, `huge`) : **Recuit Simulé incrémental** ou **ALNS** warm-starté par `manager.load_best()`. Commiter régulièrement `best_solutions/`. | **M1** : Opérateurs rapides + recherche locale <br> **M2** : ALNS / Recuit Simulé multi-start <br> **M3** : Matheuristique (**Fix-and-Optimize** ou **Set Partitioning**) |
| **4h30 – 5h40** | Geler les développements risqués. Lancer des runs longs (5–10 min par grosse instance) avec différents seeds/paramètres, combiner via Set Partitioning ou Fix-and-Optimize sur les records courants. | **Toute l'équipe** (runs parallèles + `git pull` / `dashboard.py`) |
| **5h40 – 6h00** | Lancer `python scripts/export_submission.py --zip submission.zip`, vérifier que **100 % des instances sont `OK`**, et déposer la soumission finale avant la clôture. | **Toute l'équipe** |

---

## 2. Choix d'approche selon la structure du problème

Selon la modélisation dominante du sujet, activer en priorité les briques correspondantes du dépôt :

### Cas A — Ordonnancement / Séquencement de chaîne (Car Sequencing / Job-Shop)
- **Signaux** : séquence de véhicules ou tâches, contraintes de ratio sur fenêtres glissantes ($p/q$), changements de couleur peinture, fenêtres de temps, ressources/opérateurs.
- **Approches prioritaires** :
  1. `src/meta/simulated_annealing.py` : évaluateur **incrémental en $O(1)$** sur mouvements `swap`, `relocate`, `invert` (2-opt) et `block_shift` (sans cloner toute la séquence à chaque pas).
  2. `src/meta/cpsat_utils.py` : **OR-Tools CP-SAT** (`AddNoOverlap`, `AddCumulative`, `AddAutomaton` ou variables d'intervalle) pour résoudre à l'optimalité `small`/`medium` et faire du LNS sur fenêtres temporelles.
  3. `src/meta/mip_utils.py` (`fix_and_optimize`) : libérer une fenêtre de 30–80 positions consécutives sur la chaîne et optimiser localement au PLNE.

### Cas B — Chargement de camions / Bin Packing / Approvisionnement usine
- **Signaux** : colis/piles/palettes à affecter à des camions (poids, volume, géométrie 1D/2D/3D, essieux, dates d'expédition/livraison, stocks, pénalités de retard ou camions supplémentaires).
- **Approches prioritaires** :
  1. **Baseline constructive** : First-Fit Decreasing / Best-Fit Decreasing trié par date limite puis volume/poids décroissant.
  2. `src/meta/alns.py` : destructions *Worst-Fill Truck Removal* (vider les camions peu remplis pour économiser un coût fixe), *Supplier/Time-Window Removal*, *Random Removal* ; réparations *Best-Fit* bruité et *Regret-2*.
  3. `src/meta/set_partitioning.py` : collecter tous les chargements de camions valides rencontrés dans un pool `{frozenset(items): (cout_camion, chargement)}` et recombiner au PLNE.
  4. `src/meta/mip_utils.py` (`fix_and_optimize`) : fixer tous les camions sauf 3 à 6 camions d'un même fournisseur/jour et ré-optimiser exactement leur chargement.

### Cas C — Flux logistiques / Conception de réseau / VRP
- **Signaux** : usines, plateformes de cross-docking, fournisseurs, tournées de collecte (milk-runs), flottes hétérogènes, coûts fixes d'ouverture + coûts variables de transport/stock/pénalité.
- **Approches prioritaires** :
  1. `src/meta/mip_utils.py` (`solve_mip_with_callback`) : formulation PLNE avec `MIPFocus=1` et warm-start heuristique.
  2. `src/meta/alns.py` + `src/meta/set_partitioning.py` : combinaison efficace dès qu'il y a des tournées ou des coûts non linéaires par route/groupe.
  3. `src/meta/mip_utils.py` (`fix_and_optimize`) : libérer une zone géographique ou une tranche temporelle à la fois.

---

## 3. Points de vigilance techniques

1. **Score = somme brute non normalisée** : le classement additionne directement les coûts de toutes les instances. Une amélioration de **2 % sur `large`/`huge`** rapporte souvent bien plus que l'optimalité absolue sur `small`. Suivre la colonne `PART` dans `scripts/dashboard.py`.
2. **Indices 1-based vs 0-based** : vérifier systématiquement la correspondance ID ↔ indice tableau dans `adapter.py` (les identifiants dans les fichiers d'entrée commencent souvent à `1`).
3. **Format strict des fichiers de sortie** : contrôler les types attendus (ex. entiers `0`/`1` vs booléens `true`/`false` en JSON, colonnes vides sans espace ni `null` en CSV).
4. **Tolérances numériques et arrondis** : appliquer une marge de sécurité interne (ex. $10^{-6}$ pour une tolérance plateforme de $10^{-5}$) dans `check_solution` afin d'éviter tout rejet pour erreur d'arrondi.
5. **Sauvegarde continue des incumbents** : brancher **toujours** les callbacks (`on_new_best`, `on_incumbent`) directement sur `manager.submit(...)` pour ne jamais perdre une amélioration.
6. **Validation sur l'instance de référence (`tiny`)** : écrire un test unitaire reproduisant exactement le coût de la solution d'exemple dès que `adapter.py` est codé.
