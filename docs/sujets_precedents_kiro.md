# Synthèse des éditions KIRO & archétypes Renault Group

Référence rapide des sujets précédents du KIRO (2021–2025) et des grands classiques industriels de **Renault Group** (ROADEF/EURO 2005 et 2022) : structures mathématiques, formats de fichiers, pièges récurrents et méthodes de résolution efficaces.

---

## 1. Panorama comparatif des sujets KIRO

| Édition | Partenaire | Famille OR | Format E/S | Difficultés principales | Approches les plus efficaces |
|---|---|---|---|---|---|
| **KIRO 2021** | Air Liquide | Localisation & réseau à 2 échelons | `.json` → `.json` | Choix binaire d'automatisation, pénalité de surcapacité non linéaire $[ \cdot ]^+$ | PLNE (Gurobi) + recherche locale (ouverture/fermeture/bascule d'automatisation) |
| **KIRO 2022** | Pelico | Flexible Job-Shop + opérateurs qualifiés | `.json` → `.json` | Double ressource (machine + opérateur), pénalité unitaire de retard $U_j$ discontinue | **OR-Tools CP-SAT** (`AddNoOverlap` + intervalles optionnels) + ALNS/LNS par fenêtres |
| **KIRO 2023** | RTE | Réseau électrique offshore stochastique | `.json` → `.json` | Scénarios météo $\Omega$, pannes $N-1$, coût de *curtailing* linéaire par morceaux | PLNE avec scénarios agrégés / coupes + recherche locale + Fix-and-Optimize |
| **KIRO 2025** | Califrais | VRP hétérogène dépendant du temps | `.csv` → `.csv` | Temps de trajet en série de Fourier ($\cos/\sin$), coût de rayon euclidien au carré non additif | **ALNS + VND** (évaluateur Numba) + **Set Partitioning** sur pool de tournées |

### Constantes communes à toutes les éditions
- **Classement par somme brute non normalisée** : $\text{Score} = \sum_{\text{instance}} \text{coût}$. Les instances `large` / `huge` pèsent souvent > 70–85 % du score total.
- **Format de temps** : 6 heures en équipe, solutions à exécuter en temps raisonnable sur un ordinateur standard (ordre de grandeur ≤ 10 min sur les plus grosses instances).
- **Instance d'exemple `tiny`** : toujours fournie avec 1 ou 2 solutions valides et leurs coûts numériques exacts → idéal pour un test unitaire immédiat de `adapter.py`.
- **Pénalité massive si infaisable** : une seule erreur de format ou de tolérance numérique ruine le score global → passer systématiquement par `SolutionManager.submit()`.

---

## 2. Détails utiles et pièges observés sur chaque sujet

### KIRO 2021 — Air Liquide (Conception de réseau de production/distribution)
- **Décisions** : ouvrir des usines $P \subseteq S$ (standard ou automatisées $a_s \in \{0, 1\}$), des centres de distribution $D \subseteq S$ ($P \cap D = \emptyset$), affecter chaque $s \in D$ à une usine $p_s \in P$ et chaque client $i \in I$ à un centre $s_i \in P \cup D$.
- **Objectif** : construction + production + routage primaire/secondaire + pénalité prohibitive $c^u [\sum_{i \in I(s)} d_i - (u_P + a_s u_A)]^+$.
- **Piège de format** : `"automation"` devait impérativement être l'entier `0` ou `1`, **jamais** `true`/`false` en JSON.

### KIRO 2022 — Pelico (Ordonnancement d'atelier multi-ressources)
- **Décisions** : pour chaque tâche $i$ d'un job $j$ (séquence $S_j$), choisir date de début $B_i \in \mathbb{Z}_+$, machine $m_i \in \mathcal{M}_i$ et opérateur qualifié $o_i \in \mathcal{O}_{i, m_i}$ sans chevauchement sur machine ni opérateur.
- **Objectif** : $\sum_j w_j (C_j + \alpha U_j + \beta T_j)$ avec $T_j = \max(C_j - d_j, 0)$, $U_j = \mathbb{1}_{C_j > d_j}$ et $1 < \beta < \alpha$.
- **Leçon clé** : le terme discontinu $\alpha U_j$ rend les PLNE indexés par le temps lourds sur `large`/`huge`, alors que **CP-SAT** gère nativement les variables d'intervalle optionnelles et les pénalités de retard.

### KIRO 2023 — RTE (Réseau éolien offshore fiable)
- **Décisions** : sous-stations et types $x_{vs}$, câbles terre-sous-station $y_{eq}$, affectation éoliennes $z_e$, câbles de secours inter-sous-stations (au plus 1 voisin par sous-station).
- **Objectif** : coût de construction + espérance sur scénarios $\omega \in \Omega$ du coût de *curtailing* sans panne et sous panne simple $v$ (avec surcoût $c^p [C - C^{\max}]^+$ au-delà du seuil).
- **Leçon clé** : évaluer $C^n$ et $C^f$ de manière vectorisée (NumPy/Numba) accélère d'un facteur 100 les mouvements locaux (rebrancher une éolienne, changer un calibre de câble).

### KIRO 2025 — Califrais (Tournées de livraison Rungis)
- **Décisions** : flotte hétérogène illimitée (famille $f_r$) + séquence de commandes par tournée.
- **Non-linéarités** : temps de trajet $\tau_f(i, j \mid t) = (\frac{\delta^M(i,j)}{s_f} + p_f) \gamma_f(t)$ (série de Fourier d'ordre 3, FIFO → départ au plus tôt dominant) et pénalité de rayon $\frac{1}{4} c_f^{\text{radius}} \max_{k \neq l} (\delta^E(i_r^k, i_r^l))^2$.
- **Pièges de format & tolérance** : tolérance horaire $10^{-5}$ (imposer $10^{-6}$ en interne), cas $n_r = 1$ (rayon nul), et colonnes CSV vides sans espace ni `null`.

---

## 3. Archétypes industriels Renault Group (ROADEF/EURO 2005 & 2022)

1. **Ordonnancement de chaînes d'assemblage (ROADEF 2005 — Car Sequencing)**
   - **Structure** : séquencer des véhicules avec contraintes de ratio d'options sur fenêtres glissantes ($p/q$, prioritaires ou secondaires) et minimisation des changements de teinte en atelier peinture (lots de couleur bornés).
   - **Clé algorithmique** : évaluation incrémentale en $O(1)$ des violations de fenêtres lors d'un `swap`/`relocate`/`invert` dans `src/meta/simulated_annealing.py`, combinée à du CP-SAT ou `fix_and_optimize` sur fenêtres de 40–80 véhicules.

2. **Chargement de camions et approvisionnement usines (ROADEF 2022 — Truck Loading)**
   - **Structure** : affecter des piles/colis de fournisseurs à des camions (planifiés ou supplémentaires) en respectant dimensions 1D/2D/3D, poids total et charge par essieu, dates au plus tôt / au plus tard, niveaux de stock usine et coûts de transport/inventaire.
   - **Clé algorithmique** : heuristique constructive *First-Fit / Best-Fit Decreasing* par urgence, puis **ALNS** (suppression des camions les moins remplis / réaffectation par fournisseur ou fenêtre temporelle), et **Set Partitioning** (`src/meta/set_partitioning.py`, backend Gurobi ou HiGHS) sur les meilleurs chargements de camions découverts.

3. **Flux logistiques multi-périodes / cross-docking / tournées d'approvisionnement**
   - **Structure** : équilibrer coûts fixes (camions, ouvertures de liaisons/plateformes) et coûts variables (kilomètres, stock, pénalités de retard ou d'urgence).
   - **Clé algorithmique** : PLNE Gurobi (`solve_mip_with_callback`) sur les petites/moyennes instances, **Fix-and-Optimize** par horizon glissant ou zone géographique (`src/meta/mip_utils.py`), et **ALNS + VND** sur les grosses instances.
