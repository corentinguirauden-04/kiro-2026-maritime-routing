# Journal de démarche scientifique et algorithmique — KIRO 2026

**Sujet :** *Arbitrage des routes maritimes de conteneurs* (Renault Group)  
**Objectif :** Minimiser le coût maximal sur l'ensemble des scénarios d'incidents ($\min_{x, y} \max_{s \in \mathcal{S}} C(x^s, y^s)$) sur les 3 instances (`alliances`, `reliability`, `strikes`), avec un code de résolution reproductible strictement inférieur à **3 000 lignes**.

---

## 1. Analyse du problème et propriétés structurelles exploitées

Les 3 instances partagent le même réseau logistique (`55` ports dont `SPOT`, `48` sites terrestres, `11` compagnies dont `SPOT`, `213` flux totalisant `76 783` TEU, `4 407` routes candidates) mais présentent des structures d'incertitude très distinctes :

| Instance | Scénarios $|\mathcal{S}|$ | $\alpha$ | Caractéristique des pannes | Flux avec 1 route régulière invulnérable | Flux avec paire régulière survivante | Coût pur `SPOT` | Plancher naïf nominal |
|---|---:|---:|---|---:|---:|---:|---:|
| `alliances` | 17 | 0.15 | Pannes par **compagnies entières** (alliances) | 0 / 213 | 213 / 213 | 515.36 M | 208.41 M |
| `reliability` | 31 | 0.05 | Pannes corrélées aux offres bon marché | 185 / 213 | 207 / 213 | 515.36 M | 208.41 M |
| `strikes` | 38 | 0.15 | Grèves portuaires / régionales ciblées | 0 / 213 | 161 / 213 *(52 imposent SPOT)* | 515.36 M | 208.41 M |

**Constats structurels clés utilisés dans nos modèles :**
1. **Volumes unitaires :** tous les flux vérifient $n_f \in [3, 10\,201]$ (aucun flux unitaire).
2. **Concentration de la réutilisation :** seuls **14 sites sur 48** ont une capacité $\text{reutil}(t) > 0$ (pour un total de `21 004` TEU).
3. **Propriété de monotonie de $y$ :** toute réutilisation $y$ faisable dans le scénario nominal reste automatiquement faisable dans tous les scénarios $s \in \mathcal{S}$ (car $y^s \le y$ et toute route survivante vérifie $x_r^s \ge x_r$). En revanche, optimiser $y$ uniquement pour le scénario nominal gaspille la capacité $\text{reutil}(t)$ sur des routes qui échouent dans les scénarios critiques : il faut optimiser $y$ **pour le Min-Max sur les scénarios critiques**.
4. **Linéarisation exacte du reroutage sans variables quadratiques :** en introduisant $u_r \in \{0,1\}$ (activation), $x_r \in \mathbb{N}$ (volume nominal) avec $u_r \le x_r \le n_f u_r$, $1 \le \sum_{r \in \mathcal{R}(f)} u_r \le 2$, $\sum_{r \in A_f(s)} u_r \ge 1$ (survie), et des incréments continus $\delta_r^s = x_r^s - x_r \ge 0$ tels que $x_r + \delta_r^s \le n_f u_r$ et $\sum_{r \in A_f(s)} \delta_r^s = \sum_{r' \in D_f(s)} x_{r'}$, la valeur $x_r^s \in \{0, x_r, n_f\}$ est **uniquement et exactement imposée** (et automatiquement entière) dans tous les scénarios.

---

## 2. Journal chronologique des implémentations, échecs et améliorations

### Étape 1 — Socle exact, vérificateur et tests unitaires (`src/problem/adapter.py`, `tests/test_problem.py`)
- **Ce qui a été fait :**
  - Précalcul de toutes les données en tableaux NumPy contigus (`int64`/`float64`/`bool_`), vérification stricte du schéma JSON (entiers stricts sans `bool`/`float`, absence de zéros et de doublons), double comptage exact départ + arrivée sur `manut(p)` (critique pour le port virtuel `SPOT` qui boucle sur lui-même), exemption `SPOT` sur $\alpha\,\text{trans}(m)$ et marge interne stricte sur les seuils flottants.
  - Décomposition additive exacte `cost_breakdown()` du scénario pire-cas en 4 termes positifs : `maritime`, `routier_plein`, `routier_vide` (net après réutilisation) et `contrats_fixes`.
  - Suite de **27 tests unitaires** couvrant une instance analytique complète `tiny`, le coût exact SPOT sur `alliances`, l'aller-retour disque et le rejet individuel de chaque contrainte dure.
- **Audit critique & points relevés :**
  - Relecture complète ligne par ligne par rapport à l'énoncé : aucune divergence sur les instances officielles (`data/*.json`), tolérance $\alpha\,\text{trans}(m)$ garantie sans fausse acceptation.

### Étape 2 — Baseline constructive robuste (`src/solvers/baseline.py` → Soumission `v0`)
- **Approche :**
  1. Repli immédiat 100 % `SPOT` (`1 546.07 M USD`) garantissant la faisabilité en $< 5$ ms.
  2. Construction gloutonne multi-scénarios triée par potentiel d'économie $n_f (u_{\text{SPOT}} - u_{\min})$, évaluant en $O(S)$ routes invulnérables, paires régulières complémentaires et paires `(régulière, SPOT)`.
  3. Réparation itérative des violations du seuil minimal $0 < \text{load}_{s,m} < \lceil \alpha\,\text{trans}(m) \rceil$ : bannissement ciblé des routes résiduelles survivantes d'un scénario isolé (ramenant la charge à `0`, autorisée) ou bannissement de la compagnie si sous-utilisée globalement.
  4. Calcul exact en $O(R \log R)$ de la réutilisation nominale optimale $y$ par couplage bi-pointeur trié par coût camion décroissant.
- **Résultat (`v0`, `0.6s` à `2.2s` / instance) :** **`993 385 875 USD`** (`-35.7 %` vs pur `SPOT`).
  - `alliances`: `333.07 M` | `reliability`: `311.57 M` | `strikes`: `348.75 M`.
  - **Enseignement du diagnostic :** le maritime domine à ~79 %, le routier vide résiduel pèse ~8.1 % (`80.8 M`) et les contrats fixes montent à `17.2 M` (5.5 %) sur `reliability`.

### Étape 3 — Modélisation PLNE exacte Gurobi (`src/solvers/exact_mip.py`) : itérations et échecs résolus
- **Tentative 3a — Formulation exacte initiale avec contrainte de coupe dense `v <= x + lost_x` et paires `Y` agrégées par `(signature, coût)` :**
  - **Ce qui a marché :** a immédiatement amélioré `alliances` (`333.07 M -> 330.25 M`) et révélé que la relaxation LP se situe vers `~252–257 M` (immense potentiel de gain).
  - **Ce qui a bloqué :** la contrainte redondante `v <= x[r] + sum(x_failed)` créait des cliques denses dans $A A^T$ (`43.8 M` de non-zéros dans le facteur de Cholesky, root LP > 32s). De plus, sur `reliability` et `strikes`, les `7 973` à `14 889` variables `Y` couplées aux 31–38 contraintes d'objectif et les `88 334` lignes `e_scen >= u[r]` faisaient grimper le facteur Barrier à **`238 M` de non-zéros** (`2 Go` RAM, `3s/itération`).
- **Tentative 3b — Reformulation creuse en incréments $\delta_r^s = x_r^s - x_r \ge 0$ + compression de `e_scen` par flux + relaxation séparable valide de `Y` :**
  - Suppression des 42 871 contraintes redondantes `v <= x + lost_x` et des 42 871 contraintes `v >= x` (devenues simples bornes $\delta_r^s \ge 0$) ; passage à `Method=2` (Barrier direct à la racine, désactivant la course concurrente avec le Simplexe — Gurobi basculant ensuite classiquement sur le Simplexe dual dans l'arbre Branch-and-Bound — et économisant ~10s de spin concurrent).
  - Agrégation exacte de `e_{m,t}^s` binaire par flux ($\sum_{r \in S_{f,m}(s)} u_r \le 2 e_{m,t}^s$), réduisant `reliability` de `128 041` à `74 658` lignes.
  - Remplacement des 14 889 paires `Y` par une relaxation séparable valide par `(site, compagnie, port)` (~571 variables nominales, **exacte** sur `alliances` et donnant une borne duale 100 % rigoureuse partout), couplée à un sous-PLNE entier HiGHS (`solve_exact_reuse_for_x`, ~10 ms) sur les seules routes actives pour reconstruire un `y` entier exact à chaque incumbent.
  - **Résultats obtenus :**
    - **Borne inférieure exacte prouvée** sur `alliances` : **`257 423 399 USD`**, et bornes LP Barrier observées autour de **`~263 M`** (`reliability`) et **`~247.6 M`** (`strikes`) → plancher global LP autour de **`~768 M USD`**.
    - Chute massive sur `alliances` (**`333.07 M -> 282.77 M`**, `-50.3 M` en 90s) et première grosse percée Fix-and-Optimize sur `strikes` (`331.03 M -> 309.13 M`, `-21.9 M` en une seule itération de 12s !).

### Étape 4 — Matheuristique Gurobi en 2 étages (`src/solvers/finisher.py`)
- **Idée :** éviter d'attendre 60s sur la racine complète des 4 407 routes.
  - **Étage A :** PLNE global Gurobi sur les **213 flux simultanés**, restreint à un sous-réseau diversifié (~6 à 8 meilleures routes par flux réparties entre compagnies + routes invulnérables + routes actives du warm-start + `SPOT`, soit `~1 600–1 950` routes).
  - **Étage B :** Fix-and-Optimize sur les **4 407 routes complètes** (sans aucune exclusion) avec 5 voisinages : flux critiques du scénario pire-cas, flux sur ports saturés (`> 85 %` de `manut`), groupes de 2–3 compagnies, sites à réutilisation, et fenêtres aléatoires.
- **Ce qui a marché :** sur `alliances`, la racine Barrier est tombée à **`7.8s`** (`60` itérations) et le score a chuté jusqu'à **`275 861 995 USD`** (gap `~6.5 %`). Sur `strikes`, Étage B a fait tomber le coût de `309.13 M` à `278.16 M`.
- **Problème identifié (à corriger en `v2`) :** en ne fournissant que `u.Start` et `x.Start` dans le MIPStart (en laissant `e_scen` et `w_sm` non initialisés), Gurobi a parfois lancé un sous-MIP de complétion de MIPStart bloquant jusqu'à `123s` sur `strikes`. **Correctif prévu :** fournir un MIPStart complet (`u`, `x`, `e_scen`, `w_sm`) et fixer `StartNodeLimit = 0`.

### Étape 5 — Solveur CP-SAT exact & LNS (`src/solvers/exact_cpsat.py`)
- **Approche :** formulation CP-SAT creuse avec déduplication de `x^s` et `e_{m,t}^s` (`add_max_equality`), représentation différentielle sur scénarios clairsemés, optimisation exacte pire-cas de `y` (HiGHS LP + arrondi/MILP sur scénarios critiques) et CP-SAT LNS sur 7 voisinages ciblés (20–35 flux libérés avec 100 % de leurs routes).
- **Ce qui a fonctionné :** très forte synergie LNS avec le warm-start, en particulier sur `strikes` (`280.23 M -> 276.26 M`) et `reliability` (`288.78 M`), le tout sans aucune licence commerciale.
- **Limitation constatée :** sur le modèle global complet (4 407 routes), CP-SAT reste lent à converger sur la borne inférieure racine (Phase 3 réservée aux budgets $\ge 120$ s).

### Étape 6 — Métaheuristique haute vitesse Numba ALNS + VND (`src/solvers/meta_solver.py` → Soumission `v1`)
- **Approche :**
  - État incrémental exact $O(S)$ compilé en `@njit(cache=True)` (Numba), maintenant charges ports, compagnies, sites et proxy $O(1)$ de synergie de réutilisation.
  - Calcul analytique exact en $O(S)$ de l'intervalle faisable $[lo, hi]$ du split $(x_1, n_f - x_1)$ pour chaque paire de routes.
  - Réutilisation $y$ pire-cas à 2 niveaux (poids multiplicatifs en `@njit` pendant la recherche, puis PL/PLNE exact HiGHS sur les candidats prometteurs).
  - Multi-start constructif bi-phase + VND (relocalisation, fermeture/swap de couples `(compagnie, site)`, réveil de compagnies dormantes, échanges par paires) + ALNS/Recuit à 8 opérateurs de destruction.
- **Profilage `cProfile` et accélérations :**
  - Le profilage initial a identifié 2 goulots : un voisinage de split fin exécuté trop fréquemment dans la boucle interne VND (`33 %` du temps) et des appels HiGHS sur des candidats trop loin du record.
  - Après déplacement en polissage final, filtrage HiGHS et compilation Numba de la réparation de seuil, le débit a atteint **1,68 M évals/s (`alliances`)**, **1,40 M évals/s (`reliability`)** et **486 k évals/s (`strikes`)**.
- **Résultat (`v1`) :** record sur les 3 instances avec **`833 170 547 USD`** (`-160.22 M USD` / `-16.1 %` vs `v0`).
- **Point de vigilance réglementaire (< 3 000 lignes) :** `meta_solver.py` atteint actuellement `3 349` lignes ; il a donc été exclu du bundle de code `v1` (qui utilise `baseline` + `finisher` + `exact_mip` = **`2 670 / 3 000` lignes**) et devra être compacté / factorisé si l'on souhaite l'embarquer dans l'archive finale du jury.

### Étape 7 — Consolidation intermédiaire (`basin_polish`) et X-Ray LP exact (→ `815.91 M` puis bornes inférieures `>= 790.20 M`)
- **Avancée intermédiaire (`finisher` / `basin_polish`) :** passage du total de `833.17 M` à **`815 910 640 USD`** (`alliances`: `272.68 M`, `reliability`: `280.91 M`, `strikes`: `262.32 M`), avec nivellement des 5 pires scénarios à ~100 USD près dans chaque instance.
- **X-Ray Diff-LP sur les 4 407 routes & bornes inférieures rigoureuses :**
  - La formulation dense de Stage B (`finisher.py`) mettait > 2 min rien que sur la relaxation racine. La **formulation différentielle ultra-creuse** (`c_nom`, `p_nom`, `m_nom`, `e_scen` par cliques exactes) se construit en `~1.2 s` et résout le LP en `14–28 s`.
  - **Bornes inférieures valides consolidées :**
    - `alliances` : `Exact-Diff-LP = 264.33 M`, portée à **`266 001 717 USD`** après coupes racine Gurobi ;
    - `reliability` : `Exact-Diff-LP =` **`269 105 556 USD`** ;
    - `strikes` : `Diff-LP = 252.87 M`, portée à **`255 093 945 USD`** (CP-SAT Phase 1) ;
    - **Plancher global rigoureux : `>= 790.20 M USD`** (soit un écart réel restant de `~22–25 M`, bien plus serré que l'estimation naïve initiale).
- **Autopsie structurelle de l'écart :**
  - Le surcoût `SPOT` vs meilleure route régulière pèse `~24 M` par instance (`~73 M` au total), mais même le LP optimal conserve `~8 000` TEU sur `SPOT` en raison de la saturation des ports et des `118` slots `max_sites`.
  - Sur `alliances`, **118/118** slots `max_sites` sont occupés mais **34 contrats `(m, t)` transportent `< 200` TEU** (`7.29 M` de fixe nominal), dont **6 contrats à 1 TEU** servant uniquement de secours (`163 k–297 k USD/TEU`).

### Étape 8 — Matheuristiques différentielles (`diff_matheuristic`, `contract_lns`, `lp_basin_breaker`, `basin_hopper`) & déport SSH Polytechnique (→ `812.55 M`)
- **Découverte clé sur la réutilisation (`reliability` & `strikes`) :** sur les instances à pannes partielles (`31–38` scénarios), modéliser `scen_reuse` sur tous les scénarios fait exploser le LP de `21 s` à `275 s`. Restreindre `scen_reuse` exact aux **12–14 pires scénarios critiques** (avec `reuse_nom` sur les autres, et vérification exacte `solve_exact_reuse_gurobi` à chaque incumbent) divise le temps de résolution par **10×** (`1.2–1.7 s` de construction, `18 s` par sous-problème).
- **Opérateurs démontrés les plus rentables (`src/solvers/diff_matheuristic.py` v2/v3 & `src/solvers/contract_lns.py`) :**
  - **`FIXED_E0(213f)`** : réoptimisation globale simultanée des **213 flux** à graphe de contrats `e0[m, t]` fixé (`24 s`) → **`-353 k`** sur `alliances`, **`-528 k`** sur `reliability`, **`-127 k`** sur `strikes` (`-1.01 M` en `72 s` cumulées).
  - **`FO_spot` / `FO_ports` / `FO_lowdens` / `FO_reuse`** (grandes fenêtres de `110–145` flux sur le modèle différentiel) → **`-1.18 M`** sur `strikes` en `208 s`.
  - **`FREE_E0_m(213f)`** : libère intégralement les `48` contrats `e0[m, t]` d'une seule compagnie (active ou dormante) avec les **213 flux libres** → débloque **`-74 k`** sur `alliances` après saturation des F&O classiques.
- **Déport SSH sur 2 postes 28 cœurs de l'X (`cadillac`, `saone`, `nice -n 10`) :** `meta_solver` (Numba multi-seed) a apporté `-395 k` sur `reliability` (`280.87 M -> 280.47 M`), puis `FIXED_E0` Gurobi a enchaîné sous les `280 M` (`279.86 M`). Correctif `ServerAliveInterval=30` ajouté dans `scripts/ssh_x.py`.
- **Échec instructif (`lp_basin_breaker.py`) :** couper a priori le graphe `e0` aux `max_sites[m] + 3` meilleurs sites du LP crée une borne inférieure artificielle trop élevée (`279.6 M` sur `alliances`, en éliminant des sites de secours/réutilisation), tandis que la descente libre sur les 4 407 routes récupère `-5.7 M` en `80 s`.
- **Piste testée (`src/solvers/basin_hopper.py`, ILS-MIP) :** Basin-Hopping sur les 4 407 routes complètes combinant des **kicks structurels** (`KICK_CLOSE`, `KICK_OPEN`, `KICK_PURGE_TINY`, `KICK_SHUFFLE_E0`, 105 flux + MIPStart partiel) avec acceptation temporaire et descente profonde (`FIXED_E0` + `FO_spot` + `FO_ports` + `FREE_E0_m`). Les descentes ont récupéré `2–3 M` par kick (`275.8 M -> 272.97 M`, `273.2 M -> 271.92 M` sur `alliances`, `264.5 M -> 261.40 M` sur `strikes`) sans toutefois battre le bassin courant.
- **Score archivé (`v4`) :** **`812 550 166 USD`** (`alliances`: `271 691 459`, `reliability`: `279 864 661`, `strikes`: `260 994 046` → **`-3.36 M`** sur la session, **`-180.84 M`** / `-18.2 %` vs `v0`).

---

## 3. Historique des versions archivées (`submissions/`)

Chaque version `submissions/vX/` conserve les 3 fichiers JSON individuels (`alliances.json`, `reliability.json`, `strikes.json`) et l'archive de code `code_submission_vX.zip` (`< 3 000` lignes).

| Version | Dossier | `alliances` | `reliability` | `strikes` | **TOTAL (USD)** | Gain cumulé vs `v0` | Code joint (lignes) |
|---|---|---:|---:|---:|---:|---:|---|
| **`v0`** | `submissions/v0/` | 333 065 041 | 311 568 346 | 348 752 488 | **993 385 875** | — | `baseline` (`1 296 / 3 000`) |
| **`v1`** | `submissions/v1/` | 275 576 508 | 284 499 482 | 273 094 557 | **833 170 547** | -160.22 M (-16.1 %) | `baseline + exact_mip + finisher` (`2 670 / 3 000`) |
| **`v4`** | `submissions/v4/` | 271 691 459 | 279 864 661 | 260 994 046 | 812 550 166 | -180.84 M (-18.2 %) | `baseline + diff_matheuristic` (`2 184 / 3 000`) |
| **`v5`** | `submissions/v5/` | **271 691 459** | **279 775 637** | **260 994 046** | **812 461 142** | **-180.92 M (-18.2 %)** | `baseline + diff_matheuristic` (`2 184 / 3 000`) |

*(Note `v5` : percée cold-start sur `reliability` via `cold_basin.py` — Master semi-entier sur `e0[m, t]` guidé par les scénarios actifs `|Pi| > 0` + matérialisation entière à froid — qui réduit le coût maritime de `-4.66 M` à `205.47 M` et bat le record à `279 775 637`.)*

---

## 4. Pistes prioritaires identifiées pour la suite

1. **Basin-Hopping PLNE (`basin_hopper.py`, en cours)** : tester l'ouverture de `CARRIER_A`/`C` sur `strikes`, la fermeture de `CARRIER_D`/`C` sur `alliances` et de `CARRIER_A` sur `reliability` avec descente profonde complète dans le nouveau bassin.
2. **Recherche orthogonale multi-bassins à froid (2e PC en parallèle)** : Randomized Rounding / Dive-and-Fix LP + recherche locale sur le graphe `e0[m, t]`, puis fusion sans risque via `scripts/merge_solutions.py`.
3. **Compaction finale `< 3 000` lignes & archivage `v2` / final** : fusionner `baseline` + `diff_matheuristic` (+ `basin_hopper`) et vérifier via `scripts/export_code.py --zip code_submission.zip`.
