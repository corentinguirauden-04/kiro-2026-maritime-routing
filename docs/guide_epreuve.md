# Guide pas-à-pas de l'épreuve — KIRO 2026

Ce document est votre **fil conducteur pendant les 6 heures d'épreuve**. Il ne remplace pas votre réflexion : il sert à garder le cap, éviter les pièges classiques et savoir à chaque instant quelle est l'action la plus rentable.

> **Comment utiliser `docs/` sans s'y perdre :**
> - **`docs/guide_epreuve.md` (ce fichier)** : démarche complète pas-à-pas, réflexes et dépannage.
> - **`docs/playbook_kiro.md`** : version condensée en 1 page (tableau horaire + choix d'approche).
> - **`docs/patterns_solveurs.md`** : blocs de code prêts à copier-coller pour brancher ALNS, VND, Recuit Simulé, Gurobi, CP-SAT ou Numba.
> - **`docs/sujets_precedents_kiro.md`** : repères sur les structures de problèmes industriels et pièges de format.
> - **`docs/ssh_polytechnique.md`** : procédure courte si vous déportez un calcul lourd sur un PC libre de l'X.

---

## 1. Les 5 règles d'or (à relire si vous hésitez)

1. **Valide d'abord, brillant ensuite.** Une solution simple 100 % faisable sur toutes les instances à 1h15 vaut infiniment plus qu'un algorithme sophistiqué qui plante à 5h50. On progresse toujours par paliers monotones.
2. **Suivez les euros, pas l'ego.** Le score est la **somme brute non normalisée** des coûts sur toutes les instances. Regardez toujours la colonne `PART` dans `python scripts/dashboard.py` : gagner 3 % sur `large`/`huge` rapporte presque toujours bien plus que prouver l'optimalité sur `small`.
3. **Un socle figé, des solveurs indépendants.** Toute l'équipe valide `Instance` et `Solution` dans `src/problem/adapter.py` une seule fois au début. Ensuite, chacun code dans son propre fichier `src/solvers/<mon_approche>.py` → zéro conflit Git.
4. **Toujours passer par `SolutionManager`.** Ne sauvegardez jamais un fichier solution à la main dans `best_solutions/`. `manager.submit()` écrit, relit depuis le disque, vérifie les contraintes et n'écrase le record que si le gain est réel.
5. **Soumettre tôt sur la plateforme KIRO.** Faites une première soumission test dès 1h15 pour prouver que votre vérificateur local donne exactement le même score que la plateforme. Un écart découvert à 1h15 prend 5 minutes à corriger ; découvert à 5h45, il peut coûter le classement.

---

## 2. Déroulé détaillé phase par phase

### Phase 0 (0h00 → 0h25) — Comprendre le sujet et figer le contrat

**Ne codez rien pendant les 15 premières minutes.** Lisez le sujet ensemble et répondez noir sur blanc à ces 5 questions :
- [ ] **Décisions :** qu'est-ce qui définit exactement une solution dans le fichier de sortie ? (Ne stocker que le minimal si le reste se déduit de manière déterministe.)
- [ ] **Contraintes dures vs pénalités molles :** quelles contraintes rendent une solution *invalide* (rejet plateforme), et lesquelles ajoutent juste un coût élevé dans l'objectif ?
- [ ] **Objectif :** quelles sont les différentes composantes du coût (fixes, variables, pénalités, non-linéarités) ?
- [ ] **Formats et conventions :** extension (`.json` ou `.csv`), identifiants 0-based ou 1-based, types stricts (`0`/`1` vs booléens, colonnes vides, séparateurs, unités).
- [ ] **Tolérances et cas limites :** tolérance numérique annoncée (ex. $10^{-5}$ → appliquer $10^{-6}$ en interne), cas dégénérés (groupe vide ou de taille 1, demande nulle, borne exacte).

**Actions immédiates (0h15 → 0h25) :**
1. Déposer tous les fichiers d'instances dans `data/` et lancer :
   ```powershell
   python scripts/inspect_data.py
   ```
2. Observer immédiatement le nombre d'instances, leurs tailles (`tiny`, `small`, `medium`, `large`, `huge`) et repérer s'il existe un fichier global partagé (à exclure dans `list_instance_paths()`).
3. Se mettre d'accord ensemble (5 min) sur les champs des dataclasses `Instance` et `Solution` et sur `solution_extension` dans `src/problem/adapter.py`.
4. Répartir les 3 rôles initiaux :
   - **Membre 1 (Socle & Performance) :** implémente `src/problem/adapter.py` et valide sur `tiny`.
   - **Membre 2 (Données & Baseline) :** analyse finement les ordres de grandeur des instances et prépare l'algorithme constructif `src/solvers/baseline.py`.
   - **Membre 3 (Modélisation exacte) :** écrit la formulation PLNE (Gurobi) ou CP-SAT sur papier puis dans un fichier `src/solvers/exact_mip.py` ou `exact_cpsat.py`.

---

### Phase 1 (0h25 → 1h15) — Jalon critique : 100 % faisable et checker validé

**Objectif unique :** avoir un score valide partout dans `best_solutions/` et vérifié sur la plateforme KIRO.

1. **Membre 1** code `load_instance`, `write_solution`, `read_solution`, `check_solution` dans `src/problem/adapter.py`, vérifie que `check_solution` retourne **exactement** le coût de l'exemple `tiny` de l'énoncé (avec un petit test unitaire), puis pousse sur `main`.
2. **Membres 2 et 3** font `git pull` dès que `adapter.py` est sur `main`.
3. **Membre 2** code une `baseline.py` **simple et robuste** (glouton propre, même naïf) et la teste d'abord en mode mono-processus pour déboguer vite :
   ```powershell
   python scripts/run_batch.py --solver baseline --filter tiny --workers 1
   python scripts/run_batch.py --solver baseline --time-limit 30 --workers 4
   ```
4. **Toute l'équipe** vérifie le tableau de bord et fait une **première soumission test** :
   ```powershell
   python scripts/dashboard.py
   python scripts/export_submission.py --zip submission_test.zip
   ```
   > **Stop-and-fix :** comparez chaque coût affiché par la plateforme KIRO avec `dashboard.py`. En cas de différence même minime, corrigez `adapter.py` **immédiatement** avant d'aller plus loin.

---

### Phase 2 (1h15 → 2h30) — Diagnostiquer où sont les gains et lancer les premiers vrais solveurs

Une fois le score sécurisé, **regardez les chiffres avant de choisir vos algorithmes** :
1. **Regardez la colonne `PART` de `dashboard.py`** : quelles 2 ou 3 instances pèsent le plus lourd ?
2. **Décomposez le coût de la baseline** (affichez temporairement la part de chaque terme de l'objectif sur `medium` et `large`) :
   - Si les **coûts fixes** (nombre de camions / ouvertures de sites) dominent → priorité aux opérateurs qui **suppriment/fusionnent** un camion ou un site.
   - Si les **pénalités de retard / dépassement** dominent → priorité à l'ordonnancement par urgence / fenêtres de temps et à CP-SAT / Regret.
   - Si les **distances / coûts variables** dominent → priorité aux échanges locaux (VND : `relocate`, `swap`, `2-opt`, `Or-opt`) et au clustering géographique.

**En parallèle pendant cette phase :**
- **Membre 3 (Exact sur petites/moyennes instances) :** lance Gurobi (`solve_mip_with_callback`, `mip_focus=1`) ou OR-Tools CP-SAT (`solve_cpsat_with_callback`) sur `small` et `medium` (warm-starté par `manager.load_best()`).
  - *Bénéfice double :* vous verrouillez des scores quasi-optimaux sur les petites instances, et la **borne inférieure (gap)** vous indique combien de % il reste réellement à gratter !
- **Membre 2 (Constructif + Recherche locale) :** améliore le constructif (tri pertinent, insertion avec regret, choix de la meilleure ressource/famille) et branche une première descente locale déterministe avec `src/meta/vnd.py`.
- **Membre 1 (Vitesse de l'évaluateur) :** prépare un évaluateur rapide (matrices précalculées dans `load_instance`, évaluation partielle / incrémentale ou boucle `@njit` Numba). *C'est cet investissement qui fera toute la différence en Phase 3.*

---

### Phase 3 (2h30 → 4h45) — Monter en puissance sur `large` et `huge`

Choisissez votre moteur principal dans `src/meta/` selon la nature du sujet (recettes prêtes dans [patterns_solveurs.md](patterns_solveurs.md)) :

| Ce qui caractérise votre sujet | Combinaison recommandée |
|---|---|
| **Séquencement / permutations / ordonnancement pur** (chaîne d'assemblage, jobs) | `SimulatedAnnealing` incrémental $O(1)$ + `cpsat_utils` (petites/moyennes ou LNS par fenêtres) |
| **Groupement / tournées / chargement de camions** (coûts fixes + contraintes par camion/route) | `ALNS` (destructions ciblées sur le pire coût) + `run_vnd` + collecte de pool pour `solve_set_partitioning` |
| **Design de réseau / flux multi-périodes / affectation** (majoritairement linéaire) | `solve_mip_with_callback` (Gurobi) + `fix_and_optimize` (libérer 1 zone / 1 fenêtre temporelle à la fois) |
| **Gros problème hybride difficile** | `ALNS` ou `SimulatedAnnealing` pour diversifier → `fix_and_optimize` ou `solve_set_partitioning` pour intensifier |

**Règles de travail pendant la Phase 3 :**
- **Warm-start systématique :** chaque nouveau solveur commence par `initial, cost = manager.load_best_with_cost()`. Vous améliorez toujours le record collectif au lieu de repartir de zéro.
- **Un seul opérateur nouveau à la fois :** testez chaque nouvel opérateur/voisinage sur une instance témoin (`medium` ou `large`, 30 s) et vérifiez qu'il améliore vraiment le score avant de passer au suivant.
- **Point d'équipe obligatoire de 5 minutes à 3h30 :**
  - Tous font `git pull` + `python scripts/dashboard.py`.
  - Identifier ce qui rapporte le plus de points par heure investie.
  - Abandonner sans regret une piste qui stagne ou prend trop de temps à déboguer.
- **Puissance supplémentaire si utile :** si vous avez besoin de faire tourner un gros ALNS / Recuit / CP-SAT sur `large`/`huge` pendant 5–10 min sans bloquer votre PC, utilisez 1 poste libre de l'X via `scripts/ssh_x.py` (voir [ssh_polytechnique.md](ssh_polytechnique.md)).

---

### Phase 4 (4h45 → 5h40) — Exploitation, multi-seed et finition

**À 4h45 : gel des grosses modifications de code.** Les 55 dernières minutes servent à extraire le maximum de vos meilleurs solveurs stables :

1. **Runs longs ciblés sur les instances à forte `PART` :**
   ```powershell
   python scripts/run_batch.py --solver alns --filter large --time-limit 300 --workers 2 --seed 1
   python scripts/run_batch.py --solver alns --filter large --time-limit 300 --workers 2 --seed 2
   ```
2. **Matheuristique de finition (les 15–20 dernières minutes de calcul) :**
   - **Set Partitioning / Covering** (`solve_set_partitioning`) sur le pool de bonnes routes/camions accumulés (avec `mip_start_subsets` issu du record courant, et `backend="auto"` qui bascule sur HiGHS si besoin).
   - **Fix-and-Optimize** (`fix_and_optimize`) sur la meilleure solution courante pour polir les interactions locales entre voisins/périodes.
3. **Synchronisation d'équipe :** tout le monde pousse ses records (`best_solutions/`) et fusionne si besoin via `scripts/merge_solutions.py`.

---

### Phase 5 (5h40 → 6h00) — Vérification finale et dépôt

**Ne jamais attendre 5h58 pour soumettre.** À **5h45 au plus tard** :

```powershell
git pull
python scripts/dashboard.py
python scripts/export_submission.py --zip submission_final.zip
python scripts/export_code.py --solvers <vos_solveurs_gagnants> --zip code_submission.zip
```

Vérifier impérativement :
- [ ] `dashboard.py` affiche **`COMPLET`** (aucune ligne `MANQUANT` ni `INVALIDE`).
- [ ] Les fichiers dans `submission/` ont exactement les noms et extensions attendus (sans aucun `.meta.json`).
- [ ] `export_code.py` affiche **`[OK (< 3000)]`** : le bundle `code_submission.zip` est prêt si le jury vous demande le code reproductible (< 3 000 lignes).
- [ ] Déposer sur la plateforme KIRO et **confirmer que le score total affiché par la plateforme correspond à celui de `dashboard.py`**.
- [ ] Si un dernier run améliore encore une instance à 5h53, ré-exporter proprement et re-soumettre cette instance.

---

## 3. Dépannage express (« Si… alors… »)

| Symptôme | Réflexe immédiat |
|---|---|
| `run_batch.py` affiche `[ERREUR]` sans détail clair | Relancer avec `--workers 1 --filter tiny` : exécution directe dans le terminal principal avec traceback complet. |
| `manager.submit()` refuse ma solution (`accepted = False`) | Afficher `result.message` retourné par `accepted, result = manager.submit(...)`. Vérifier aussi que `read_solution(write_solution(sol))` ne perd pas d'information. |
| La plateforme KIRO rejette un fichier pourtant `OK` en local | Ouvrir le fichier brut dans `best_solutions/` : vérifier indices `0`-based vs `1`-based, `0`/`1` vs `true`/`false`, séparateur CSV, colonnes vides sans espace, et marge numérique ($10^{-6}$). |
| Gurobi reste bloqué à 0 solution ou consomme trop de RAM | Régler `mip_focus=1`, fournir un `MIPStart` depuis `manager.load_best()`, renforcer les bornes des variables, ou passer à `fix_and_optimize` (sous-PLNE de 3–5 s) / CP-SAT. |
| Mon ALNS ou Recuit Simulé n'améliore presque rien | Mesurer le nombre d'itérations/seconde. Si < 100 itér/s → optimiser l'évaluateur (évaluation incrémentale ou Numba `@njit`). Si rapide mais bloqué dans un minimum local → ajouter une destruction ciblée sur le pire coût (pire camion/route/job) et activer `reheat_stagnation_iters`. |
| Conflit Git dans `best_solutions/` lors d'un `git pull` | **Ne jamais éditer un CSV/JSON de solution à la main !** Copier les fichiers du coéquipier dans un dossier temporaire `tmp_sols/`, garder votre version, puis lancer `python scripts/merge_solutions.py tmp_sols --label merge` : le checker gardera automatiquement le coût minimal valide. |
| Besoin de puissance de calcul en plus sans ralentir son PC | Utiliser 1 (ou 2 max) PC libre de l'X via `python scripts/ssh_x.py find` puis `run` avec des `--filter` disjoints (voir [ssh_polytechnique.md](ssh_polytechnique.md)). |

---

## 4. Rituel Git simple pour l'équipe

Pour éviter toute perte de temps en conflits Git :

- **Règle de séparation des fichiers :**
  - `src/problem/adapter.py` : modifié par **une seule personne** (M1), validé et poussé tôt sur `main`.
  - `src/solvers/` : **un fichier par personne et par approche** (ex. `baseline.py`, `alns_paul.py`, `mip_claire.py`).
- **Partager un nouveau solveur ou un record en 15 secondes :**
  ```powershell
  git pull --rebase
  python scripts/dashboard.py
  git add src/solvers/mon_solveur.py best_solutions/
  git commit -m "alns: gain -4.2% sur large"
  git push
  ```
- **Avant de lancer un run long**, faites toujours un `git pull` pour bénéficier du dernier record d'un coéquipier via `manager.load_best()`.
- **Ne jamais commiter** `data/`, `submission/`, `*.zip` ni aucun fichier `*.lic` (déjà protégés par `.gitignore`).
