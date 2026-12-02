# Prompts de pilotage — KIRO 2026 (Copier-Coller)

Boîte à prompts prête à l'emploi pour piloter efficacement les agents autonomes tout au long des 6 heures d'épreuve, en préservant le quota **Gemini Pro**.

> **Règles d'or de gestion du contexte et du quota :**
> - **Ouvrir une nouvelle conversation à chaque grande phase** (Conv 1 → Conv 2 → Conv 3 → Conv 4) : toute la mémoire vit sur disque (`AGENTS.md`, `best_solutions/`, `runs/strategy_board.json`, `runs/experiments.jsonl`, `runs/pools/`), donc chaque nouveau fil repart avec 100 % du contexte utile et ~5× moins de tokens.
> - **Laisser le CPU travailler 85 % du temps à 0 token** (`scripts/autopilot.py`), et ne réveiller les agents que sur plateau ou pour concevoir une nouvelle approche.

---

## Prompt 1 — Démarrage à 0h00 *(Nouvelle conversation #1 + PDF du sujet + fichiers dans `data/`)*

```text
Voici le sujet du KIRO 2026 (en pièce jointe). Toutes les données d'entrée sont déjà dans `data/`.

Active le skill `kiro-bootstrap` et exécute-le de bout en bout de manière autonome :
1. Lis intégralement l'énoncé et lance `python scripts/inspect_data.py` (si les instances sont en Excel `.xlsx`, inspecte les onglets avec `pandas`/`openpyxl`).
2. Avant de coder, résume en 10 lignes : variables de décision, contraintes dures vs pénalités molles, formule exacte de l'objectif, format exact de sortie (extension, 0/1-based, types stricts, tolérance numérique) et archétype algorithmique dominant.
3. Implémente `src/problem/adapter.py` proprement (tableaux NumPy contigus précalculés dans `Instance`, marge de sécurité interne 10x plus stricte que la plateforme, et `cost_breakdown()` décomposant chaque terme de l'objectif).
4. Crée `tests/test_problem.py` qui vérifie : (a) le coût exact sur l'exemple de référence (`tiny`) si fourni, (b) l'aller-retour disque write->read->check, (c) le rejet de CHAQUE contrainte dure violée. Lance `python -m unittest discover -s tests -v`.
5. Implémente une baseline 100 % faisable et rapide dans `src/solvers/baseline.py`, teste en `--workers 1` sur la plus petite instance puis lance sur toutes les instances via `scripts/run_batch.py`.
6. Lance `python scripts/dashboard.py --breakdown` et `python scripts/export_submission.py --zip submission_v0.zip`.

STOPPE-TOI LÀ et rends-moi un bilan clair (coûts, parts `PART`, composante dominante) afin que je valide `submission_v0.zip` sur la plateforme KIRO avant qu'on lance les solveurs lourds.
```

---

## Prompt 1b — Urgence : écart de score ou rejet sur la plateforme KIRO

```text
Écart détecté sur la plateforme KIRO lors du test de `submission_v0.zip` :
- Ce que renvoie notre `dashboard.py` : <COPIER ICI>
- Ce que renvoie la plateforme KIRO : <COPIER ICI>

Ne touche à aucun solveur. Compare ligne par ligne l'énoncé, `src/problem/adapter.py` et un fichier généré dans `submission/`. Identifie la cause exacte (indice 0/1-based, formule, arrondi, séparateur/format, cas limite), corrige `adapter.py`, ajoute un test de non-régression dans `tests/test_problem.py`, relance `baseline` + `dashboard.py --breakdown` et régénère `submission_v0.zip`.
```

---

## Prompt 2 — Attaque parallèle multi-approches (~0h50, *Nouvelle conversation #2*)

*À lancer uniquement après validation du match exact sur la plateforme KIRO.*

```text
Le checker `src/problem/adapter.py` et `submission_v0.zip` sont 100 % validés sur la plateforme KIRO (écart nul).

Active `kiro-orchestrator` et lance `run_workflow` avec `.agents/skills/kiro-orchestrator/scripts/kiro_optimize_round.py` pour le Round 1 (`round_id=1`, `time_limit_per_agent=75`, `allow_ssh_x=false`), avec le `focus_hint` suivant :

"Organise 3 pistes strictement complémentaires :
1. `r1_exact` : modèle exact Gurobi (`solve_mip_with_callback`, licence complète disponible hors sandbox) et/ou OR-Tools CP-SAT (`solve_cpsat_with_callback`) sur les petites et moyennes instances pour obtenir des solutions optimales et enregistrer les bornes inférieures (dual bounds) dans `runs/strategy_board.json`.
2. `r1_meta` : métaheuristique rapide taillée pour le poste de coût dominant (`ALNS` + `ColumnPool` dans `runs/pools/`, ou `SimulatedAnnealing` incrémental O(1)), profilée via `scripts/profile_solver.py` et accélérée Numba `@njit` si le goulot est l'évaluation.
3. `r1_vnd` : constructif avancé (k-Regret / tri critique) + descente locale déterministe `run_vnd` multi-voisinages ciblant directement les instances à plus forte `PART`."

Une fois le workflow terminé, affiche `dashboard.py --breakdown`, les bornes inférieures trouvées (gaps restants par instance) et ta recommandation pour la phase continue.
```

---

## Prompt 3 — Mode Marathon Continu 6h économe en quota (~1h45 → 4h45, *Nouvelle conversation #3*)

```text
Active `kiro-orchestrator` et lance le mode marathon continu économe en quota via `run_workflow` sur `.agents/skills/kiro-orchestrator/scripts/kiro_continuous_loop.py` avec ces `Args` exacts :

{
  "total_budget_minutes": 180,
  "max_rounds": 5,
  "max_parallel_agents": 2,
  "compute_burst_seconds": 900,
  "step_time_limit": 45,
  "agent_time_limit": 90,
  "compute_gain_skip_pct": 0.4,
  "min_llm_gain_pct": 0.15,
  "max_stagnant_llm_rounds": 2,
  "light_model": "flash",
  "coder_model": "inherit",
  "allow_ssh_x": false,
  "focus_hint": "Concentre 80% de l'effort sur les instances représentant la plus grosse PART dans `dashboard.py --breakdown`. Privilégie la vitesse d'évaluation (delta O(1) / Numba @njit), des opérateurs ciblés sur la composante de coût dominante, et les matheuristiques (`solve_set_partitioning` sur `ColumnPool`, `fix_and_optimize` ou `cpsat_lns`)."
}
```

> **Alternative ultra-économe en quota :** lancer `python scripts/autopilot.py --duration 7200 --step-time 60` dans un terminal PowerShell (0 token LLM) et utiliser uniquement le **Prompt 4** toutes les 45 min quand le score plafonne.

---

## Prompt 4 — Percée algorithmique sur plateau *(idéal avec `/boost`)*

```text
Nos solveurs actuels plafonnent sur les plus grosses instances. Active `kiro-optimize` et fais un diagnostic chirurgical :

1. Lance `python scripts/dashboard.py --breakdown`, lis `runs/strategy_board.json` et `runs/autopilot_state.json`.
2. Écris un mini-script d'inspection (dans `scratch/` ou one-liner) pour examiner la structure concrète de notre meilleure solution actuelle sur l'instance la plus lourde (ex. taux de remplissage, pénalités résiduelles, pires camions/tournées/jobs, goulots).
3. Lance `python scripts/profile_solver.py` (10s) sur notre meilleur solveur pour voir le vrai goulot CPU et le nombre d'évaluations/sec.
4. Identifie LA rupture la plus rentable parmi :
   - réécriture du noyau chaud en Numba `@njit` / évaluation incrémentale O(1) (x10 à x100 en vitesse) ;
   - nouvel opérateur de destruction/mouvement ciblant le défaut structurel observé à l'étape 2 ;
   - matheuristique (`cpsat_lns`, `fix_and_optimize` par fenêtre/zone, ou `solve_set_partitioning` sur un `ColumnPool` enrichi).
5. Implémente cette amélioration dans un solveur dédié, prouve le gain via `python scripts/benchmark.py --seeds 1 2 --time-limit 30`, puis lance un run d'exploitation sur les instances prioritaires.
```

---

## Prompt 5 — Finition, Consolidation `< 3 000 lignes` & Export final (~4h45–5h15, *Nouvelle conversation #4*)

```text
Il reste environ 1 heure avant la fin de l'épreuve : on gèle les nouvelles pistes risquées et on passe en phase de finition et consolidation.

1. Fais `python scripts/dashboard.py --breakdown` et `python scripts/merge_solutions.py` si des solutions d'équipe sont en attente.
2. Consolide nos meilleures techniques gagnantes dans 1 à 2 fichiers solveurs propres et concis (ex. `src/solvers/final_solver.py` + `src/solvers/finisher.py`) afin que le code reproductible reste nettement sous 3 000 lignes.
3. Passe une passe matheuristique de finition (`solve_set_partitioning` sur tous les `ColumnPool` accumulés dans `runs/pools/` avec `MIPStart`, et/ou `fix_and_optimize` / `cpsat_lns`) sur les instances à forte `PART` qui ne sont pas encore prouvées optimales.
4. Vérifie :
   - `python -m unittest discover -s tests -v` (100 % vert) ;
   - `python scripts/dashboard.py --breakdown` (`COMPLET`, 0 instance manquante ou invalide) ;
   - `python scripts/export_submission.py --zip submission_final.zip` ;
   - `python scripts/export_code.py --solvers <nos_gagnants> --zip code_submission.zip` (confirme `[OK (< 3000)]` et que `main.py` tourne sans erreur sur `tiny`).
5. Donne-moi la commande `autopilot.py` (0 token) à laisser tourner jusqu'à 5h45 pour gratter les derniers euros.
```

---

## Bonus — Déport ponctuel sur un PC 28 cœurs de l'X (SSH)

```text
On a un gros run CPU-bound (CP-SAT ou ALNS+Numba) à lancer sur `<instance>` sans bloquer mon PC.
Utilise `scripts/ssh_x.py` (respecte strictement la règle NFS : uniquement `src/`, `scripts/`, `requirements.txt` et `data/`, 1 seul poste avec `USERS = 0` et `nice -n 10`) :
1. Trouve un poste libre (`python scripts/ssh_x.py find --sample 8 --count 3`).
2. Envoie `data/` si pas encore fait (`--sync-data`) et lance `<solveur>` sur `--filter <instance>` pendant `<duree>`s avec `--workers 8`.
3. Vérifie que les records sont bien fusionnés localement dans `best_solutions/` et affiche `dashboard.py`.
```

---

## Calendrier de pilotage résumé

| Heure | Conversation | Action | Quota LLM |
|---|---|---|---|
| **0h00** | Conv 1 (neuve) | **Prompt 1** (`kiro-bootstrap`) → validation plateforme à ~0h45 | Faible |
| **0h50** | Conv 2 (neuve) | **Prompt 2** (Round 1 : Exact + Méta + VND en parallèle) | Modéré |
| **1h45 – 4h45** | Conv 3 (neuve) | **Prompt 3** (`kiro_continuous_loop`) **ou** `autopilot.py` + **Prompt 4** (`/boost`) | Contrôlé (85 % CPU à 0 token) |
| **4h45 – 5h30** | Conv 4 (neuve) | **Prompt 5** (Finisher + consolidation `< 3 000 l.` + zips) | Faible |
| **5h30 – 5h50** | Terminal local | `autopilot.py` (0 token) → `export_submission.py` → dépôt final | **0 token** |
