# Recettes prêtes à l'emploi — Solveurs & Métaheuristiques

Exemples courts et directement réutilisables pour brancher chaque brique de `src/meta/` dans un fichier `src/solvers/<approche>.py`.

---

## 1. Template minimal d'un solveur (`src/solvers/mon_solveur.py`)

```python
"""Solveur d'amélioration lancé via `python scripts/run_batch.py --solver mon_solveur`."""

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 60.0,
    seed: int = 42,
) -> None:
    # Warm-start automatique depuis le meilleur record existant (ou construction initiale).
    initial, initial_cost = manager.load_best_with_cost()
    if initial is None:
        initial = build_initial_solution(instance)
        manager.submit(initial, solver_name="mon_solveur_init")

    ...
    manager.submit(best_sol, solver_name="mon_solveur")
```

> **Astuce débogage :** utilisez `--workers 1` dans `run_batch.py` pour exécuter dans le processus principal et obtenir immédiatement les `print()` et stack traces complètes.

---

## 2. Combo ALNS + VND + Set Partitioning (VRP, tournées, chargement de camions)

```python
from src.meta import ALNS, ALNSConfig, run_vnd, solve_set_partitioning

# Pool de colonnes/tournées/camions collecté pendant l'ALNS :
# clé = frozenset des éléments couverts, valeur = (coût_exact, payload).
pool: dict[frozenset[int], tuple[float, tuple]] = {}

def register_columns(solution) -> None:
    for group in solution.groups:
        key = frozenset(group.items)
        cost = evaluate_group(instance, group)
        if key not in pool or cost < pool[key][0]:
            pool[key] = (cost, group.to_payload())

def local_search(sol):
    best_sol, _ = run_vnd(
        initial_solution=sol,
        neighborhoods=[relocate_step, swap_step, two_opt_step],
        cost_fn=lambda s: fast_cost(instance, s),
        time_limit=0.5,
    )
    register_columns(best_sol)
    return best_sol

# 80 % du budget pour ALNS, 20 % pour recombiner le pool au PLNE.
alns_budget = 0.8 * time_limit
engine = ALNS(
    destroy_ops=[worst_removal, related_removal, random_removal],
    repair_ops=[regret2_repair, noisy_greedy_repair],
    cost_fn=lambda s: fast_cost(instance, s),
    clone_fn=lambda s: s.clone(),
    config=ALNSConfig(time_limit=alns_budget, seed=seed),
    local_search_fn=local_search,
    on_new_best=lambda sol, _cost: manager.submit(sol, solver_name="alns"),
)
best_sol, _ = engine.run(initial)
register_columns(best_sol)

# Recombinaison globale : bascule automatiquement sur HiGHS (SciPy) si Gurobi est limité !
mip_start = [frozenset(g.items) for g in best_sol.groups]
obj, chosen_groups = solve_set_partitioning(
    items=instance.all_items,
    pool=pool,
    time_limit=max(5.0, time_limit - alns_budget),
    covering=False,  # True si retirer un doublon préserve la faisabilité (Set Covering)
    mip_start_subsets=mip_start,
    backend="auto",  # "auto" = Gurobi puis HiGHS sans limite de taille
    on_incumbent=lambda payloads, _o: manager.submit(
        rebuild_solution(payloads), solver_name="alns_sp"
    ),
)
```

---

## 3. Recuit Simulé incrémental en $O(1)$ (séquencement, permutations, affectations)

Ne cloner la solution **que lorsqu'un record tombe** ; proposer uniquement un mouvement léger `(move, delta)` :

```python
from src.meta import SAConfig, SimulatedAnnealing

def propose_move(state, rng):
    i, j = rng.sample(range(len(state)), 2)
    delta = compute_swap_delta(instance, state, i, j)
    if delta is None:  # mouvement infaisable -> rejet en O(1)
        return None
    return (i, j), delta

def apply_move(state, move):
    i, j = move
    state[i], state[j] = state[j], state[i]

sa = SimulatedAnnealing(
    propose_move=propose_move,
    apply_move=apply_move,
    cost_fn=lambda s: exact_cost(instance, s),
    clone_fn=lambda s: s.copy(),
    config=SAConfig(
        time_limit=time_limit,
        start_temp_ratio=0.03,
        reheat_stagnation_iters=50_000,
        seed=seed,
    ),
    on_new_best=lambda s, _c: manager.submit(to_solution(s), solver_name="sa"),
)
sa.run(initial_state)
```

---

## 4. Gurobi PLNE avec callback live et Fix-and-Optimize

```python
import gurobipy as gp
from gurobipy import GRB
from src.meta import fix_and_optimize, solve_mip_with_callback

model = gp.Model("kiro_mip")
x = {(i, k): model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{k}") for i in items for k in bins}
# ... contraintes et objectif ...
model.update()

def extract(get_val):
    return build_solution_from_vars({key: get_val(var) for key, var in x.items()})

# Phase 1 : PLNE direct (excellent sur small/medium) avec sauvegarde en direct.
obj, sol = solve_mip_with_callback(
    model=model,
    extract_incumbent=extract,
    on_incumbent=lambda s, _o: manager.submit(s, solver_name="gurobi_mip"),
    time_limit=min(time_limit, 60.0),
    mip_focus=1,
)

# Phase 2 (sur large/huge) : Fix-and-Optimize à partir d'une solution heuristique.
def neighborhood(iteration: int):
    # Exemple : libérer un bloc glissant de 3 groupes/périodes/camions à chaque itération.
    window = select_window(iteration)
    return [(i, k) for (i, k) in x if k in window]

fix_and_optimize(
    model=model,
    decision_vars=x,
    initial_values=solution_to_var_dict(initial),
    neighborhood_generator=neighborhood,
    time_limit=time_limit,
    subproblem_time_limit=4.0,
    on_improvement=lambda vals, _o: manager.submit(
        build_solution_from_vars(vals), solver_name="fix_opt"
    ),
)
```

---

## 5. OR-Tools CP-SAT (ordonnancement, car sequencing, bin-packing)

CP-SAT fonctionne sur tous les postes (local + PC Linux de l'X 28 cœurs) sans aucune licence :

```python
from ortools.sat.python import cp_model
from src.meta import solve_cpsat_with_callback

model = cp_model.CpModel()

# Exemple ordonnancement (machines + opérateurs) :
# - intervalles fixes : model.new_interval_var(start, duration, end, name)
# - intervalles optionnels (machine/opérateur choisi) :
#   model.new_optional_interval_var(start, duration, end, is_present, name)
# - non-chevauchement sur une ressource : model.add_no_overlap(intervals_on_machine)
# - capacité cumulative (ex. stock/poids/camions) : model.add_cumulative(intervals, demands, cap)
# - ratio p/q sur fenêtre glissante (car sequencing) :
#   for t in range(N - q + 1): model.add(sum(has_opt[t + k] for k in range(q)) <= p)
# - warm-start (hint) depuis l'heuristique : model.add_hint(var, val)

status, obj, sol = solve_cpsat_with_callback(
    model=model,
    extract_solution=lambda val: extract_from_cpsat(val),
    on_incumbent=lambda s, _o: manager.submit(s, solver_name="cpsat"),
    time_limit=time_limit,
    workers=8,
)
```

---

## 6. Accélération Numba (`@njit`) — Les 4 règles d'or

1. **Tableaux NumPy contigus uniquement** (`int64`, `float64`) : convertissez les dataclasses / listes Python en tableaux 1D/2D dans `load_instance()`.
2. **Pas d'objets Python ni de dictionnaires dans la fonction `@njit`** : utilisez des indices `0..N-1` et des tableaux plats (ex. CSR `offsets` + `indices` pour les graphes creux).
3. **Éviter les allocations dans la boucle chaude** : passez les buffers pré-alloués en arguments.
4. **Warm-up hors chrono** : appelez la fonction `@njit` une fois sur un petit cas factice avant de démarrer le compteur `time_limit` (la première compilation prend ~1–2 s).
