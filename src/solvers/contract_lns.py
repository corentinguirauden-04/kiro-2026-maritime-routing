"""Matheuristique Contract-Graph LNS (Local Branching sur ``e0[m,t]``) pour KIRO 2026.

Idée clé : l'ossature combinatoire globale du problème est le graphe des contrats
``e0[m, t]`` (au plus 118 couples ``(compagnie, site)`` actifs). Contrairement au
Fix-and-Optimize classique qui fige la moitié des flux, ce solveur garde **les 213 flux
simultanément libres** et pilote le voisinage directement sur ``e0[m, t]`` :
1. **Réoptimisation globale à ``e0`` fixé (K_e = 0)** : ~800 routes actives, tous les
   213 flux, splits, ports et réutilisations réoptimisés conjointement ;
2. **Contract Local Branching (K_e = 4 -> 8 -> 14)** : borne la distance de Hamming
   sur ``e0[m, t]`` (sans aucune limite sur ``u[r]`` ni ``x[r]``) pour échanger des
   slots ``max_sites`` entre sites peu denses et hubs SPOT ;
3. **Prune-Tiny-MT** : force la fermeture de 1 à 3 contrats ``(m, t)`` à très faible
   volume (< 200 TEU) tout en autorisant ``K_e`` ouvertures de nouveaux contrats ailleurs.
"""

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import (
    _apply_mipstart,
    _critical_scenarios,
    _evaluate_and_submit,
    _is_whole_carrier_instance,
    build_exact_diff_model,
)


def _active_contracts(
    instance: Instance, x_map: dict[int, int]
) -> dict[tuple[int, int], int]:
    """Renvoie le volume nominal (TEU) par contrat actif ``(m, t)`` hors SPOT."""
    spot_m = instance.spot_carrier_id
    mt_vol: dict[tuple[int, int], int] = defaultdict(int)
    for r, q in x_map.items():
        if q <= 0:
            continue
        m = int(instance.route_carrier[r])
        if m == spot_m:
            continue
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        mt_vol[(m, td)] += q
        if ta != td:
            mt_vol[(m, ta)] += q
    return mt_vol


def _select_candidate_contracts(
    instance: Instance,
    x_map: dict[int, int],
    rng: np.random.Generator,
    extra_per_carrier: int = 8,
) -> set[tuple[int, int]]:
    """Retourne les contrats actifs + les meilleurs contrats candidats (gros flux / SPOT)."""
    spot_m = instance.spot_carrier_id
    active = set(_active_contracts(instance, x_map).keys())

    # Score chaque (m, t) inactif par le volume des flux SPOT et gros flux qu'il pourrait servir
    spot_flows = {
        int(instance.route_flow[r])
        for r, q in x_map.items()
        if q > 0 and int(instance.route_carrier[r]) == spot_m
    }
    mt_score: dict[tuple[int, int], float] = defaultdict(float)
    for r in range(instance.num_routes):
        m = int(instance.route_carrier[r])
        if m == spot_m:
            continue
        fid = int(instance.route_flow[r])
        n_f = float(instance.flow_n[fid])
        weight = n_f * (3.0 if fid in spot_flows else 1.0)
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        if (m, td) not in active:
            mt_score[(m, td)] += weight
        if ta != td and (m, ta) not in active:
            mt_score[(m, ta)] += weight

    selected = set(active)
    by_m: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for (m, t), sc in mt_score.items():
        # Légère perturbation aléatoire pour diversifier les candidats entre itérations
        by_m[m].append((sc * float(rng.uniform(0.75, 1.25)), t))
    for m, lst in by_m.items():
        lst.sort(reverse=True)
        for _, t in lst[:extra_per_carrier]:
            selected.add((m, t))
    return selected


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
) -> None:
    """Exécute le Contract-Graph LNS (Local Branching sur ``e0[m, t]``, 213 flux libres)."""
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    seed_x = dict(cur_sol.x)
    seed_c = float(cur_cost)
    threads = 14
    whole_c = _is_whole_carrier_instance(instance)
    reuse_scens = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, seed_x, top_k=12)
    )

    t_b = time.perf_counter()
    model, h = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=reuse_scens
    )
    print(
        f"[contract_lns] {instance.name}: model built in {time.perf_counter()-t_b:.1f}s "
        f"(vars={model.NumVars}, constrs={model.NumConstrs}, init={seed_c:,.0f})",
        flush=True,
    )

    e0 = h["e0"]
    w_nom = h["w_nom"]
    routes_f = h["routes"]
    x_f = h["x"]
    x_f_list = [x_f[r] for r in routes_f]

    for wv in w_nom.values():
        wv.BranchPriority = 100
    for ev in e0.values():
        ev.BranchPriority = 50

    model.Params.OutputFlag = 0
    model.Params.Method = 2
    model.Params.MIPFocus = 1
    model.Params.Heuristics = 0.5
    model.Params.RINS = 10
    model.Params.StartNodeLimit = 10
    model.Params.Threads = threads

    it = 0
    stagnant = 0
    lb_constr = None

    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 8.0:
            break

        if lb_constr is not None:
            model.remove(lb_constr)
            lb_constr = None

        mt_vol = _active_contracts(instance, seed_x)
        active_mt = set(mt_vol.keys())
        mode = it % 5

        # Réinitialise les bornes de e0
        for ev in e0.values():
            ev.LB, ev.UB = 0.0, 1.0

        if mode == 0 and it == 0:
            # Itération 0 : réoptimisation globale des 213 flux à graphe de contrats e0 FIXÉ
            for key, ev in e0.items():
                val = 1.0 if key in active_mt else 0.0
                ev.LB, ev.UB = val, val
            sub_tl = min(22.0, rem)
            label = "FIXED_E0(213f)"
        elif mode in (0, 2):
            # Contract Local Branching : tous les 213 flux libres, <= K_e contrats changent
            k_e = 4 if stagnant == 0 else (8 if stagnant == 1 else (14 if stagnant == 2 else 22))
            cand_mt = _select_candidate_contracts(
                instance, seed_x, rng, extra_per_carrier=6 if k_e <= 8 else 12
            )
            for key, ev in e0.items():
                if key not in cand_mt:
                    ev.UB = 0.0
            hamming_e = gp.quicksum(
                (1.0 - ev) if key in active_mt else ev
                for key, ev in e0.items()
                if key in cand_mt
            )
            lb_constr = model.addConstr(hamming_e <= float(k_e), name="lb_e0")
            sub_tl = min(28.0 if stagnant < 2 else 40.0, rem)
            label = f"LB_E0(K={k_e},|E|={len(cand_mt)})"
        elif mode in (1, 3):
            # Prune-Tiny-MT : force la fermeture de 2 contrats < 250 TEU + K_e=8 swaps libres
            tiny = sorted(
                (vol, key) for key, vol in mt_vol.items() if vol < 250
            )
            cand_mt = _select_candidate_contracts(
                instance, seed_x, rng, extra_per_carrier=8
            )
            for key, ev in e0.items():
                if key not in cand_mt:
                    ev.UB = 0.0
            n_kill = min(2 if mode == 1 else 3, len(tiny))
            killed: list[tuple[int, int]] = []
            if n_kill > 0:
                pool_idx = rng.choice(
                    min(len(tiny), 12), size=n_kill, replace=False
                )
                for idx in pool_idx:
                    k_mt = tiny[int(idx)][1]
                    if k_mt in e0:
                        e0[k_mt].UB = 0.0
                        killed.append(k_mt)
            k_e = 10 + n_kill
            hamming_e = gp.quicksum(
                (1.0 - ev) if key in active_mt else ev
                for key, ev in e0.items()
                if key in cand_mt
            )
            lb_constr = model.addConstr(hamming_e <= float(k_e), name="lb_e0")
            sub_tl = min(28.0 if stagnant < 2 else 38.0, rem)
            label = f"PRUNE_TINY(kill={len(killed)},K={k_e})"
        else:
            # Réorganisation complète de 2 compagnies (leurs e0 totalement libres, autres e0 fixés)
            spot_m = instance.spot_carrier_id
            reg_m = [m for m in range(instance.num_carriers) if m != spot_m]
            chosen_m = set(rng.choice(reg_m, size=2, replace=False).tolist())
            for (m, t), ev in e0.items():
                if m not in chosen_m:
                    val = 1.0 if (m, t) in active_mt else 0.0
                    ev.LB, ev.UB = val, val
            sub_tl = min(30.0 if stagnant < 2 else 42.0, rem)
            label = f"REORG_M{sorted(chosen_m)}"

        if mode not in (1, 3):
            _apply_mipstart(h, seed_x)
        model.Params.TimeLimit = sub_tl
        model.Params.Seed = int(seed + 31 * it)

        best_sub = [seed_x, seed_c, False]

        def _cb(cbm: Any, where: int) -> None:
            if where == GRB.Callback.MIPSOL:
                obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
                if obj < best_sub[1] - 50.0:
                    vals = cbm.cbGetSolution(x_f_list)
                    xm = {
                        routes_f[i]: int(round(v))
                        for i, v in enumerate(vals)
                        if v > 0.5
                    }
                    ok, c_val = _evaluate_and_submit(
                        instance, manager, xm, solver_name="contract_lns", reuse_tl=0.8
                    )
                    if ok and c_val < best_sub[1] - 1.0:
                        best_sub[0], best_sub[1], best_sub[2] = xm, c_val, True

        model.optimize(_cb)

        if model.SolCount > 0 and model.ObjVal < best_sub[1] - 50.0:
            xm = {
                routes_f[i]: int(round(float(v.X)))
                for i, v in enumerate(x_f_list)
                if float(v.X) > 0.5
            }
            ok, c_val = _evaluate_and_submit(
                instance, manager, xm, solver_name="contract_lns", reuse_tl=1.2
            )
            if ok and c_val < best_sub[1] - 1.0:
                best_sub[0], best_sub[1], best_sub[2] = xm, c_val, True

        if best_sub[2]:
            gain = seed_c - best_sub[1]
            seed_x, seed_c = best_sub[0], best_sub[1]
            stagnant = 0
            print(
                f"  [contract_lns {label}] {instance.name}: GAIN -{gain:,.0f} -> {seed_c:,.0f} "
                f"(t={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        else:
            stagnant += 1
        it += 1

    model.dispose()
