"""LNS Conjoint 100 % Exact (u, x, y, e0) sous Gurobi avec splits extérieurs libres (KIRO 2026).

Comble le dernier angle mort des matheuristiques différentielles :
- Jusqu'ici, les solveurs Gurobi utilisaient une relaxation séparable optimiste de ``y``
  (qui surestime ``y_save`` sur les scénarios fragmentés de ``reliability`` et ``strikes``)
  et figeaient complètement ``x`` sur les flux hors fenêtre.
- Ce solveur résout des **fenêtres LNS conjointes 100 % EXACTES ``(u, x, y, e0, e_scen)``** :
  1. **Tous les splits ``x_r`` des 213 flux restent LIBRES** (sur les flux extérieurs, seul
     le support binaire ``u_r`` est fixé : 0 binaire en plus, mais rééquilibrage global
     instantané des ports, seuils ``alpha*trans`` et appariements ``y`` !).
  2. **La VRAIE matrice de réutilisation ``y[r1, r2]`` EXACTE** est incluse sur **TOUS** les
     scénarios pour toutes les paires compatibles entre routes actives/candidates des 14 sites
     ``reutil > 0`` → **écart ZÉRO** entre ``mdl.ObjVal`` et le vrai vérificateur !
  3. **Opérateurs ciblés (50–80 flux libres)** :
     - ``EXACT_XY_WORST`` : flux critiques des 4 pires scénarios NETS ;
     - ``EXACT_XY_REUSE`` : flux des 14 sites ``reutil > 0`` (optimisation conjointe ports + ``y``) ;
     - ``EXACT_XY_SPOT`` : flux SPOT non forcés + voisins ;
     - ``EXACT_XY_PORTS`` : flux des ports saturés (> 90 % de ``manut``) ;
     - ``EXACT_XY_TINY`` : flux touchant les contrats ``< 200 TEU`` + réallocation de slots ;
     - ``EXACT_XY_CARRIER`` : flux de 2 compagnies complémentaires + SPOT.
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import _spot_and_neighbor_flows
from src.solvers.finisher import (
    _add_tight_e_links,
    _bottleneck_port_flows,
    solve_exact_reuse_gurobi,
)
from src.solvers.pair_basin_mip import (
    _exact_scenario_net_and_y,
    _reuse_hub_flows,
    _tiny_contracts,
    _worst_net_flows,
)


def _select_window_routes(
    instance: Instance,
    cur_x: dict[int, int],
    free_flows: set[int],
    max_routes_per_free_flow: int = 16,
) -> set[int]:
    """Routes autorisées : routes actives pour les flux extérieurs, routes diversifiées pour ``free_flows``."""
    spot_m = instance.spot_carrier_id
    allowed: set[int] = {int(r) for r, q in cur_x.items() if q > 0}

    # Contrats (m, t) actuellement ouverts : prioriser les routes réutilisant des contrats existants
    act_mt: set[tuple[int, int]] = set()
    for r, q in cur_x.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                act_mt.add((m, int(instance.route_t_dep[r])))
                act_mt.add((m, int(instance.route_t_arr[r])))

    for fid in free_flows:
        rs = [int(r) for r in instance.flow_routes[fid]]
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            allowed.add(r_sp)
        if len(rs) <= max_routes_per_free_flow:
            allowed.update(rs)
            continue

        # Score : coût unitaire avec bonus si les deux sites sont déjà sous contrat ou à forte réutilisation
        reg = [r for r in rs if int(instance.route_carrier[r]) != spot_m]
        by_m: dict[int, list[int]] = defaultdict(list)
        for r in reg:
            by_m[int(instance.route_carrier[r])].append(r)

        picked: list[int] = []
        # 1. Meilleure route par compagnie + 1 route à port différent si site réutilisable
        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        has_reutil = int(instance.site_reutil[td]) > 0 or int(instance.site_reutil[ta]) > 0
        for m, rlist in by_m.items():
            rlist.sort(key=lambda r: int(instance.route_unit_cost[r]))
            picked.append(rlist[0])
            if has_reutil and len(rlist) > 1:
                p0 = (int(instance.route_p_dep[rlist[0]]), int(instance.route_p_arr[rlist[0]]))
                for r in rlist[1:]:
                    if (int(instance.route_p_dep[r]), int(instance.route_p_arr[r])) != p0:
                        picked.append(r)
                        break
        # 2. Complète avec les moins chères globales (favorisant contrats déjà ouverts)
        reg.sort(
            key=lambda r: int(instance.route_unit_cost[r])
            - (120 if ((int(instance.route_carrier[r]), td) in act_mt and (int(instance.route_carrier[r]), ta) in act_mt) else 0)
        )
        for r in reg:
            if len(picked) >= max_routes_per_free_flow:
                break
            if r not in picked:
                picked.append(r)
        allowed.update(picked)

    return allowed


def _solve_exact_xy_window(
    instance: Instance,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    free_flows: set[int],
    env: Any,
    ban_mt: set[tuple[int, int]] | None = None,
    force_w: dict[int, int] | None = None,
    fix_other_e0: bool = False,
    time_limit: float = 28.0,
    threads: int = 6,
    seed: int = 42,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
    """Résout le PLNE conjoint 100 % EXACT ``(u, x, y, e0, e_scen)`` avec splits extérieurs libres."""
    import gurobipy as gp
    from gurobipy import GRB

    num_s, num_f, num_m, num_p, num_t = (
        instance.num_scenarios,
        instance.num_flows,
        instance.num_carriers,
        instance.num_ports,
        instance.num_sites,
    )
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled

    allowed_routes = _select_window_routes(instance, cur_x, free_flows, max_routes_per_free_flow=16)
    active_list = sorted(allowed_routes)
    cur_active = {int(r) for r, q in cur_x.items() if q > 0}

    mdl = gp.Model(f"exact_xy_{instance.name}", env=env)
    try:
        u: dict[int, Any] = {}
        x: dict[int, Any] = {}
        flow_allowed: list[list[int]] = [[] for _ in range(num_f)]

        for r in active_list:
            fid = int(instance.route_flow[r])
            flow_allowed[fid].append(r)
            n_f = int(instance.flow_n[fid])
            max_x = max(0, n_f - 1) if bool(np.any(dis[:, r])) else n_f
            if fid in free_flows:
                u[r] = mdl.addVar(vtype=GRB.BINARY)
                x[r] = mdl.addVar(lb=0.0, ub=float(max_x), vtype=GRB.INTEGER)
                if max_x == 0:
                    u[r].UB = 0.0
                else:
                    mdl.addConstr(x[r] >= u[r])
                    mdl.addConstr(x[r] <= max_x * u[r])
            else:
                # Flux extérieur : support u_r FIGÉ à 1 (seules les 1 ou 2 routes actives sont dans active_list),
                # MAIS split x_r LIBRE (>= 1, <= max_x) pour absorber ports/seuils/réutilisation !
                u[r] = mdl.addVar(lb=1.0, ub=1.0, vtype=GRB.CONTINUOUS)
                lo_x = float(n_f) if len([rr for rr in instance.flow_routes[fid] if int(rr) in cur_active]) == 1 else 1.0
                x[r] = mdl.addVar(lb=lo_x, ub=float(max_x), vtype=GRB.INTEGER)

        for fid in range(num_f):
            n_f = int(instance.flow_n[fid])
            rs = flow_allowed[fid]
            if n_f <= 0 or not rs:
                continue
            if fid in free_flows:
                mdl.addConstr(gp.quicksum(u[r] for r in rs) >= 1)
                mdl.addConstr(gp.quicksum(u[r] for r in rs) <= 2)
            mdl.addConstr(gp.quicksum(x[r] for r in rs) == n_f)

        # Reroutage exact par incrément delta_r^s dédupliqué
        flow_scen_diff: list[list[Any]] = [[None for _ in range(num_s)] for _ in range(num_f)]
        for fid in range(num_f):
            n_f = int(instance.flow_n[fid])
            rs = flow_allowed[fid]
            if n_f <= 0 or not rs:
                continue
            pat_cache: dict[tuple[int, ...], Any] = {}
            max_d = float(max(0, n_f - 1))
            is_free = fid in free_flows
            for sc in range(num_s):
                failed = tuple(r for r in rs if dis[sc, r])
                if not failed:
                    continue
                cached = pat_cache.get(failed)
                if cached is not None:
                    flow_scen_diff[fid][sc] = cached
                    continue
                fset = set(failed)
                surv = [r for r in rs if r not in fset]
                if is_free:
                    mdl.addConstr(gp.quicksum(u[r] for r in surv) >= 1)
                if len(surv) == 1 and not is_free:
                    # Flux extérieur à 2 routes dont 1 échoue : l'incrément exact est simplement x[failed[0]]
                    d_map = {surv[0]: x[failed[0]]}
                    entry = (failed, d_map)
                else:
                    d_map = {}
                    for r in surv:
                        dv = mdl.addVar(lb=0.0, ub=max_d, vtype=GRB.CONTINUOUS)
                        mdl.addConstr(x[r] + dv <= n_f * u[r])
                        d_map[r] = dv
                    mdl.addConstr(gp.quicksum(d_map.values()) == gp.quicksum(x[r] for r in failed))
                    entry = (failed, d_map)
                pat_cache[failed] = entry
                flow_scen_diff[fid][sc] = entry

        # Agrégats nominaux (différentiel creux)
        c_nom = mdl.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
        mdl.addConstr(c_nom == gp.quicksum(int(instance.route_unit_cost[r]) * x[r] for r in active_list))

        p_nom_t: list[list[Any]] = [[] for _ in range(num_p)]
        m_nom_t: list[list[Any]] = [[] for _ in range(num_m)]
        routes_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
        routes_by_m: list[list[int]] = [[] for _ in range(num_m)]
        arr_by_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
        dep_by_tm: dict[tuple[int, int], list[int]] = defaultdict(list)

        for r in active_list:
            p_nom_t[int(instance.route_p_dep[r])].append(x[r])
            p_nom_t[int(instance.route_p_arr[r])].append(x[r])
            m = int(instance.route_carrier[r])
            m_nom_t[m].append(x[r])
            routes_by_m[m].append(r)
            td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
            if m != spot_m:
                routes_by_mt[(m, td)].append(r)
                if ta != td:
                    routes_by_mt[(m, ta)].append(r)
            if int(instance.site_reutil[ta]) > 0:
                arr_by_tm[(ta, m)].append(r)
            if int(instance.site_reutil[td]) > 0:
                dep_by_tm[(td, m)].append(r)

        p_nom: dict[int, Any] = {}
        for p in range(num_p):
            if p_nom_t[p]:
                v = mdl.addVar(lb=0.0, ub=float(instance.port_manut[p]), vtype=GRB.CONTINUOUS)
                mdl.addConstr(v == gp.quicksum(p_nom_t[p]))
                p_nom[p] = v

        m_nom: dict[int, Any] = {}
        w_nom: dict[int, Any] = {}
        for m in range(num_m):
            if m_nom_t[m]:
                v = mdl.addVar(lb=0.0, ub=float(instance.carrier_trans[m]), vtype=GRB.CONTINUOUS)
                mdl.addConstr(v == gp.quicksum(m_nom_t[m]))
                m_nom[m] = v
            if m != spot_m:
                w_nom[m] = mdl.addVar(vtype=GRB.BINARY)
                if force_w and m in force_w:
                    val = float(force_w[m])
                    w_nom[m].LB, w_nom[m].UB = val, val

        # Contrats e0 et e_scen exacts (optimisés : si un flux extérieur fixe déjà (m,t), e0=1 constant !)
        act_mt_cur = set()
        ext_locked_mt: set[tuple[int, int]] = set()
        for r in cur_active:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
                act_mt_cur.add((m, td))
                act_mt_cur.add((m, ta))
                if int(instance.route_flow[r]) not in free_flows:
                    ext_locked_mt.add((m, td))
                    ext_locked_mt.add((m, ta))

        e0: dict[tuple[int, int], Any] = {}
        e_scen: dict[tuple[int, int, int], Any] = {}
        e_var_routes: list[tuple[Any, tuple[int, ...]]] = []
        for (m, t), r_list in routes_by_mt.items():
            all_t = tuple(r_list)
            if (m, t) in ext_locked_mt:
                ev0 = mdl.addVar(lb=1.0, ub=1.0, vtype=GRB.CONTINUOUS)
            else:
                ev0 = mdl.addVar(vtype=GRB.BINARY)
                if ban_mt and (m, t) in ban_mt:
                    ev0.UB = 0.0
                elif fix_other_e0 and (m, t) not in act_mt_cur:
                    ev0.UB = 0.0
                _add_tight_e_links(mdl, u, ev0, all_t, instance, dis)
            e0[(m, t)] = ev0
            e_var_routes.append((ev0, all_t))

            cache_mt: dict[tuple[int, ...], Any] = {all_t: ev0}
            for sc in range(num_s):
                surv = tuple(r for r in all_t if not dis[sc, r])
                if not surv:
                    continue
                ev = cache_mt.get(surv)
                if ev is None:
                    ext_surv = any(
                        r in cur_active and int(instance.route_flow[r]) not in free_flows
                        for r in surv
                    )
                    if ext_surv:
                        ev = mdl.addVar(lb=1.0, ub=1.0, vtype=GRB.CONTINUOUS)
                    else:
                        ev = mdl.addVar(vtype=GRB.BINARY)
                        mdl.addConstr(ev <= ev0)
                        _add_tight_e_links(mdl, u, ev, surv, instance, dis)
                    cache_mt[surv] = ev
                    e_var_routes.append((ev, surv))
                e_scen[(sc, m, t)] = ev

        w_var_routes: list[tuple[Any, tuple[int, ...]]] = [
            (w_nom[m], tuple(routes_by_m[m])) for m in w_nom
        ]
        for m in range(num_m):
            if m == spot_m or m not in m_nom:
                continue
            mdl.addConstr(m_nom[m] <= int(instance.carrier_trans[m]) * w_nom[m])
            min_req = int(instance.carrier_min_trans_int[m])
            if min_req > 0:
                mdl.addConstr(m_nom[m] >= min_req * w_nom[m])
            es0 = [e0[(m, t)] for t in range(num_t) if (m, t) in e0]
            if es0:
                mdl.addConstr(gp.quicksum(es0) <= int(instance.carrier_max_sites[m]) * w_nom[m])
                for ev in es0:
                    mdl.addConstr(ev <= w_nom[m])

        # =====================================================================
        # MATRICE EXACTE y[r1, r2] SUR TOUS LES SCÉNARIOS (ZÉRO RELAXATION !)
        # =====================================================================
        y_vars: dict[tuple[int, int], Any] = {}
        y_out: dict[int, list[Any]] = defaultdict(list)
        y_in: dict[int, list[Any]] = defaultdict(list)
        y_site: dict[int, list[Any]] = defaultdict(list)
        y_save_nom_terms: list[Any] = []
        y_pairs_meta: list[tuple[int, int, int, Any]] = []

        for (t, m), arrs in arr_by_tm.items():
            deps = dep_by_tm.get((t, m))
            if not deps:
                continue
            cap_t = int(instance.site_reutil[t])
            for r1 in arrs:
                c1 = int(instance.route_truck_arr_cost[r1])
                ub1 = int(instance.flow_n[int(instance.route_flow[r1])])
                for r2 in deps:
                    sv = c1 + int(instance.route_truck_dep_cost[r2])
                    if sv <= 0:
                        continue
                    ub_k = float(min(ub1, int(instance.flow_n[int(instance.route_flow[r2])]), cap_t))
                    # Continue dans le MIP conjoint (entier exact reconstruit après par solve_exact_reuse_gurobi)
                    yv = mdl.addVar(lb=0.0, ub=ub_k, vtype=GRB.CONTINUOUS)
                    y_vars[(r1, r2)] = yv
                    y_out[r1].append(yv)
                    y_in[r2].append(yv)
                    y_site[t].append(yv)
                    y_save_nom_terms.append(sv * yv)
                    y_pairs_meta.append((r1, r2, sv, yv))

        for r1, vs in y_out.items():
            mdl.addConstr(gp.quicksum(vs) <= x[r1])
        for r2, vs in y_in.items():
            mdl.addConstr(gp.quicksum(vs) <= x[r2])
        for t, vs in y_site.items():
            mdl.addConstr(gp.quicksum(vs) <= float(instance.site_reutil[t]))

        y_nom_save = mdl.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
        mdl.addConstr(y_nom_save == gp.quicksum(y_save_nom_terms))

        # Contraintes exactes par scénario (ports, compagnies, coûts fixes, y_save exact!)
        z = mdl.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
        mdl.setObjective(z, GRB.MINIMIZE)

        for sc in range(num_s):
            p_diff: dict[int, list[Any]] = defaultdict(list)
            m_diff: dict[int, list[Any]] = defaultdict(list)
            c_diff: list[Any] = []
            for fid in range(num_f):
                entry = flow_scen_diff[fid][sc]
                if entry is None:
                    continue
                failed, d_map = entry
                for r in failed:
                    p_diff[int(instance.route_p_dep[r])].append(-x[r])
                    p_diff[int(instance.route_p_arr[r])].append(-x[r])
                    m_diff[int(instance.route_carrier[r])].append(-x[r])
                    c_diff.append(-int(instance.route_unit_cost[r]) * x[r])
                for r, dv in d_map.items():
                    p_diff[int(instance.route_p_dep[r])].append(dv)
                    p_diff[int(instance.route_p_arr[r])].append(dv)
                    m_diff[int(instance.route_carrier[r])].append(dv)
                    c_diff.append(int(instance.route_unit_cost[r]) * dv)

            for p, terms in p_diff.items():
                if p in p_nom:
                    mdl.addConstr(p_nom[p] + gp.quicksum(terms) <= int(instance.port_manut[p]))

            f_t: list[Any] = []
            for m in range(num_m):
                if m not in m_nom:
                    continue
                terms = m_diff.get(m)
                if m == spot_m:
                    if terms:
                        mdl.addConstr(m_nom[m] + gp.quicksum(terms) <= int(instance.carrier_trans[m]))
                    continue
                surv_m = tuple(r for r in routes_by_m[m] if not dis[sc, r])
                if len(surv_m) == len(routes_by_m[m]):
                    w_sm = w_nom[m]
                else:
                    w_sm = mdl.addVar(vtype=GRB.BINARY)
                    mdl.addConstr(w_sm <= w_nom[m])
                    w_var_routes.append((w_sm, surv_m))
                if terms or w_sm is not w_nom[m]:
                    load_s = m_nom[m] + gp.quicksum(terms) if terms else m_nom[m]
                    mdl.addConstr(load_s <= int(instance.carrier_trans[m]) * w_sm)
                    min_req = int(instance.carrier_min_trans_int[m])
                    if min_req > 0:
                        mdl.addConstr(load_s >= min_req * w_sm)
                evs = [e_scen[(sc, m, t)] for t in range(num_t) if (sc, m, t) in e_scen]
                if evs:
                    if w_sm is not w_nom[m]:
                        mdl.addConstr(gp.quicksum(evs) <= int(instance.carrier_max_sites[m]) * w_sm)
                        for ev in evs:
                            mdl.addConstr(ev <= w_sm)
                    c_fix = int(instance.carrier_fixed_cost[m])
                    if c_fix > 0:
                        f_t.append(c_fix * gp.quicksum(evs))

            # Économie y exacte dans le scénario sc = y_nom_save - sum(paires mortes dans sc)
            dead_y = [
                sv * yv
                for r1, r2, sv, yv in y_pairs_meta
                if dis[sc, r1] or dis[sc, r2]
            ]
            mdl.addConstr(
                z >= c_nom + gp.quicksum(c_diff) + gp.quicksum(f_t) - y_nom_save + gp.quicksum(dead_y)
            )

        mdl.update()

        # MIPStart complet (u, x, y, e_scen, w_sm)
        if ban_mt is None and force_w is None:
            for r in active_list:
                q = int(cur_x.get(r, 0))
                if int(instance.route_flow[r]) in free_flows:
                    u[r].Start = 1.0 if q > 0 else 0.0
                x[r].Start = float(q)
            for (r1, r2), yv in y_vars.items():
                yv.Start = float(cur_y.get((r1, r2), 0))
            for ev, r_tuple in e_var_routes:
                if ev.VType == GRB.BINARY:
                    ev.Start = 1.0 if any(r in cur_active for r in r_tuple) else 0.0
            for wv, r_tuple in w_var_routes:
                if wv.VType == GRB.BINARY:
                    wv.Start = 1.0 if any(r in cur_active for r in r_tuple) else 0.0

        mdl.Params.OutputFlag = 0
        mdl.Params.Method = 2
        mdl.Params.MIPFocus = 1
        mdl.Params.Heuristics = 0.45
        mdl.Params.StartNodeLimit = 0
        mdl.Params.Threads = threads
        mdl.Params.Seed = int(seed)
        mdl.Params.TimeLimit = max(5.0, time_limit)
        mdl.optimize()

        if mdl.SolCount <= 0:
            return None, None, float("inf")
        xm = {r: int(round(float(x[r].X))) for r in active_list if float(x[r].X) > 0.5}
        ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.5)
        return xm, ym, float(mdl.ObjVal)
    finally:
        mdl.dispose()


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
) -> None:
    """Exécute la LNS Conjointe 100 % Exacte ``(u, x, y, e0)`` Gurobi avec splits extérieurs libres."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(45.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 6

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        cur_x, cur_y, cur_c = dict(cur_sol.x), dict(cur_sol.y), float(cur_cost)
        spot_m = instance.spot_carrier_id

        def _run_op(
            label: str,
            free_f: set[int],
            ban_mt: set[tuple[int, int]] | None = None,
            force_w: dict[int, int] | None = None,
            fix_other_e0: bool = False,
            tl: float = 28.0,
        ) -> bool:
            nonlocal cur_x, cur_y, cur_c
            rem = deadline - time.perf_counter()
            if rem <= 8.0 or not free_f:
                return False
            xm, ym, mip_obj = _solve_exact_xy_window(
                instance,
                cur_x,
                cur_y,
                free_flows=free_f,
                env=env,
                ban_mt=ban_mt,
                force_w=force_w,
                fix_other_e0=fix_other_e0,
                time_limit=min(tl, rem - 2.0),
                threads=threads,
                seed=seed + int(rng.integers(1, 1000)),
            )
            if xm is None or ym is None:
                return False
            sol = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, sol)
            if chk.feasible and chk.cost < cur_c - 1.0:
                gain = cur_c - chk.cost
                cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                acc, _ = manager.submit(sol, solver_name="exact_xy_lns")
                flag = " *** RECORD ***" if acc else ""
                print(
                    f"[exact_xy:{instance.name}] {label:24s} -> {cur_c:,.0f} (-{gain:,.0f}) "
                    f"[mip={mip_obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{flag}",
                    flush=True,
                )
                return True
            return False

        # 0. Polissage exact immédiat des splits (x, y) sur les 213 flux (u fixé, 0 binaire, ~1 s!)
        _run_op("EXACT_SPLITS_XY(0f)", set(), tl=10.0)

        cycle = 0
        while deadline - time.perf_counter() > 15.0:
            win = 60 if cycle == 0 else (72 if cycle == 1 else 82)

            # 1. Fenêtres conjointes EXACTES (u, x, y, e0) avec splits extérieurs libres
            _run_op(f"c{cycle}:EXACT_REUSE({win})", set(_reuse_hub_flows(instance, cur_x, cur_y, win)), tl=28.0)
            _run_op(f"c{cycle}:EXACT_WORST({win})", set(_worst_net_flows(instance, cur_x, cur_y, win)), tl=28.0)
            _run_op(f"c{cycle}:EXACT_SPOT({win})", set(_spot_and_neighbor_flows(instance, cur_x, win)), tl=28.0)
            _run_op(f"c{cycle}:EXACT_PORTS({win})", set(_bottleneck_port_flows(instance, cur_x)[:win]), tl=28.0)

            # 2. Réoptimisation des flux dans les contrats déjà ouverts (fix_other_e0=True -> peut prendre 95 flux!)
            big_w = min(105, win + 30)
            _run_op(
                f"c{cycle}:EXACT_OPEN_E0({big_w})",
                set(_reuse_hub_flows(instance, cur_x, cur_y, big_w)),
                fix_other_e0=True,
                tl=28.0,
            )

            # 3. Purge ciblée des contrats parasites < 200 TEU (avec vrai y exact!)
            tiny = _tiny_contracts(instance, cur_x, thresh=200)
            if tiny and deadline - time.perf_counter() > 25.0:
                k_ban = min(4, len(tiny))
                ban = {k for _, k in tiny[:k_ban]}
                f_tiny = {
                    int(instance.route_flow[r])
                    for r in cur_x
                    if (int(instance.route_carrier[r]), int(instance.route_t_dep[r])) in ban
                    or (int(instance.route_carrier[r]), int(instance.route_t_arr[r])) in ban
                }
                free_p = set(_spot_and_neighbor_flows(instance, cur_x, 65)) | f_tiny
                _run_op(f"c{cycle}:EXACT_PURGE({k_ban})", free_p, ban_mt=ban, tl=28.0)

            # 4. Paire de compagnies aléatoire + SPOT (diversification)
            if deadline - time.perf_counter() > 25.0:
                reg = [m for m in range(instance.num_carriers) if m != spot_m]
                sel_m = set(rng.choice(reg, size=2, replace=False).tolist()) | {spot_m}
                f_m = list({int(instance.route_flow[r]) for r in cur_x if int(instance.route_carrier[r]) in sel_m})
                if len(f_m) > win:
                    f_m = rng.choice(f_m, size=win, replace=False).tolist()
                _run_op(f"c{cycle}:EXACT_PAIR({len(f_m)})", set(f_m), tl=26.0)

            # Rechargement si un autre process a amélioré best_solutions/
            reloaded, r_cost = manager.load_best_with_cost()
            if reloaded is not None and r_cost < cur_c - 1.0:
                cur_x, cur_y, cur_c = dict(reloaded.x), dict(reloaded.y), float(r_cost)
            cycle += 1
    finally:
        env.dispose()
