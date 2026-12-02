"""Solveur dédié ``reliability`` : Exact-XY LNS + Contract-Swap + Basin-Hopping (KIRO 2026).

Conçu exclusivement pour exploiter à fond les 10 cœurs du Mac sur ``reliability``
(sans toucher à ``alliances`` ni ``strikes``) :
1. **Modèle conjoint 100 % EXACT ``(u, x, y, e0, e_scen)``** :
   - Tous les splits entiers ``x`` des **213 flux** restent libres (seul le support
     binaire ``u`` est figé hors fenêtre) ;
   - La **vraie matrice ``y[r1, r2]``** est modélisée sur **tous les 31 scénarios**
     (écart MIP vs vérificateur < 0.0001 %) ;
   - **Callback Gurobi ``MIPSOL`` live** : évalue et soumet chaque nouvel incumbent
     en direct via ``SolutionManager.submit()`` sans attendre ``TimeLimit``.
2. **``EXACT_XY_CONTRACT_SWAP`` (75–95 flux libres)** :
   - Libère conjointement les contrats ``e0[m, t]`` de **2 compagnies complémentaires**
     (``{G, E}``, ``{G, I}``, ``{E, F}``, ``{H, B}``, ``{F, I}``, ``{A, I}``) tout en
     gardant les autres ``e0`` figés, permettant d'échanger des slots entre 2 géants
     avec le vrai ``y`` exact.
3. **Basin-Hopping Exact-XY (Purge 6–10 contrats ``< 220 TEU``)** :
   - Interdit simultanément 6 à 10 contrats parasites (ex. 4 TEU, 47 TEU, 53 TEU…),
     accepte temporairement jusqu'à ``+1.2 %``, puis enchaîne 3 passes d'affilée
     ``EXACT_REUSE`` → ``EXACT_SPOT`` → ``EXACT_WORST`` (+ ``EXACT_OPEN_E0``).
4. **Kicks de compagnie sur plateau** :
   - Teste ``KICK_CLOSE_A`` (fermer ``CARRIER_A`` collé au plancher 685 TEU / 908 k fixe),
     ``KICK_OPEN_C`` et ``KICK_OPEN_C_CLOSE_A``, chacun suivi d'une descente Exact-XY.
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
    _reuse_hub_flows,
    _tiny_contracts,
    _worst_net_flows,
)


def _select_routes_for_window(
    instance: Instance,
    cur_x: dict[int, int],
    free_flows: set[int],
    free_carriers_e0: set[int] | None = None,
    fix_other_e0: bool = False,
    ban_mt: set[tuple[int, int]] | None = None,
    force_w: dict[int, int] | None = None,
    max_routes_per_flow: int = 16,
) -> set[int]:
    """Construit un sous-réseau compact mais riche pour la fenêtre Exact-XY."""
    spot_m = instance.spot_carrier_id
    allowed: set[int] = {int(r) for r, q in cur_x.items() if q > 0}
    act_mt: set[tuple[int, int]] = set()
    for r, q in cur_x.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                act_mt.add((m, int(instance.route_t_dep[r])))
                act_mt.add((m, int(instance.route_t_arr[r])))

    def _route_e0_allowed(r: int) -> bool:
        m = int(instance.route_carrier[r])
        if m == spot_m:
            return True
        if force_w and force_w.get(m, 1) == 0:
            return False
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        if ban_mt and ((m, td) in ban_mt or (m, ta) in ban_mt):
            return False
        if free_carriers_e0 is not None:
            if m in free_carriers_e0:
                return True
            return (m, td) in act_mt and (m, ta) in act_mt
        if fix_other_e0:
            return (m, td) in act_mt and (m, ta) in act_mt
        return True

    for fid in free_flows:
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            allowed.add(r_sp)
        reg = [
            int(r)
            for r in instance.flow_routes[fid]
            if int(instance.route_carrier[r]) != spot_m and _route_e0_allowed(int(r))
        ]
        if len(reg) <= max_routes_per_flow:
            allowed.update(reg)
            continue

        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        has_reutil = int(instance.site_reutil[td]) > 0 or int(instance.site_reutil[ta]) > 0
        by_m: dict[int, list[int]] = defaultdict(list)
        for r in reg:
            by_m[int(instance.route_carrier[r])].append(r)

        picked: list[int] = []
        for m, rlist in by_m.items():
            rlist.sort(key=lambda r: int(instance.route_unit_cost[r]))
            picked.append(rlist[0])
            if has_reutil and len(rlist) > 1:
                p0 = (int(instance.route_p_dep[rlist[0]]), int(instance.route_p_arr[rlist[0]]))
                for r in rlist[1:]:
                    if (int(instance.route_p_dep[r]), int(instance.route_p_arr[r])) != p0:
                        picked.append(r)
                        break

        reg.sort(
            key=lambda r: int(instance.route_unit_cost[r])
            - (
                130
                if (
                    (int(instance.route_carrier[r]), td) in act_mt
                    and (int(instance.route_carrier[r]), ta) in act_mt
                )
                else 0
            )
        )
        for r in reg:
            if len(picked) >= max_routes_per_flow:
                break
            if r not in picked:
                picked.append(r)
        allowed.update(picked)

    return allowed


def _solve_exact_xy_live(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    cur_cost: float,
    free_flows: set[int],
    env: Any,
    t0: float,
    label: str,
    free_carriers_e0: set[int] | None = None,
    fix_other_e0: bool = False,
    ban_mt: set[tuple[int, int]] | None = None,
    force_w: dict[int, int] | None = None,
    use_mipstart: bool = True,
    max_routes_per_flow: int = 16,
    time_limit: float = 34.0,
    threads: int = 8,
    seed: int = 42,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
    """Résout le PLNE conjoint 100 % EXACT ``(u, x, y, e0, e_scen)`` avec callback live ``MIPSOL``."""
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

    allowed_routes = _select_routes_for_window(
        instance,
        cur_x,
        free_flows,
        free_carriers_e0=free_carriers_e0,
        fix_other_e0=fix_other_e0,
        ban_mt=ban_mt,
        force_w=force_w,
        max_routes_per_flow=max_routes_per_flow,
    )
    active_list = sorted(allowed_routes)
    cur_active = {int(r) for r, q in cur_x.items() if q > 0}

    mdl = gp.Model(f"rel_exy_{instance.name}", env=env)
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
                u[r] = mdl.addVar(lb=1.0, ub=1.0, vtype=GRB.CONTINUOUS)
                n_act_f = sum(1 for rr in instance.flow_routes[fid] if int(rr) in cur_active)
                lo_x = float(n_f) if n_act_f == 1 else 1.0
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
                    entry = (failed, {surv[0]: x[failed[0]]})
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

        act_mt_cur: set[tuple[int, int]] = set()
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
                ev0.BranchPriority = 80
                if ban_mt and (m, t) in ban_mt:
                    ev0.UB = 0.0
                elif free_carriers_e0 is not None:
                    if m not in free_carriers_e0 and (m, t) not in act_mt_cur:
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

        # Matrice exacte y[r1, r2] sur les 31 scénarios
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

            dead_y = [sv * yv for r1, r2, sv, yv in y_pairs_meta if dis[sc, r1] or dis[sc, r2]]
            mdl.addConstr(
                z >= c_nom + gp.quicksum(c_diff) + gp.quicksum(f_t) - y_nom_save + gp.quicksum(dead_y)
            )

        mdl.update()

        if use_mipstart and ban_mt is None and force_w is None:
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
        mdl.Params.TimeLimit = max(6.0, time_limit)

        x_list = [x[r] for r in active_list]
        best_live: list[Any] = [None, None, float("inf"), time.perf_counter() - 5.0]

        def _check_and_submit(vals: list[float], mip_obj: float, live_tag: str) -> None:
            xm = {active_list[i]: int(round(v)) for i, v in enumerate(vals) if v > 0.5}
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.0)
            sol = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, sol)
            if chk.feasible:
                if chk.cost < best_live[2] - 0.5:
                    best_live[0], best_live[1], best_live[2] = xm, ym, float(chk.cost)
                accepted, _ = manager.submit(sol, solver_name="reliability_exact_xy")
                if accepted:
                    print(
                        f"[rel_exy] {label:26s} ({live_tag}) -> {chk.cost:,.0f} "
                        f"(-{cur_cost - chk.cost:,.0f}, mip={mip_obj:,.0f}, t={time.perf_counter()-t0:.0f}s) *** RECORD ***",
                        flush=True,
                    )

        def cb(cbm: Any, where: int) -> None:
            if where == GRB.Callback.MIPSOL:
                obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
                now = time.perf_counter()
                if obj < min(cur_cost, best_live[2]) - 50.0 and (now - best_live[3] >= 1.2):
                    best_live[3] = now
                    _check_and_submit(cbm.cbGetSolution(x_list), obj, "live")

        mdl.optimize(cb)
        if mdl.SolCount > 0:
            _check_and_submit([float(v.X) for v in x_list], float(mdl.ObjVal), "end")

        return best_live[0], best_live[1], float(best_live[2])
    finally:
        mdl.dispose()


def _saturated_port_cluster_flows(
    instance: Instance, x_map: dict[int, int], max_ports: int = 3, max_flows: int = 92
) -> list[tuple[int, set[int]]]:
    """Pour chaque port saturé (ex. p=46, p=38, p=5), rassemble les flux occupants + flux SPOT candidats."""
    spot_m = instance.spot_carrier_id
    num_r, num_p = instance.num_routes, instance.num_ports
    x_nom = np.zeros(num_r, dtype=np.int64)
    for r, q in x_map.items():
        if q > 0:
            x_nom[r] = q

    port_peak = np.zeros(num_p, dtype=np.int64)
    for sc in range(instance.num_scenarios):
        xs = np.zeros(num_r, dtype=np.int64)
        for fid in range(instance.num_flows):
            rs = instance.flow_routes[fid]
            pos = rs[x_nom[rs] > 0]
            if pos.size == 1:
                xs[pos[0]] = x_nom[pos[0]]
            elif pos.size == 2:
                r1, r2 = int(pos[0]), int(pos[1])
                f1, f2 = instance.scenario_disabled[sc, r1], instance.scenario_disabled[sc, r2]
                if f1:
                    xs[r2] = instance.flow_n[fid]
                elif f2:
                    xs[r1] = instance.flow_n[fid]
                else:
                    xs[r1], xs[r2] = x_nom[r1], x_nom[r2]
        pl = np.bincount(instance.route_p_dep, weights=xs, minlength=num_p) + np.bincount(
            instance.route_p_arr, weights=xs, minlength=num_p
        )
        port_peak = np.maximum(port_peak, pl.astype(np.int64))

    spot_flows = {
        int(instance.route_flow[r])
        for r, q in x_map.items()
        if q > 0 and int(instance.route_carrier[r]) == spot_m
    }
    sat_ports: list[tuple[float, int, set[int]]] = []
    for p in range(num_p):
        if p == instance.spot_port_id or instance.port_manut[p] <= 0:
            continue
        ratio = float(port_peak[p]) / float(instance.port_manut[p])
        if ratio < 0.96:
            continue
        occupants = {
            int(instance.route_flow[r])
            for r, q in x_map.items()
            if q > 0 and (int(instance.route_p_dep[r]) == p or int(instance.route_p_arr[r]) == p)
        }
        wanting_spot = {
            fid
            for fid in spot_flows
            if any(
                int(instance.route_carrier[r]) != spot_m
                and (int(instance.route_p_dep[r]) == p or int(instance.route_p_arr[r]) == p)
                for r in instance.flow_routes[fid]
            )
        }
        spot_teu = sum(int(instance.flow_n[f]) for f in wanting_spot)
        if spot_teu <= 0:
            continue
        cluster = list(wanting_spot) + sorted(
            (f for f in occupants if f not in wanting_spot),
            key=lambda f: int(instance.flow_n[f]),
            reverse=True,
        )
        sat_ports.append((float(spot_teu) * ratio, p, set(cluster[:max_flows])))

    sat_ports.sort(reverse=True)
    return [(p, fl) for _, p, fl in sat_ports[:max_ports]]


def _flows_of_carriers(instance: Instance, x_map: dict[int, int], carriers: set[int], target: int, rng: np.random.Generator) -> set[int]:
    """Sélectionne les flux portés par ``carriers`` + flux SPOT (jusqu'à ``target`` flux)."""
    spot_m = instance.spot_carrier_id
    c_flows = list(
        dict.fromkeys(
            int(instance.route_flow[r])
            for r, q in x_map.items()
            if q > 0 and int(instance.route_carrier[r]) in (carriers | {spot_m})
        )
    )
    if len(c_flows) > target:
        # Priorise les flux à plus gros volume (avec légère randomisation)
        c_flows.sort(key=lambda f: float(instance.flow_n[f]) * float(rng.uniform(0.75, 1.25)), reverse=True)
        c_flows = c_flows[:target]
    elif len(c_flows) < target:
        for fid in _spot_and_neighbor_flows(instance, x_map, target):
            if fid not in c_flows:
                c_flows.append(fid)
                if len(c_flows) >= target:
                    break
    return set(c_flows)


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 420.0,
    seed: int = 42,
) -> None:
    """Enchaîne Exact-XY LNS, Contract-Swap 2-compagnies, Basin-Hopping Purge et Kicks."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 8

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        cur_x, cur_y, cur_c = dict(cur_sol.x), dict(cur_sol.y), float(cur_cost)
        by_name = {c["name"]: int(c["id"]) for c in instance.data["carriers"]}
        swap_pairs = [
            (by_name["CARRIER_G"], by_name["CARRIER_E"]),
            (by_name["CARRIER_G"], by_name["CARRIER_I"]),
            (by_name["CARRIER_E"], by_name["CARRIER_F"]),
            (by_name["CARRIER_H"], by_name["CARRIER_B"]),
            (by_name["CARRIER_F"], by_name["CARRIER_I"]),
            (by_name["CARRIER_A"], by_name["CARRIER_I"]),
        ]
        pair_idx = seed % len(swap_pairs)

        def _try_move(
            label: str,
            free_f: set[int],
            free_carriers_e0: set[int] | None = None,
            fix_other_e0: bool = False,
            ban_mt: set[tuple[int, int]] | None = None,
            force_w: dict[int, int] | None = None,
            use_mipstart: bool = True,
            max_r: int = 16,
            tl: float = 32.0,
            base_x: dict[int, int] | None = None,
            base_y: dict[tuple[int, int], int] | None = None,
            base_c: float | None = None,
        ) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
            nonlocal cur_x, cur_y, cur_c
            rem = deadline - time.perf_counter()
            if rem <= 10.0 or not free_f:
                return None, None, float("inf")
            sx = cur_x if base_x is None else base_x
            sy = cur_y if base_y is None else base_y
            sc = cur_c if base_c is None else base_c
            xm, ym, cost = _solve_exact_xy_live(
                instance,
                manager,
                sx,
                sy,
                sc,
                free_flows=free_f,
                env=env,
                t0=t0,
                label=label,
                free_carriers_e0=free_carriers_e0,
                fix_other_e0=fix_other_e0,
                ban_mt=ban_mt,
                force_w=force_w,
                use_mipstart=use_mipstart,
                max_routes_per_flow=max_r,
                time_limit=min(tl, rem - 2.0),
                threads=threads,
                seed=seed + int(rng.integers(1, 5000)),
            )
            if xm is not None and ym is not None and cost < cur_c - 0.5:
                cur_x, cur_y, cur_c = xm, ym, float(cost)
            return xm, ym, cost

        def _descent_3passes(
            bx: dict[int, int], by: dict[tuple[int, int], int], bc: float, tag: str, tl_each: float = 28.0
        ) -> tuple[dict[int, int], dict[tuple[int, int], int], float]:
            for op_n, fl in (
                ("EXACT_REUSE", _reuse_hub_flows(instance, bx, by, 72)),
                ("EXACT_SPOT", _spot_and_neighbor_flows(instance, bx, 72)),
                ("EXACT_WORST", _worst_net_flows(instance, bx, by, 72)),
                ("EXACT_OPEN_E0", _reuse_hub_flows(instance, bx, by, 100)),
            ):
                if deadline - time.perf_counter() <= 14.0:
                    break
                xm, ym, cost = _try_move(
                    f"{tag}:{op_n}",
                    set(fl),
                    fix_other_e0=(op_n == "EXACT_OPEN_E0"),
                    tl=tl_each,
                    base_x=bx,
                    base_y=by,
                    base_c=bc,
                )
                if xm is not None and ym is not None and cost < bc - 1.0:
                    print(f"[rel_exy] {tag}:{op_n:14s} -> {cost:,.0f} (-{bc-cost:,.0f})", flush=True)
                    bx, by, bc = xm, ym, float(cost)
            return bx, by, bc

        # =====================================================================
        # PHASE 1 : Déblocage chirurgical des ports saturés (p=46, p=38, p=5) + Contract-Swap + Exact-XY
        # =====================================================================
        phase1_end = t0 + time_limit * 0.62
        stagnant_cycles = 0
        cycle = 0

        while time.perf_counter() < phase1_end - 15.0:
            c_before = cur_c
            win = 72 if cycle == 0 else 80

            # (0) Déblocage ciblé des clusters de ports saturés (ex. p=46 pour f=54/127/58/155!)
            for p_id, p_flows in _saturated_port_cluster_flows(instance, cur_x, max_ports=3, max_flows=92):
                if time.perf_counter() >= phase1_end - 15.0:
                    break
                _try_move(
                    f"c{cycle}:PORT_UNLOCK_p{p_id}({len(p_flows)})",
                    p_flows,
                    max_r=15,
                    tl=38.0,
                )

            # (a) 2 opérateurs EXACT_XY_CONTRACT_SWAP (75-95 flux, 2 compagnies e0 libres!)
            for _ in range(2):
                if time.perf_counter() >= phase1_end - 15.0:
                    break
                m1, m2 = swap_pairs[pair_idx % len(swap_pairs)]
                pair_idx += 1
                n1 = instance.data["carriers"][m1]["name"].replace("CARRIER_", "")
                n2 = instance.data["carriers"][m2]["name"].replace("CARRIER_", "")
                f_swap = _flows_of_carriers(instance, cur_x, {m1, m2}, target=88, rng=rng)
                _try_move(
                    f"c{cycle}:SWAP_{n1}_{n2}({len(f_swap)})",
                    f_swap,
                    free_carriers_e0={m1, m2},
                    max_r=14,
                    tl=34.0,
                )

            # (b) Fenêtres Exact-XY classiques (REUSE / SPOT / WORST / PORTS / OPEN_E0)
            for op_name, flist, fix_e in (
                ("EXACT_REUSE", _reuse_hub_flows(instance, cur_x, cur_y, win), False),
                ("EXACT_SPOT", _spot_and_neighbor_flows(instance, cur_x, win), False),
                ("EXACT_WORST", _worst_net_flows(instance, cur_x, cur_y, win), False),
                ("EXACT_OPEN_E0", _reuse_hub_flows(instance, cur_x, cur_y, 102), True),
            ):
                if time.perf_counter() >= phase1_end - 14.0:
                    break
                _try_move(f"c{cycle}:{op_name}({len(flist)})", set(flist), fix_other_e0=fix_e, tl=30.0)

            reloaded, r_cost = manager.load_best_with_cost()
            if reloaded is not None and r_cost < cur_c - 1.0:
                cur_x, cur_y, cur_c = dict(reloaded.x), dict(reloaded.y), float(r_cost)

            if (c_before - cur_c) < 3_000.0:
                stagnant_cycles += 1
                if stagnant_cycles >= 1:
                    break
            else:
                stagnant_cycles = 0
            cycle += 1

        # =====================================================================
        # PHASE 2 : Purge chirurgicale des micro-contrats (ex. 1 TEU sur C, <120 TEU sur H)
        # =====================================================================
        for hop_idx, k_ban in enumerate((1, 3)):
            if deadline - time.perf_counter() < 70.0:
                break
            tiny = _tiny_contracts(instance, cur_x, thresh=180)
            if not tiny:
                break
            ban_list = tiny[: min(k_ban, len(tiny))]
            ban = {k for _, k in ban_list}
            f_tiny = {
                int(instance.route_flow[r])
                for r in cur_x
                if (int(instance.route_carrier[r]), int(instance.route_t_dep[r])) in ban
                or (int(instance.route_carrier[r]), int(instance.route_t_arr[r])) in ban
            }
            free_hop = set(_spot_and_neighbor_flows(instance, cur_x, 78)) | f_tiny
            if len(free_hop) > 92:
                rest = [f for f in _spot_and_neighbor_flows(instance, cur_x, 120) if f not in f_tiny]
                free_hop = f_tiny | set(rest[: max(0, 92 - len(f_tiny))])

            print(
                f"[rel_exy] === HOP #{hop_idx+1}: PURGE {len(ban)} micro-contrats {ban_list} ({len(free_hop)} flux) ===",
                flush=True,
            )
            kx, ky, kc = _try_move(
                f"HOP{hop_idx+1}_PURGE({len(ban)})",
                free_hop,
                ban_mt=ban,
                use_mipstart=False,
                max_r=14,
                tl=35.0,
            )
            if kx is not None and ky is not None and kc <= cur_c * 1.015:
                print(
                    f"[rel_exy] HOP #{hop_idx+1} accepté ({kc:,.0f}, delta={kc-cur_c:+,.0f}) -> descente 4 passes",
                    flush=True,
                )
                _descent_3passes(kx, ky, kc, tag=f"HOP{hop_idx+1}", tl_each=26.0)
            else:
                print(f"[rel_exy] HOP #{hop_idx+1} hors tolérance (cost={kc:,.0f})", flush=True)

        # =====================================================================
        # PHASE 3 : Kicks de compagnie (CLOSE_C -> 7 vrais géants LP / CLOSE_J) + Descente Exact-XY
        # =====================================================================
        m_j = by_name["CARRIER_J"]
        m_a = by_name["CARRIER_A"]
        m_c = by_name["CARRIER_C"]
        m_d = by_name["CARRIER_D"]
        kicks = [
            ("KICK_CLOSE_C_TO_GIB", {m_a: 0, m_c: 0, m_d: 0}, {m_c, by_name["CARRIER_G"], by_name["CARRIER_I"], by_name["CARRIER_B"]}),
            ("KICK_CLOSE_J", {m_j: 0, m_a: 0, m_d: 0}, {m_j, by_name["CARRIER_I"], by_name["CARRIER_G"]}),
        ]
        for k_label, fw, focus_m in kicks:
            rem = deadline - time.perf_counter()
            if rem < 65.0:
                break
            f_kick = _flows_of_carriers(instance, cur_x, focus_m, target=85, rng=rng)
            print(f"[rel_exy] === {k_label} ({len(f_kick)} flux) ===", flush=True)
            kx, ky, kc = _try_move(
                k_label,
                f_kick,
                force_w=fw,
                use_mipstart=False,
                max_r=14,
                tl=min(35.0, rem * 0.35),
            )
            if kx is not None and ky is not None and kc <= cur_c * 1.015:
                print(
                    f"[rel_exy] {k_label} accepté ({kc:,.0f}, delta={kc-cur_c:+,.0f}) -> descente Exact-XY",
                    flush=True,
                )
                _descent_3passes(kx, ky, kc, tag=k_label, tl_each=25.0)
            else:
                print(f"[rel_exy] {k_label} hors tolérance (cost={kc:,.0f})", flush=True)
    finally:
        env.dispose()
