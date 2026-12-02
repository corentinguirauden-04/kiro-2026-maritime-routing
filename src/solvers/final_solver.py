"""Solveur final autonome KIRO 2026 : Exact-XY LNS + Sprint Polisher (< 3 000 lignes).

Module 100 % autonome (sans imports croisés vers les fichiers expérimentaux) combinant :
1. Initialisation faisable garantie via ``baseline.solve`` si aucune solution n'existe ;
2. Résolution exacte entière ``y`` multi-scénarios Min-Max (Gurobi) ;
3. Moteur PLNE conjoint 100 % EXACT ``(u, x, y, e0, e_scen)`` avec **tous les splits ``x``
   des 213 flux libres** et **matrice exacte ``y[r1, r2]`` sur tous les scénarios** ;
4. Enchaînement ``Exact-XY LNS`` (fenêtres moyennes 60–80 flux) + ``Sprint Polisher``
   (fenêtres compactes 18–28 flux sans troncature de routes sur les hubs ``reutil > 0``,
   contrats fantômes, ports saturés et flux SPOT).
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers import baseline


def _add_tight_e_links(
    model: Any,
    u: dict[int, Any],
    ev: Any,
    r_list: tuple[int, ...],
    instance: Instance,
    dis: np.ndarray,
) -> None:
    """Lie ``u[r]`` à ``ev`` par cliques de conflit exactes sans facteur 2."""
    import gurobipy as gp

    by_flow: dict[int, list[int]] = defaultdict(list)
    for r in r_list:
        by_flow[int(instance.route_flow[r])].append(r)
    for rs_fm in by_flow.values():
        if len(rs_fm) == 1:
            model.addConstr(u[rs_fm[0]] <= ev)
        elif bool(np.any(np.all(dis[:, rs_fm], axis=1))):
            model.addConstr(gp.quicksum(u[r] for r in rs_fm) <= ev)
        elif len(rs_fm) <= 4:
            for r in rs_fm:
                model.addConstr(u[r] <= ev)
        else:
            rem = list(rs_fm)
            while rem:
                seed_r = rem.pop(0)
                clique = [seed_r]
                common_fail = dis[:, seed_r].copy()
                if np.any(common_fail):
                    nxt: list[int] = []
                    for r in rem:
                        inter = common_fail & dis[:, r]
                        if np.any(inter):
                            clique.append(r)
                            common_fail = inter
                        else:
                            nxt.append(r)
                    rem = nxt
                if len(clique) == 1:
                    model.addConstr(u[clique[0]] <= ev)
                else:
                    model.addConstr(gp.quicksum(u[r] for r in clique) <= ev)


def _scenario_flows_and_base_costs(
    instance: Instance, x_map: dict[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule les flux reroutés ``x_scen (S, R)`` et les coûts hors réutilisation par scénario."""
    num_s, num_f, num_r = instance.num_scenarios, instance.num_flows, instance.num_routes
    x_nom = np.zeros(num_r, dtype=np.int64)
    for r, q in x_map.items():
        if q > 0:
            x_nom[r] = q
    f_r1 = np.zeros(num_f, dtype=np.int64)
    f_r2 = np.zeros(num_f, dtype=np.int64)
    f_x1 = np.zeros(num_f, dtype=np.int64)
    f_x2 = np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        xs = x_nom[rs]
        pos = np.flatnonzero(xs > 0)
        if pos.size >= 1:
            f_r1[fid] = rs[pos[0]]
            f_x1[fid] = xs[pos[0]]
            f_r2[fid] = f_r1[fid]
        if pos.size == 2:
            f_r2[fid] = rs[pos[1]]
            f_x2[fid] = xs[pos[1]]
    f1 = instance.scenario_disabled[:, f_r1]
    f2 = instance.scenario_disabled[:, f_r2]
    two = (f_x1 > 0) & (f_x2 > 0)
    n_mat = np.broadcast_to(instance.flow_n[None, :], (num_s, num_f))
    xs1 = np.where(two[None, :], np.where(f1, 0, np.where(f2, n_mat, f_x1[None, :])), f_x1[None, :])
    xs2 = np.where(two[None, :], np.where(f2, 0, np.where(f1, n_mat, f_x2[None, :])), 0)
    x_sc = np.zeros((num_s, num_r), dtype=np.int64)
    x_sc[:, f_r1[f_x1 > 0]] = xs1[:, f_x1 > 0]
    x_sc[:, f_r2[f_x2 > 0]] = xs2[:, f_x2 > 0]

    act_r = np.flatnonzero(x_nom > 0)
    base_costs = np.zeros(num_s, dtype=np.int64)
    for sc in range(num_s):
        xa = x_sc[sc, act_r]
        pos = xa > 0
        e_mt = np.zeros((instance.num_carriers, instance.num_sites), dtype=np.int8)
        e_mt[instance.route_carrier[act_r[pos]], instance.route_t_dep[act_r[pos]]] = 1
        e_mt[instance.route_carrier[act_r[pos]], instance.route_t_arr[act_r[pos]]] = 1
        fixed_c = int(np.dot(e_mt.sum(axis=1), instance.carrier_fixed_cost))
        var_c = int(np.dot(xa, instance.route_unit_cost[act_r]))
        base_costs[sc] = fixed_c + var_c
    return x_sc, base_costs


def solve_exact_reuse_gurobi(
    instance: Instance, x_map: dict[int, int], env: Any, time_limit: float = 1.5
) -> dict[tuple[int, int], int]:
    """Résout exactement le PLNE entier Min-Max de réutilisation ``y``."""
    import gurobipy as gp
    from gurobipy import GRB

    arr_by_tc: dict[tuple[int, int], list[int]] = defaultdict(list)
    dep_by_tc: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r_id, qty in x_map.items():
        if qty <= 0:
            continue
        m = int(instance.route_carrier[r_id])
        ta, td = int(instance.route_t_arr[r_id]), int(instance.route_t_dep[r_id])
        if instance.site_reutil[ta] > 0:
            arr_by_tc[(ta, m)].append(r_id)
        if instance.site_reutil[td] > 0:
            dep_by_tc[(td, m)].append(r_id)

    x_sc, base_costs = _scenario_flows_and_base_costs(instance, x_map)
    dis = instance.scenario_disabled
    pairs: list[tuple[int, int, int, int, int]] = []
    for (site_id, m), arrs in arr_by_tc.items():
        deps = dep_by_tc.get((site_id, m))
        if not deps:
            continue
        cap_t = int(instance.site_reutil[site_id])
        for r1 in arrs:
            c1 = int(instance.route_truck_arr_cost[r1])
            for r2 in deps:
                sv = c1 + int(instance.route_truck_dep_cost[r2])
                if sv <= 0:
                    continue
                alive = (~dis[:, r1]) & (~dis[:, r2])
                if not np.any(alive):
                    continue
                ub_k = int(min(np.min(x_sc[alive, r1]), np.min(x_sc[alive, r2]), cap_t))
                if ub_k > 0:
                    pairs.append((r1, r2, site_id, sv, ub_k))
    if not pairs:
        return {}

    mdl = gp.Model("reuse_exact", env=env)
    try:
        y_v = [mdl.addVar(lb=0.0, ub=float(ub_k), vtype=GRB.INTEGER) for _, _, _, _, ub_k in pairs]
        out_r: dict[int, list[Any]] = defaultdict(list)
        in_r: dict[int, list[Any]] = defaultdict(list)
        by_site: dict[int, list[Any]] = defaultdict(list)
        for idx, (r1, r2, t_id, _, _) in enumerate(pairs):
            out_r[r1].append((idx, y_v[idx]))
            in_r[r2].append((idx, y_v[idx]))
            by_site[t_id].append(y_v[idx])

        for t_id, vs in by_site.items():
            mdl.addConstr(gp.quicksum(vs) <= int(instance.site_reutil[t_id]))
        for r1, lst in out_r.items():
            for sc in range(instance.num_scenarios):
                if not dis[sc, r1]:
                    terms = [v for idx, v in lst if not dis[sc, pairs[idx][1]]]
                    if terms:
                        mdl.addConstr(gp.quicksum(terms) <= int(x_sc[sc, r1]))
        for r2, lst in in_r.items():
            for sc in range(instance.num_scenarios):
                if not dis[sc, r2]:
                    terms = [v for idx, v in lst if not dis[sc, pairs[idx][0]]]
                    if terms:
                        mdl.addConstr(gp.quicksum(terms) <= int(x_sc[sc, r2]))

        z = mdl.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
        for sc in range(instance.num_scenarios):
            sv_terms = [
                sv * y_v[idx]
                for idx, (r1, r2, _, sv, _) in enumerate(pairs)
                if not dis[sc, r1] and not dis[sc, r2]
            ]
            mdl.addConstr(z >= float(base_costs[sc]) - gp.quicksum(sv_terms))
        mdl.setObjective(z - 1e-4 * gp.quicksum(y_v), GRB.MINIMIZE)
        mdl.Params.OutputFlag = 0
        mdl.Params.Threads = 4
        mdl.Params.TimeLimit = max(0.5, time_limit)
        mdl.optimize()
        if mdl.SolCount <= 0:
            return {}
        return {
            (r1, r2): int(round(float(y_v[idx].X)))
            for idx, (r1, r2, _, _, _) in enumerate(pairs)
            if int(round(float(y_v[idx].X))) > 0
        }
    finally:
        mdl.dispose()


def _select_window_routes(
    instance: Instance,
    cur_x: dict[int, int],
    free_flows: set[int],
    max_routes_per_free_flow: int = 16,
) -> set[int]:
    """Sélectionne les routes actives + meilleures routes candidates des flux libres."""
    spot_m = instance.spot_carrier_id
    allowed: set[int] = {int(r) for r, q in cur_x.items() if q > 0}
    if max_routes_per_free_flow >= 500:
        for fid in free_flows:
            for r in instance.flow_routes[fid]:
                allowed.add(int(r))
        return allowed

    act_mt: set[tuple[int, int]] = set()
    for r, q in cur_x.items():
        if q > 0 and int(instance.route_carrier[r]) != spot_m:
            act_mt.add((int(instance.route_carrier[r]), int(instance.route_t_dep[r])))
            act_mt.add((int(instance.route_carrier[r]), int(instance.route_t_arr[r])))

    for fid in free_flows:
        rs = [int(r) for r in instance.flow_routes[fid]]
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            allowed.add(r_sp)
        if len(rs) <= max_routes_per_free_flow:
            allowed.update(rs)
            continue
        reg = [r for r in rs if int(instance.route_carrier[r]) != spot_m]
        by_m: dict[int, list[int]] = defaultdict(list)
        for r in reg:
            by_m[int(instance.route_carrier[r])].append(r)
        picked: list[int] = []
        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        for rlist in by_m.values():
            rlist.sort(key=lambda r: int(instance.route_unit_cost[r]))
            picked.append(rlist[0])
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
    max_routes_per_free_flow: int = 16,
    fix_other_e0: bool = False,
    time_limit: float = 20.0,
    threads: int = 8,
    seed: int = 42,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None]:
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
    allowed_routes = _select_window_routes(instance, cur_x, free_flows, max_routes_per_free_flow)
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
                u[r] = mdl.addVar(lb=1.0, ub=1.0, vtype=GRB.CONTINUOUS)
                lo_x = float(n_f) if sum(1 for rr in instance.flow_routes[fid] if int(rr) in cur_active) == 1 else 1.0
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
                if fix_other_e0 and (m, t) not in act_mt_cur:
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
                    if any(r in cur_active and int(instance.route_flow[r]) not in free_flows for r in surv):
                        ev = mdl.addVar(lb=1.0, ub=1.0, vtype=GRB.CONTINUOUS)
                    else:
                        ev = mdl.addVar(vtype=GRB.BINARY)
                        mdl.addConstr(ev <= ev0)
                        _add_tight_e_links(mdl, u, ev, surv, instance, dis)
                    cache_mt[surv] = ev
                    e_var_routes.append((ev, surv))
                e_scen[(sc, m, t)] = ev

        w_var_routes: list[tuple[Any, tuple[int, ...]]] = [(w_nom[m], tuple(routes_by_m[m])) for m in w_nom]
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
            mdl.addConstr(z >= c_nom + gp.quicksum(c_diff) + gp.quicksum(f_t) - y_nom_save + gp.quicksum(dead_y))

        mdl.update()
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
        mdl.Params.Threads = threads
        mdl.Params.Seed = int(seed)
        mdl.Params.TimeLimit = max(4.0, time_limit)
        mdl.optimize()
        if mdl.SolCount <= 0:
            return None, None
        xm = {r: int(round(float(x[r].X))) for r in active_list if float(x[r].X) > 0.5}
        ym = solve_exact_reuse_gurobi(instance, xm, env=env, time_limit=1.2)
        return xm, ym
    finally:
        mdl.dispose()


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
) -> None:
    """Pipeline final autonome : Baseline (si besoin) -> Exact-XY LNS -> Sprint Polisher."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(30.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 8

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        baseline.solve(instance, manager, time_limit=min(15.0, time_limit * 0.1), seed=seed)
        cur_sol, cur_cost = manager.load_best_with_cost()
        if cur_sol is None:
            return

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        cur_x, cur_y, cur_c = dict(cur_sol.x), dict(cur_sol.y), float(cur_cost)
        spot_m = instance.spot_carrier_id
        reutil_sites = sorted(
            [t for t in range(instance.num_sites) if int(instance.site_reutil[t]) > 0],
            key=lambda t: int(instance.site_reutil[t]),
            reverse=True,
        )
        site_flows: dict[int, list[int]] = defaultdict(list)
        for fid in range(instance.num_flows):
            site_flows[int(instance.flow_t_dep[fid])].append(fid)
            if int(instance.flow_t_arr[fid]) != int(instance.flow_t_dep[fid]):
                site_flows[int(instance.flow_t_arr[fid])].append(fid)

        def _try(free_f: set[int], max_r: int = 999, fix_e0: bool = False, tl: float = 12.0) -> bool:
            nonlocal cur_x, cur_y, cur_c
            rem = deadline - time.perf_counter()
            if rem <= 5.0:
                return False
            xm, ym = _solve_exact_xy_window(
                instance, cur_x, cur_y, free_f, env,
                max_routes_per_free_flow=max_r,
                fix_other_e0=fix_e0,
                time_limit=min(tl, rem - 1.5),
                threads=threads,
                seed=seed + int(rng.integers(1, 5000)),
            )
            if xm is None or ym is None:
                return False
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible and chk.cost < cur_c - 0.5:
                cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                manager.submit(cand, solver_name="final_solver")
                return True
            return False

        _try(set(), max_r=16, tl=8.0)

        hub_win = 18 if instance.num_scenarios >= 35 else (28 if instance.num_scenarios <= 20 else 25)
        while deadline - time.perf_counter() > 8.0:
            # 1. Fenêtres larges Exact-XY LNS (contrats ouverts + SPOT)
            spot_fl = [int(instance.route_flow[r]) for r, q in cur_x.items() if q > 0 and int(instance.route_carrier[r]) == spot_m]
            if spot_fl and deadline - time.perf_counter() > 20.0:
                pick_s = rng.choice(spot_fl, size=min(64, len(spot_fl)), replace=False).tolist()
                _try(set(pick_s), max_r=16, tl=22.0)
            # 2. Sprint Polisher sans troncature sur les 14 hubs reutil > 0
            for t_hub in reutil_sites:
                if deadline - time.perf_counter() <= 8.0:
                    break
                fl = list(site_flows[t_hub])
                if len(fl) > hub_win:
                    rng.shuffle(fl)
                    fl = fl[:hub_win]
                _try(set(fl), max_r=999, tl=11.0)
            # 3. Paires de sites aléatoires sans troncature
            for _ in range(8):
                if deadline - time.perf_counter() <= 8.0:
                    break
                s_pick = rng.choice(instance.num_sites, size=2, replace=False)
                pool = list({f for s_id in s_pick for f in site_flows[int(s_id)]})
                if len(pool) > hub_win:
                    pool = rng.choice(pool, size=hub_win, replace=False).tolist()
                _try(set(pool), max_r=999, tl=10.0)
    finally:
        env.dispose()
