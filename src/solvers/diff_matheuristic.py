"""Matheuristique différentielle hybride Gurobi v3 pour KIRO 2026.

Enchaîne en boucle continue sur le modèle différentiel exact (construit en ~1.3 s)
les opérateurs démontrés les plus rentables :
1. **5 Fix-and-Optimize différentiels rapides** (110–145 flux, 18–22 s) :
   ``FO_spot`` (tous les flux SPOT + voisins), ``FO_ports`` (ports saturés),
   ``FO_lowdens`` (compagnies peu denses), ``FO_reuse`` (sites à réutilisation),
   ``FO_worst`` (pires flux du pire scénario) ;
2. **``FIXED_E0(213f)``** (25 s) : réoptimisation globale des **213 flux simultanément**
   à graphe de contrats ``e0`` fixé (recale splits, ports et réutilisation après les F&O) ;
3. **``ONE_CARRIER_FREE_E0(213f)``** (25–30 s) : garde les **213 flux libres** et libère
   intégralement les 48 contrats ``e0[m, t]`` d'une seule compagnie ``m`` (active ou
   dormante) tout en gardant les autres ``e0`` fixés — permet d'ouvrir/fermer ou de
   réallouer tous les slots ``max_sites`` d'une compagnie sans exploser le branchement.
"""

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.baseline import compute_optimal_reuse


def _compute_scenario_base_costs(instance: Instance, x_map: dict[int, int]) -> np.ndarray:
    """Calcule le coût (maritime + routier brut + contrats fixes) par scénario pour ``x``."""
    num_s, num_f, num_r = instance.num_scenarios, instance.num_flows, instance.num_routes
    x_nom = np.zeros(num_r, dtype=np.int64)
    for r_id, qty in x_map.items():
        if qty > 0:
            x_nom[r_id] = qty
    f_r1, f_r2 = np.zeros(num_f, dtype=np.int64), np.zeros(num_f, dtype=np.int64)
    f_x1, f_x2 = np.zeros(num_f, dtype=np.int64), np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        xs = x_nom[rs]
        pos = np.flatnonzero(xs > 0)
        if pos.size >= 1:
            f_r1[fid], f_x1[fid], f_r2[fid] = rs[pos[0]], xs[pos[0]], rs[pos[0]]
        if pos.size == 2:
            f_r2[fid], f_x2[fid] = rs[pos[1]], xs[pos[1]]
    f1, f2 = instance.scenario_disabled[:, f_r1], instance.scenario_disabled[:, f_r2]
    two = (f_x1 > 0) & (f_x2 > 0)
    n_mat = np.broadcast_to(instance.flow_n[None, :], (num_s, num_f))
    xs1 = np.where(two[None, :], np.where(f1, 0, np.where(f2, n_mat, f_x1[None, :])), f_x1[None, :])
    xs2 = np.where(two[None, :], np.where(f2, 0, np.where(f1, n_mat, f_x2[None, :])), 0)
    x_scen = np.zeros((num_s, num_r), dtype=np.int64)
    x_scen[:, f_r1[f_x1 > 0]] = xs1[:, f_x1 > 0]
    x_scen[:, f_r2[f_x2 > 0]] = xs2[:, f_x2 > 0]
    act_r = np.flatnonzero(x_nom > 0)
    act_c, act_u = instance.route_carrier[act_r], instance.route_unit_cost[act_r]
    act_td, act_ta = instance.route_t_dep[act_r], instance.route_t_arr[act_r]
    base_costs = np.zeros(num_s, dtype=np.int64)
    for sc in range(num_s):
        xa = x_scen[sc, act_r]
        pos = xa > 0
        e_mt = np.zeros((instance.num_carriers, instance.num_sites), dtype=np.int8)
        e_mt[act_c[pos], act_td[pos]] = 1
        e_mt[act_c[pos], act_ta[pos]] = 1
        base_costs[sc] = int(np.dot(xa, act_u)) + int(np.dot(e_mt.sum(axis=1), instance.carrier_fixed_cost))
    return base_costs


def solve_exact_reuse_gurobi(
    instance: Instance, x_map: dict[int, int], time_limit: float = 1.5
) -> dict[tuple[int, int], int]:
    """Résout exactement le PLNE entier Min-Max de réutilisation ``y`` (Gurobi + repli glouton)."""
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
    pairs = [
        (r1, r2, site_id, int(instance.route_truck_arr_cost[r1]) + int(instance.route_truck_dep_cost[r2]))
        for (site_id, m), arrs in arr_by_tc.items()
        for r1 in arrs
        for r2 in dep_by_tc.get((site_id, m), ())
        if int(instance.route_truck_arr_cost[r1]) + int(instance.route_truck_dep_cost[r2]) > 0
    ]
    if not pairs:
        return {}
    base_costs = _compute_scenario_base_costs(instance, x_map)
    dis = instance.scenario_disabled
    try:
        import gurobipy as gp
        from gurobipy import GRB

        mdl = gp.Model("reuse_exact")
        mdl.Params.OutputFlag, mdl.Params.TimeLimit, mdl.Params.MIPGap, mdl.Params.Threads = 0, time_limit, 1e-6, 4
        z = mdl.addVar(lb=0.0, ub=float(base_costs.max()), vtype=GRB.CONTINUOUS)
        y_vars, tie_terms = [], []
        out_g, in_g, site_g = defaultdict(list), defaultdict(list), defaultdict(list)
        for r1, r2, t_id, save in pairs:
            v = mdl.addVar(lb=0.0, ub=float(min(x_map[r1], x_map[r2], int(instance.site_reutil[t_id]))), vtype=GRB.INTEGER)
            y_vars.append(v)
            out_g[r1].append(v)
            in_g[r2].append(v)
            site_g[t_id].append(v)
            tie_terms.append((-1e-7 * float(save)) * v)
        mdl.setObjective(z + gp.quicksum(tie_terms), GRB.MINIMIZE)
        for r1, vs in out_g.items():
            mdl.addConstr(gp.quicksum(vs) <= float(x_map[r1]))
        for r2, vs in in_g.items():
            mdl.addConstr(gp.quicksum(vs) <= float(x_map[r2]))
        for t_id, vs in site_g.items():
            mdl.addConstr(gp.quicksum(vs) <= float(instance.site_reutil[t_id]))
        for sc in range(instance.num_scenarios):
            terms = [float(sv) * y_vars[k] for k, (r1, r2, _t, sv) in enumerate(pairs) if not dis[sc, r1] and not dis[sc, r2]]
            mdl.addConstr(z + (gp.quicksum(terms) if terms else 0.0) >= float(base_costs[sc]))
        mdl.optimize()
        if mdl.SolCount > 0:
            y_map = {(r1, r2): int(round(float(y_vars[k].X))) for k, (r1, r2, _t, _s) in enumerate(pairs) if float(y_vars[k].X) > 0.5}
            mdl.dispose()
            return y_map
        mdl.dispose()
    except Exception:
        pass
    return compute_optimal_reuse(instance, x_map)


def _add_tight_e_links(
    model: Any, u: dict[int, Any], ev: Any, r_list: tuple[int, ...],
    instance: Instance, dis: np.ndarray, disaggregate_limit: int = 4,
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
        elif len(rs_fm) <= disaggregate_limit:
            for r in rs_fm:
                model.addConstr(u[r] <= ev)
        else:
            rem = list(rs_fm)
            while rem:
                seed_r = rem.pop(0)
                clique, common_fail = [seed_r], dis[:, seed_r].copy()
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
                model.addConstr((u[clique[0]] if len(clique) == 1 else gp.quicksum(u[r] for r in clique)) <= ev)


def _worst_scenario_flows(instance: Instance, x_map: dict[int, int]) -> list[int]:
    """Renvoie les flux classés par coût décroissant dans le scénario pire-cas courant."""
    worst_sc = int(np.argmax(_compute_scenario_base_costs(instance, x_map)))
    dis = instance.scenario_disabled[worst_sc]
    scored: list[tuple[int, int]] = []
    for fid in range(instance.num_flows):
        act = [(int(r), int(x_map[int(r)])) for r in instance.flow_routes[fid] if x_map.get(int(r), 0) > 0]
        if not act:
            continue
        n_f = int(instance.flow_n[fid])
        if len(act) == 1:
            r1 = act[0][0]
            c, is_sp = int(instance.route_unit_cost[r1]) * n_f, int(instance.route_carrier[r1]) == instance.spot_carrier_id
        else:
            (r1, q1), (r2, q2) = act[0], act[1]
            if dis[r1]:
                c, is_sp = int(instance.route_unit_cost[r2]) * n_f, int(instance.route_carrier[r2]) == instance.spot_carrier_id
            elif dis[r2]:
                c, is_sp = int(instance.route_unit_cost[r1]) * n_f, int(instance.route_carrier[r1]) == instance.spot_carrier_id
            else:
                c = int(instance.route_unit_cost[r1]) * q1 + int(instance.route_unit_cost[r2]) * q2
                is_sp = int(instance.route_carrier[r1]) == instance.spot_carrier_id or int(instance.route_carrier[r2]) == instance.spot_carrier_id
        scored.append((c * (2 if is_sp else 1), fid))
    scored.sort(reverse=True)
    return [fid for _, fid in scored]


def _bottleneck_port_flows(instance: Instance, x_map: dict[int, int]) -> list[int]:
    """Renvoie les flux touchant les 8 ports les plus saturés."""
    num_s, num_f, num_r = instance.num_scenarios, instance.num_flows, instance.num_routes
    x_nom = np.zeros(num_r, dtype=np.int64)
    for r, q in x_map.items():
        if q > 0:
            x_nom[r] = q
    f_r1, f_r2 = np.zeros(num_f, dtype=np.int64), np.zeros(num_f, dtype=np.int64)
    f_x1, f_x2 = np.zeros(num_f, dtype=np.int64), np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        xs = x_nom[rs]
        pos = np.flatnonzero(xs > 0)
        if pos.size >= 1:
            f_r1[fid], f_x1[fid], f_r2[fid] = rs[pos[0]], xs[pos[0]], rs[pos[0]]
        if pos.size == 2:
            f_r2[fid], f_x2[fid] = rs[pos[1]], xs[pos[1]]
    f1, f2 = instance.scenario_disabled[:, f_r1], instance.scenario_disabled[:, f_r2]
    two = (f_x1 > 0) & (f_x2 > 0)
    n_mat = np.broadcast_to(instance.flow_n[None, :], (num_s, num_f))
    xs1 = np.where(two[None, :], np.where(f1, 0, np.where(f2, n_mat, f_x1[None, :])), f_x1[None, :])
    xs2 = np.where(two[None, :], np.where(f2, 0, np.where(f1, n_mat, f_x2[None, :])), 0)
    x_sc = np.zeros((num_s, num_r), dtype=np.int64)
    x_sc[:, f_r1[f_x1 > 0]] = xs1[:, f_x1 > 0]
    x_sc[:, f_r2[f_x2 > 0]] = xs2[:, f_x2 > 0]
    act_r = np.flatnonzero(x_nom > 0)
    peak = np.zeros(instance.num_ports, dtype=np.float64)
    for sc in range(num_s):
        xa = x_sc[sc, act_r]
        pl = np.bincount(instance.route_p_dep[act_r], weights=xa, minlength=instance.num_ports) + np.bincount(
            instance.route_p_arr[act_r], weights=xa, minlength=instance.num_ports
        )
        peak = np.maximum(peak, pl / np.maximum(instance.port_manut, 1))
    peak[instance.spot_port_id] = 0.0
    hot = set(np.argsort(-peak)[:8].tolist())
    return list(dict.fromkeys(
        int(instance.route_flow[r]) for r in x_map
        if int(instance.route_p_dep[r]) in hot or int(instance.route_p_arr[r]) in hot
    ))


def _low_density_carrier_flows(instance: Instance, x_map: dict[int, int]) -> list[int]:
    """Cible les flux des 3 compagnies au pire ratio coûts fixes / volume (+ SPOT)."""
    vol = np.zeros(instance.num_carriers, dtype=np.int64)
    sites: list[set[int]] = [set() for _ in range(instance.num_carriers)]
    for r, q in x_map.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            vol[m] += q
            sites[m].add(int(instance.route_t_dep[r]))
            sites[m].add(int(instance.route_t_arr[r]))
    scores = sorted(
        ((len(sites[m]) * int(instance.carrier_fixed_cost[m]) / max(1, int(vol[m])), m)
         for m in range(instance.num_carriers) if m != instance.spot_carrier_id and vol[m] > 0),
        reverse=True,
    )
    target_m = {m for _, m in scores[:3]} | {instance.spot_carrier_id}
    return list(dict.fromkeys(
        int(instance.route_flow[r]) for r in x_map if int(instance.route_carrier[r]) in target_m
    ))


def _is_whole_carrier_instance(instance: Instance) -> bool:
    """Indique si chaque panne désactive des compagnies entières (ex. alliances)."""
    dis = instance.scenario_disabled
    for m in range(instance.num_carriers):
        mask = instance.route_carrier == m
        if not np.any(mask):
            continue
        sub = dis[:, mask]
        if np.any(np.any(sub, axis=1) & (~np.all(sub, axis=1))):
            return False
    return True


def _critical_scenarios(
    instance: Instance, x_map: dict[int, int], top_k: int = 14
) -> set[int]:
    """Renvoie les indices des ``top_k`` pires scénarios courants."""
    if instance.num_scenarios <= top_k:
        return set(range(instance.num_scenarios))
    base = _compute_scenario_base_costs(instance, x_map)
    order = np.argsort(-base)
    return {int(sc) for sc in order[:top_k]}


def build_exact_diff_model(
    instance: Instance,
    allowed_routes: set[int] | None = None,
    exact_reuse_scens: set[int] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Construit le PLNE différentiel ultra-creux avec ``scen_reuse`` sur ``exact_reuse_scens``."""
    import gurobipy as gp
    from gurobipy import GRB

    model = gp.Model(f"exact_diff_{instance.name}")
    num_s, num_f, num_m, num_p, num_t = (
        instance.num_scenarios,
        instance.num_flows,
        instance.num_carriers,
        instance.num_ports,
        instance.num_sites,
    )
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    active_list = (
        list(range(instance.num_routes))
        if allowed_routes is None
        else sorted(allowed_routes)
    )
    reuse_scens = (
        set(range(num_s)) if exact_reuse_scens is None else exact_reuse_scens
    )

    u: dict[int, Any] = {}
    x: dict[int, Any] = {}
    flow_allowed: list[list[int]] = [[] for _ in range(num_f)]
    for r in active_list:
        fid = int(instance.route_flow[r])
        flow_allowed[fid].append(r)
        n_f = int(instance.flow_n[fid])
        max_x = max(0, n_f - 1) if bool(np.any(dis[:, r])) else n_f
        u[r] = model.addVar(vtype=GRB.BINARY)
        x[r] = model.addVar(lb=0.0, ub=float(max_x), vtype=GRB.INTEGER)
        if max_x == 0:
            u[r].UB = 0.0
        else:
            model.addConstr(x[r] >= u[r])
            model.addConstr(x[r] <= max_x * u[r])

    for fid in range(num_f):
        n_f = int(instance.flow_n[fid])
        rs = flow_allowed[fid]
        if n_f <= 0 or not rs:
            continue
        model.addConstr(gp.quicksum(u[r] for r in rs) >= 1)
        model.addConstr(gp.quicksum(u[r] for r in rs) <= 2)
        model.addConstr(gp.quicksum(x[r] for r in rs) == n_f)

    flow_scen_diff: list[list[Any]] = [
        [None for _ in range(num_s)] for _ in range(num_f)
    ]
    for fid in range(num_f):
        n_f = int(instance.flow_n[fid])
        rs = flow_allowed[fid]
        if n_f <= 0 or not rs:
            continue
        pat_cache: dict[tuple[int, ...], Any] = {}
        max_d = float(max(0, n_f - 1))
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
            model.addConstr(gp.quicksum(u[r] for r in surv) >= 1)
            d_map: dict[int, Any] = {}
            for r in surv:
                dv = model.addVar(lb=0.0, ub=max_d, vtype=GRB.CONTINUOUS)
                model.addConstr(x[r] + dv <= n_f * u[r])
                d_map[r] = dv
            model.addConstr(
                gp.quicksum(d_map.values()) == gp.quicksum(x[r] for r in failed)
            )
            entry = (failed, d_map)
            pat_cache[failed] = entry
            flow_scen_diff[fid][sc] = entry

    c_nom = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
    model.addConstr(
        c_nom
        == gp.quicksum(int(instance.route_unit_cost[r]) * x[r] for r in active_list)
    )

    p_nom_t: list[list[Any]] = [[] for _ in range(num_p)]
    m_nom_t: list[list[Any]] = [[] for _ in range(num_m)]
    routes_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
    routes_by_m: list[list[int]] = [[] for _ in range(num_m)]
    for r in active_list:
        p_nom_t[int(instance.route_p_dep[r])].append(x[r])
        p_nom_t[int(instance.route_p_arr[r])].append(x[r])
        m = int(instance.route_carrier[r])
        m_nom_t[m].append(x[r])
        routes_by_m[m].append(r)
        if m != spot_m:
            td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
            routes_by_mt[(m, td)].append(r)
            if ta != td:
                routes_by_mt[(m, ta)].append(r)

    p_nom: dict[int, Any] = {}
    for p in range(num_p):
        if p_nom_t[p]:
            v = model.addVar(
                lb=0.0, ub=float(instance.port_manut[p]), vtype=GRB.CONTINUOUS
            )
            model.addConstr(v == gp.quicksum(p_nom_t[p]))
            p_nom[p] = v

    m_nom: dict[int, Any] = {}
    w_nom: dict[int, Any] = {}
    for m in range(num_m):
        if m_nom_t[m]:
            v = model.addVar(
                lb=0.0, ub=float(instance.carrier_trans[m]), vtype=GRB.CONTINUOUS
            )
            model.addConstr(v == gp.quicksum(m_nom_t[m]))
            m_nom[m] = v
        if m != spot_m:
            w_nom[m] = model.addVar(vtype=GRB.BINARY)

    e0: dict[tuple[int, int], Any] = {}
    e_scen: dict[tuple[int, int, int], Any] = {}
    e_var_routes: list[tuple[Any, tuple[int, ...]]] = []
    for (m, t), r_list in routes_by_mt.items():
        all_t = tuple(r_list)
        ev0 = model.addVar(vtype=GRB.BINARY)
        _add_tight_e_links(model, u, ev0, all_t, instance, dis)
        e0[(m, t)] = ev0
        e_var_routes.append((ev0, all_t))
        cache_mt: dict[tuple[int, ...], Any] = {all_t: ev0}
        for sc in range(num_s):
            surv = tuple(r for r in all_t if not dis[sc, r])
            if not surv:
                continue
            ev = cache_mt.get(surv)
            if ev is None:
                ev = model.addVar(vtype=GRB.BINARY)
                model.addConstr(ev <= ev0)
                _add_tight_e_links(model, u, ev, surv, instance, dis)
                cache_mt[surv] = ev
                e_var_routes.append((ev, surv))
            e_scen[(sc, m, t)] = ev

    w_var_routes: list[tuple[Any, tuple[int, ...]]] = [
        (w_nom[m], tuple(routes_by_m[m])) for m in w_nom
    ]

    for m in range(num_m):
        if m == spot_m or m not in m_nom:
            continue
        model.addConstr(m_nom[m] <= int(instance.carrier_trans[m]) * w_nom[m])
        min_req = int(instance.carrier_min_trans_int[m])
        if min_req > 0:
            model.addConstr(m_nom[m] >= min_req * w_nom[m])
        es0 = [e0[(m, t)] for t in range(num_t) if (m, t) in e0]
        if es0:
            model.addConstr(
                gp.quicksum(es0) <= int(instance.carrier_max_sites[m]) * w_nom[m]
            )
            for ev in es0:
                model.addConstr(ev <= w_nom[m])

    scen_reuse: list[list[Any]] = [[] for _ in range(num_s)]
    for t in (t for t in range(num_t) if int(instance.site_reutil[t]) > 0):
        cap_t = int(instance.site_reutil[t])
        site_k: list[Any] = []
        for m in range(num_m):
            arr_p: dict[int, list[int]] = defaultdict(list)
            dep_p: dict[int, list[int]] = defaultdict(list)
            for r in routes_by_m[m]:
                if int(instance.route_t_arr[r]) == t:
                    arr_p[int(instance.route_p_arr[r])].append(r)
                if int(instance.route_t_dep[r]) == t:
                    dep_p[int(instance.route_p_dep[r])].append(r)
            if not arr_p or not dep_p:
                continue
            k_tm = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
            site_k.append(k_tm)
            qa0, qd0, nom_t = {}, {}, []
            for p, rl in arr_p.items():
                v = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                model.addConstr(v <= gp.quicksum(x[r] for r in rl))
                qa0[p] = v
                if int(instance.truck_cost[t, p]) > 0:
                    nom_t.append(int(instance.truck_cost[t, p]) * v)
            for p, rl in dep_p.items():
                v = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                model.addConstr(v <= gp.quicksum(x[r] for r in rl))
                qd0[p] = v
                if int(instance.truck_cost[t, p]) > 0:
                    nom_t.append(int(instance.truck_cost[t, p]) * v)
            model.addConstr(gp.quicksum(qa0.values()) == k_tm)
            model.addConstr(gp.quicksum(qd0.values()) == k_tm)

            nom_expr = gp.quicksum(nom_t)
            all_a = [r for rl in arr_p.values() for r in rl]
            all_d = [r for rl in dep_p.values() for r in rl]
            cache_s = {(tuple(all_a), tuple(all_d)): nom_expr}
            for sc in range(num_s):
                if sc not in reuse_scens:
                    scen_reuse[sc].append(nom_expr)
                    continue
                sa = tuple(r for r in all_a if not dis[sc, r])
                sd = tuple(r for r in all_d if not dis[sc, r])
                if not sa or not sd:
                    continue
                expr = cache_s.get((sa, sd))
                if expr is None:
                    ks = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                    model.addConstr(ks <= k_tm)
                    sa_s, sd_s = set(sa), set(sd)
                    qas, qds, ts = [], [], []
                    for p, rl in arr_p.items():
                        sv = [r for r in rl if r in sa_s]
                        if not sv:
                            continue
                        vs = model.addVar(
                            lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS
                        )
                        model.addConstr(vs <= qa0[p])
                        if len(sv) < len(rl):
                            model.addConstr(vs <= gp.quicksum(x[r] for r in sv))
                        qas.append(vs)
                        if int(instance.truck_cost[t, p]) > 0:
                            ts.append(int(instance.truck_cost[t, p]) * vs)
                    for p, rl in dep_p.items():
                        sv = [r for r in rl if r in sd_s]
                        if not sv:
                            continue
                        vs = model.addVar(
                            lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS
                        )
                        model.addConstr(vs <= qd0[p])
                        if len(sv) < len(rl):
                            model.addConstr(vs <= gp.quicksum(x[r] for r in sv))
                        qds.append(vs)
                        if int(instance.truck_cost[t, p]) > 0:
                            ts.append(int(instance.truck_cost[t, p]) * vs)
                    model.addConstr(gp.quicksum(qas) == ks)
                    model.addConstr(gp.quicksum(qds) == ks)
                    expr = gp.quicksum(ts)
                    cache_s[(sa, sd)] = expr
                scen_reuse[sc].append(expr)
        if site_k:
            model.addConstr(gp.quicksum(site_k) <= cap_t)

    z = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
    model.setObjective(z, GRB.MINIMIZE)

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
                model.addConstr(
                    p_nom[p] + gp.quicksum(terms) <= int(instance.port_manut[p])
                )

        f_t: list[Any] = []
        for m in range(num_m):
            if m not in m_nom:
                continue
            terms = m_diff.get(m)
            if m == spot_m:
                if terms:
                    model.addConstr(
                        m_nom[m] + gp.quicksum(terms)
                        <= int(instance.carrier_trans[m])
                    )
                continue

            surv_m = tuple(r for r in routes_by_m[m] if not dis[sc, r])
            if len(surv_m) == len(routes_by_m[m]):
                w_sm = w_nom[m]
            else:
                w_sm = model.addVar(vtype=GRB.BINARY)
                model.addConstr(w_sm <= w_nom[m])
                w_var_routes.append((w_sm, surv_m))

            if terms or w_sm is not w_nom[m]:
                load_s = m_nom[m] + gp.quicksum(terms) if terms else m_nom[m]
                model.addConstr(load_s <= int(instance.carrier_trans[m]) * w_sm)
                min_req = int(instance.carrier_min_trans_int[m])
                if min_req > 0:
                    model.addConstr(load_s >= min_req * w_sm)

            evs = [
                e_scen[(sc, m, t)]
                for t in range(num_t)
                if (sc, m, t) in e_scen
            ]
            if evs:
                if w_sm is not w_nom[m]:
                    model.addConstr(
                        gp.quicksum(evs)
                        <= int(instance.carrier_max_sites[m]) * w_sm
                    )
                    for ev in evs:
                        model.addConstr(ev <= w_sm)
                c_fix = int(instance.carrier_fixed_cost[m])
                if c_fix > 0:
                    f_t.append(c_fix * gp.quicksum(evs))

        model.addConstr(
            z
            >= c_nom
            + gp.quicksum(c_diff)
            + gp.quicksum(f_t)
            - gp.quicksum(scen_reuse[sc])
        )

    model.update()
    handles = {
        "routes": active_list,
        "u": u,
        "x": x,
        "e0": e0,
        "w_nom": w_nom,
        "e_var_routes": e_var_routes,
        "w_var_routes": w_var_routes,
        "z": z,
    }
    return model, handles


def _apply_mipstart(handles: dict[str, Any], x_map: dict[int, int]) -> None:
    """Renseigne tous les binaires/entiers pour acceptation instantanée du MIPStart."""
    active_pos = {int(r) for r, q in x_map.items() if q > 0}
    u, x = handles["u"], handles["x"]
    for r in handles["routes"]:
        qty = int(x_map.get(r, 0))
        u[r].Start = 1.0 if qty > 0 else 0.0
        x[r].Start = float(qty)
    for ev, r_tuple in handles["e_var_routes"]:
        ev.Start = 1.0 if any(r in active_pos for r in r_tuple) else 0.0
    for wv, r_tuple in handles["w_var_routes"]:
        wv.Start = 1.0 if any(r in active_pos for r in r_tuple) else 0.0


def _evaluate_and_submit(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    x_map: dict[int, int],
    solver_name: str = "diff_matheuristic",
    reuse_tl: float = 1.0,
) -> tuple[bool, float]:
    """Résout y exactement pour x_map, vérifie la faisabilité et soumet au manager."""
    y_map = solve_exact_reuse_gurobi(instance, x_map, time_limit=reuse_tl)
    cand = Solution(x=x_map, y=y_map)
    chk = manager.adapter.check_solution(instance, cand)
    if chk.feasible:
        manager.submit(cand, solver_name=solver_name)
        return True, float(chk.cost)
    return False, float("inf")


def _active_mt_set(instance: Instance, x_map: dict[int, int]) -> set[tuple[int, int]]:
    """Renvoie l'ensemble des contrats ``(m, t)`` actifs hors SPOT."""
    spot_m = instance.spot_carrier_id
    active: set[tuple[int, int]] = set()
    for r, q in x_map.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                active.add((m, int(instance.route_t_dep[r])))
                active.add((m, int(instance.route_t_arr[r])))
    return active


def _spot_and_neighbor_flows(
    instance: Instance, x_map: dict[int, int], target: int
) -> list[int]:
    """Sélectionne tous les flux utilisant SPOT + les pires flux voisins."""
    spot_m = instance.spot_carrier_id
    spot_flows = list(
        dict.fromkeys(
            int(instance.route_flow[r])
            for r, q in x_map.items()
            if q > 0 and int(instance.route_carrier[r]) == spot_m
        )
    )
    if len(spot_flows) < target:
        for fid in _worst_scenario_flows(instance, x_map):
            if fid not in spot_flows:
                spot_flows.append(fid)
                if len(spot_flows) >= target:
                    break
    return spot_flows[:target]


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
) -> None:
    """Boucle hybride v3 : 5 F&O rapides + FIXED_E0(213f) + ONE_CARRIER_FREE_E0(213f)."""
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
        else _critical_scenarios(instance, seed_x, top_k=14)
    )

    t_b = time.perf_counter()
    model, h = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=reuse_scens
    )
    print(
        f"[diff_v3] {instance.name}: built in {time.perf_counter()-t_b:.1f}s "
        f"(vars={model.NumVars}, constrs={model.NumConstrs}, reuse={len(reuse_scens)}/{instance.num_scenarios}, "
        f"init={seed_c:,.0f})",
        flush=True,
    )

    u_f, x_f, e0, w_nom, routes_f = h["u"], h["x"], h["e0"], h["w_nom"], h["routes"]
    x_f_list = [x_f[r] for r in routes_f]
    orig_u = {r: (u_f[r].LB, u_f[r].UB) for r in routes_f}
    orig_x = {r: (x_f[r].LB, x_f[r].UB) for r in routes_f}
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

    num_f = instance.num_flows
    reg_carriers = [
        m for m in range(instance.num_carriers) if m != instance.spot_carrier_id
    ]
    carrier_cursor = int(seed) % len(reg_carriers)
    it = 0
    stagnant = 0

    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 6.0:
            break

        # Réinitialise toutes les bornes e0, w_nom
        for ev in e0.values():
            ev.LB, ev.UB = 0.0, 1.0
        for wv in w_nom.values():
            wv.LB, wv.UB = 0.0, 1.0

        # Cycle de 8 opérateurs : 5 F&O ciblés + FIXED_E0(213f) + 2 ONE_CARRIER_FREE_E0(213f)
        slot = it % 8
        window = 115 if stagnant < 2 else (135 if stagnant < 4 else 155)

        if slot == 5:
            # Tous les 213 flux libres, graphe de contrats e0 fixé
            active_mt = _active_mt_set(instance, seed_x)
            for r in routes_f:
                u_f[r].LB, u_f[r].UB = orig_u[r]
                x_f[r].LB, x_f[r].UB = orig_x[r]
            for key, ev in e0.items():
                v = 1.0 if key in active_mt else 0.0
                ev.LB, ev.UB = v, v
            sub_tl = min(24.0, rem)
            label = "FIXED_E0(213f)"
        elif slot in (6, 7):
            # Tous les 213 flux libres, e0 libres pour 1 seule compagnie (active ou dormante !)
            m_free = reg_carriers[carrier_cursor % len(reg_carriers)]
            carrier_cursor += 1
            active_mt = _active_mt_set(instance, seed_x)
            for r in routes_f:
                u_f[r].LB, u_f[r].UB = orig_u[r]
                x_f[r].LB, x_f[r].UB = orig_x[r]
            for (m, t), ev in e0.items():
                if m != m_free:
                    v = 1.0 if (m, t) in active_mt else 0.0
                    ev.LB, ev.UB = v, v
            sub_tl = min(28.0 if stagnant < 2 else 36.0, rem)
            label = f"FREE_E0_m{m_free}(213f)"
        else:
            if slot == 0:
                free_f = set(_spot_and_neighbor_flows(instance, seed_x, window))
                label = f"FO_spot({len(free_f)})"
            elif slot == 1:
                hot = _bottleneck_port_flows(instance, seed_x)
                if len(hot) < window:
                    hot.extend(f for f in _worst_scenario_flows(instance, seed_x) if f not in hot)
                free_f = set(hot[:window])
                label = f"FO_ports({len(free_f)})"
            elif slot == 2:
                low_d = _low_density_carrier_flows(instance, seed_x)
                free_f = set(
                    rng.choice(low_d, size=window, replace=False).tolist()
                    if len(low_d) > window
                    else low_d
                )
                label = f"FO_lowdens({len(free_f)})"
            elif slot == 3:
                reutil_s = [t for t in range(instance.num_sites) if instance.site_reutil[t] > 0]
                sel_s = set(rng.choice(reutil_s, size=min(7, len(reutil_s)), replace=False).tolist())
                cands = [
                    f for f in range(num_f)
                    if int(instance.flow_t_dep[f]) in sel_s or int(instance.flow_t_arr[f]) in sel_s
                ]
                if len(cands) < window:
                    cands.extend(f for f in _worst_scenario_flows(instance, seed_x) if f not in cands)
                free_f = set(cands[:window])
                label = f"FO_reuse({len(free_f)})"
            else:
                free_f = set(_worst_scenario_flows(instance, seed_x)[:window])
                label = f"FO_worst({len(free_f)})"

            for r in routes_f:
                fid = int(instance.route_flow[r])
                qty = int(seed_x.get(r, 0))
                if fid in free_f:
                    u_f[r].LB, u_f[r].UB = orig_u[r]
                    x_f[r].LB, x_f[r].UB = orig_x[r]
                else:
                    uv = 1.0 if qty > 0 else 0.0
                    u_f[r].LB, u_f[r].UB = uv, uv
                    x_f[r].LB, x_f[r].UB = float(qty), float(qty)
            sub_tl = min(18.0 if stagnant < 2 else 24.0, rem)

        _apply_mipstart(h, seed_x)
        model.Params.TimeLimit = sub_tl
        model.Params.Seed = int(seed + 19 * it)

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
                        instance, manager, xm, reuse_tl=0.8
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
            ok, c_val = _evaluate_and_submit(instance, manager, xm, reuse_tl=1.2)
            if ok and c_val < best_sub[1] - 1.0:
                best_sub[0], best_sub[1], best_sub[2] = xm, c_val, True

        if best_sub[2]:
            gain = seed_c - best_sub[1]
            seed_x, seed_c = best_sub[0], best_sub[1]
            stagnant = 0
            print(
                f"  [diff_v3 {label}] {instance.name}: GAIN -{gain:,.0f} -> {seed_c:,.0f} "
                f"(t={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        else:
            stagnant += 1
        it += 1

    model.dispose()
