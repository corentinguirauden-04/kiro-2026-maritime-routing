"""Matheuristique Gurobi en 2 étapes pour KIRO 2026 (Basin-Breaker différentiel + Fix-and-Optimize).

Architecture autonome (sans dépendance à ``exact_mip.py``, compatible limite < 3 000 lignes) :
1. **Étage 1 — Basin-Breaker global différentiel guidé par LP** :
   - Reformulation ultra-creuse par écarts au nominal (``c_nom``, ``p_nom``, ``m_nom``) +
     contraintes de contrats ``e_{m,t}`` resserrées par cliques de conflit sans facteur 2.
   - Résolution de la relaxation LP (~10 s) pour identifier les compagnies et routes porteuses,
     élagage au support LP positif (~1 400 routes), puis PLNE global 213 flux guidé par
     ``BranchPriority``, ``VarHintVal`` et ``NoRelHeurTime``.
2. **Étage 2 — Polissage exact Fix-and-Optimize sur les 4 407 routes complètes** :
   - Modèle exact complet (toutes les routes, ``e_scen`` resserré, MIPStart complet)
     polissant le nouveau bassin sur 6 voisinages ciblés (scénario pire-cas, ports saturés,
     compagnies à faible densité TEU/site, groupes de compagnies, sites à réutilisation).
   - Réutilisation ``y`` entière Min-Max résolue exactement via Gurobi (~20 ms, repli HiGHS).
"""

from collections import defaultdict
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog
from scipy.sparse import csc_matrix

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.baseline import compute_optimal_reuse


def _compute_scenario_base_costs(
    instance: Instance, x_map: dict[int, int]
) -> np.ndarray:
    """Calcule le coût (maritime + routier brut + contrats fixes) par scénario pour ``x``."""
    num_s, num_f, num_r = instance.num_scenarios, instance.num_flows, instance.num_routes
    x_nom = np.zeros(num_r, dtype=np.int64)
    for r_id, qty in x_map.items():
        if qty > 0:
            x_nom[r_id] = qty

    f_r1 = np.zeros(num_f, dtype=np.int64)
    f_r2 = np.zeros(num_f, dtype=np.int64)
    f_x1 = np.zeros(num_f, dtype=np.int64)
    f_x2 = np.zeros(num_f, dtype=np.int64)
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
    m1, m2 = f_x1 > 0, f_x2 > 0
    x_scen[:, f_r1[m1]] = xs1[:, m1]
    x_scen[:, f_r2[m2]] = xs2[:, m2]

    act_r = np.flatnonzero(x_nom > 0)
    act_c = instance.route_carrier[act_r]
    act_td, act_ta = instance.route_t_dep[act_r], instance.route_t_arr[act_r]
    act_u = instance.route_unit_cost[act_r]

    base_costs = np.zeros(num_s, dtype=np.int64)
    for sc in range(num_s):
        xa = x_scen[sc, act_r]
        pos = xa > 0
        e_mt = np.zeros((instance.num_carriers, instance.num_sites), dtype=np.int8)
        e_mt[act_c[pos], act_td[pos]] = 1
        e_mt[act_c[pos], act_ta[pos]] = 1
        base_costs[sc] = int(np.dot(xa, act_u)) + int(
            np.dot(e_mt.sum(axis=1), instance.carrier_fixed_cost)
        )
    return base_costs


def solve_exact_reuse_gurobi(
    instance: Instance, x_map: dict[int, int], time_limit: float = 1.5
) -> dict[tuple[int, int], int]:
    """Résout exactement le PLNE entier Min-Max de réutilisation ``y`` (Gurobi + repli LP HiGHS)."""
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

    pairs: list[tuple[int, int, int, int]] = []
    for (site_id, m), arrs in arr_by_tc.items():
        deps = dep_by_tc.get((site_id, m))
        if not deps:
            continue
        for r1 in arrs:
            c1 = int(instance.route_truck_arr_cost[r1])
            for r2 in deps:
                save = c1 + int(instance.route_truck_dep_cost[r2])
                if save > 0:
                    pairs.append((r1, r2, site_id, save))
    if not pairs:
        return {}

    base_costs = _compute_scenario_base_costs(instance, x_map)
    dis = instance.scenario_disabled

    try:
        import gurobipy as gp
        from gurobipy import GRB

        mdl = gp.Model("reuse_exact")
        mdl.Params.OutputFlag = 0
        mdl.Params.TimeLimit = time_limit
        mdl.Params.MIPGap = 1e-6
        mdl.Params.Threads = 4

        z = mdl.addVar(lb=0.0, ub=float(base_costs.max()), vtype=GRB.CONTINUOUS)
        y_vars: list[Any] = []
        out_g: dict[int, list[Any]] = defaultdict(list)
        in_g: dict[int, list[Any]] = defaultdict(list)
        site_g: dict[int, list[Any]] = defaultdict(list)
        tie_terms: list[Any] = []

        for r1, r2, t_id, save in pairs:
            ub_k = float(min(x_map[r1], x_map[r2], int(instance.site_reutil[t_id])))
            v = mdl.addVar(lb=0.0, ub=ub_k, vtype=GRB.INTEGER)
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
            terms = [
                float(save) * y_vars[k]
                for k, (r1, r2, _t, save) in enumerate(pairs)
                if not dis[sc, r1] and not dis[sc, r2]
            ]
            mdl.addConstr(
                z + (gp.quicksum(terms) if terms else 0.0) >= float(base_costs[sc])
            )

        mdl.optimize()
        if mdl.SolCount > 0:
            y_map = {
                (r1, r2): int(round(float(y_vars[k].X)))
                for k, (r1, r2, _t, _save) in enumerate(pairs)
                if int(round(float(y_vars[k].X))) > 0
            }
            mdl.dispose()
            return y_map
        mdl.dispose()
    except Exception:
        pass

    # Repli LP continu HiGHS + plancher entier (rapide et sans risque de timeout).
    num_k = len(pairs)
    n_vars = num_k + 1
    z_idx = num_k
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[z_idx] = 1.0
    ub = np.empty(n_vars, dtype=np.float64)
    for k, (r1, r2, t_id, save) in enumerate(pairs):
        c_obj[k] = -1e-6 * float(save)
        ub[k] = float(min(x_map[r1], x_map[r2], int(instance.site_reutil[t_id])))
    ub[z_idx] = float(base_costs.max())

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    row_id = 0
    for grp, cap_fn in (
        ({r1: [k for k, p in enumerate(pairs) if p[0] == r1] for r1 in {p[0] for p in pairs}}, lambda k: float(x_map[k])),
        ({r2: [k for k, p in enumerate(pairs) if p[1] == r2] for r2 in {p[1] for p in pairs}}, lambda k: float(x_map[k])),
        ({t: [k for k, p in enumerate(pairs) if p[2] == t] for t in {p[2] for p in pairs}}, lambda k: float(instance.site_reutil[k])),
    ):
        for key, ks in grp.items():
            for k in ks:
                rows.append(row_id)
                cols.append(k)
                vals.append(1.0)
            rhs.append(cap_fn(key))
            row_id += 1
    for sc in range(instance.num_scenarios):
        rows.append(row_id)
        cols.append(z_idx)
        vals.append(-1.0)
        for k, (r1, r2, _t, save) in enumerate(pairs):
            if not dis[sc, r1] and not dis[sc, r2]:
                rows.append(row_id)
                cols.append(k)
                vals.append(-float(save))
        rhs.append(-float(base_costs[sc]))
        row_id += 1

    res = linprog(
        c=c_obj,
        A_ub=csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars)),
        b_ub=np.asarray(rhs, dtype=np.float64),
        bounds=[(0.0, float(ub[i])) for i in range(n_vars)],
        method="highs",
    )
    if res.success and res.x is not None:
        return {
            (r1, r2): int(np.floor(float(res.x[k]) + 1e-9))
            for k, (r1, r2, _t, _save) in enumerate(pairs)
            if int(np.floor(float(res.x[k]) + 1e-9)) > 0
        }
    return compute_optimal_reuse(instance, x_map)


def _select_smart_routes(
    instance: Instance,
    initial_sol: Solution | None,
    port_diverse_per_carrier: int = 2,
    extra_cheapest_per_flow: int = 1,
) -> set[int]:
    """Sélectionne un sous-réseau couvrant les 10 compagnies régulières + diversité portuaire."""
    selected: set[int] = set()
    dis = instance.scenario_disabled
    spot_m = instance.spot_carrier_id
    if initial_sol is not None:
        selected.update(int(r) for r, q in initial_sol.x.items() if q > 0)

    for fid in range(instance.num_flows):
        rs = [int(r) for r in instance.flow_routes[fid]]
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            selected.add(r_sp)
        reg_sorted = sorted(
            (r for r in rs if int(instance.route_carrier[r]) != spot_m),
            key=lambda r: int(instance.route_unit_cost[r]),
        )
        by_m: dict[int, list[int]] = defaultdict(list)
        for r in reg_sorted:
            by_m[int(instance.route_carrier[r])].append(r)
        for rlist in by_m.values():
            r0 = rlist[0]
            selected.add(r0)
            seen_p = {(int(instance.route_p_dep[r0]), int(instance.route_p_arr[r0]))}
            added = 1
            for r in rlist[1:]:
                if added >= port_diverse_per_carrier:
                    break
                pp = (int(instance.route_p_dep[r]), int(instance.route_p_arr[r]))
                if pp not in seen_p:
                    selected.add(r)
                    seen_p.add(pp)
                    added += 1
            for r in rlist:
                if not np.any(dis[:, r]):
                    selected.add(r)
                    break
        extra = 0
        for r in reg_sorted:
            if r not in selected:
                selected.add(r)
                extra += 1
                if extra >= extra_cheapest_per_flow:
                    break
    return selected


def _add_tight_e_links(
    model: Any,
    u: dict[int, Any],
    ev: Any,
    r_list: tuple[int, ...],
    instance: Instance,
    dis: np.ndarray,
    disaggregate_limit: int = 4,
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


def _build_diff_mip(
    instance: Instance, allowed_routes: set[int], reuse_factor: float = 0.90
) -> tuple[Any, dict[str, Any]]:
    """Construit le PLNE différentiel ultra-creux (c_nom, p_nom, m_nom ; Barrier ~3-10s)."""
    import gurobipy as gp
    from gurobipy import GRB

    model = gp.Model(f"diff_{instance.name}")
    num_s, num_f, num_m, num_p, num_t = (
        instance.num_scenarios, instance.num_flows, instance.num_carriers,
        instance.num_ports, instance.num_sites,
    )
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    active_list = sorted(allowed_routes)

    u: dict[int, Any] = {}
    x: dict[int, Any] = {}
    for r in active_list:
        n_f = int(instance.flow_n[int(instance.route_flow[r])])
        max_x = max(0, n_f - 1) if bool(np.any(dis[:, r])) else n_f
        u[r] = model.addVar(vtype=GRB.BINARY)
        x[r] = model.addVar(lb=0.0, ub=float(max_x), vtype=GRB.INTEGER)
        if max_x == 0:
            u[r].UB = 0.0
        else:
            model.addConstr(x[r] >= u[r])
            model.addConstr(x[r] <= max_x * u[r])

    flow_allowed: list[list[int]] = [[] for _ in range(num_f)]
    for r in active_list:
        flow_allowed[int(instance.route_flow[r])].append(r)
    for fid in range(num_f):
        n_f = int(instance.flow_n[fid])
        rs = flow_allowed[fid]
        if n_f <= 0 or not rs:
            continue
        model.addConstr(gp.quicksum(u[r] for r in rs) >= 1)
        model.addConstr(gp.quicksum(u[r] for r in rs) <= 2)
        model.addConstr(gp.quicksum(x[r] for r in rs) == n_f)

    flow_scen_diff: list[list[Any]] = [[None for _ in range(num_s)] for _ in range(num_f)]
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
            d_map = {}
            for r in surv:
                dv = model.addVar(lb=0.0, ub=max_d, vtype=GRB.CONTINUOUS)
                model.addConstr(x[r] + dv <= n_f * u[r])
                d_map[r] = dv
            model.addConstr(gp.quicksum(d_map.values()) == gp.quicksum(x[r] for r in failed))
            res_p = (failed, d_map)
            pat_cache[failed] = res_p
            flow_scen_diff[fid][sc] = res_p

    c_nom = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
    model.addConstr(c_nom == gp.quicksum(int(instance.route_unit_cost[r]) * x[r] for r in active_list))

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

    p_nom = {}
    for p in range(num_p):
        if p_nom_t[p]:
            v = model.addVar(lb=0.0, ub=float(instance.port_manut[p]), vtype=GRB.CONTINUOUS)
            model.addConstr(v == gp.quicksum(p_nom_t[p]))
            p_nom[p] = v

    m_nom, w_nom = {}, {}
    for m in range(num_m):
        if m_nom_t[m]:
            v = model.addVar(lb=0.0, ub=float(instance.carrier_trans[m]), vtype=GRB.CONTINUOUS)
            model.addConstr(v == gp.quicksum(m_nom_t[m]))
            m_nom[m] = v
        if m != spot_m:
            w_nom[m] = model.addVar(vtype=GRB.BINARY)

    e0: dict[tuple[int, int], Any] = {}
    mt_dead: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (m, t), r_list in routes_by_mt.items():
        rt = tuple(r_list)
        ev = model.addVar(vtype=GRB.BINARY)
        _add_tight_e_links(model, u, ev, rt, instance, dis)
        e0[(m, t)] = ev
        for sc in range(num_s):
            if all(dis[sc, r] for r in rt):
                mt_dead[sc].append((m, t))

    fix_terms = []
    for m in range(num_m):
        if m == spot_m or m not in m_nom:
            continue
        model.addConstr(m_nom[m] <= int(instance.carrier_trans[m]) * w_nom[m])
        min_req = int(instance.carrier_min_trans_int[m])
        if min_req > 0:
            model.addConstr(m_nom[m] >= min_req * w_nom[m])
        es = [e0[(m, t)] for t in range(num_t) if (m, t) in e0]
        if es:
            model.addConstr(gp.quicksum(es) <= int(instance.carrier_max_sites[m]) * w_nom[m])
            for ev in es:
                model.addConstr(ev <= w_nom[m])
            c_fix = int(instance.carrier_fixed_cost[m])
            if c_fix > 0:
                fix_terms.append(c_fix * gp.quicksum(es))
    fix_nom = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
    model.addConstr(fix_nom == gp.quicksum(fix_terms))

    reuse_terms = []
    for t in (t for t in range(num_t) if int(instance.site_reutil[t]) > 0):
        cap_t = int(instance.site_reutil[t])
        site_k = []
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
            qas, qds = [], []
            for p, rl in arr_p.items():
                v = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                model.addConstr(v <= gp.quicksum(x[r] for r in rl))
                qas.append(v)
                reuse_terms.append(int(instance.truck_cost[t, p]) * v)
            for p, rl in dep_p.items():
                v = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                model.addConstr(v <= gp.quicksum(x[r] for r in rl))
                qds.append(v)
                reuse_terms.append(int(instance.truck_cost[t, p]) * v)
            model.addConstr(gp.quicksum(qas) == k_tm)
            model.addConstr(gp.quicksum(qds) == k_tm)
        if site_k:
            model.addConstr(gp.quicksum(site_k) <= cap_t)
    reuse_nom = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
    model.addConstr(reuse_nom == gp.quicksum(reuse_terms))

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
                model.addConstr(p_nom[p] + gp.quicksum(terms) <= int(instance.port_manut[p]))
        for m, terms in m_diff.items():
            if m not in m_nom:
                continue
            load_s = m_nom[m] + gp.quicksum(terms)
            if m == spot_m:
                model.addConstr(load_s <= int(instance.carrier_trans[m]))
                continue
            surv_m = tuple(r for r in routes_by_m[m] if not dis[sc, r])
            w_sm = w_nom[m] if len(surv_m) == len(routes_by_m[m]) else model.addVar(vtype=GRB.BINARY)
            if w_sm is not w_nom[m]:
                model.addConstr(w_sm <= w_nom[m])
            model.addConstr(load_s <= int(instance.carrier_trans[m]) * w_sm)
            min_req = int(instance.carrier_min_trans_int[m])
            if min_req > 0:
                model.addConstr(load_s >= min_req * w_sm)
        dead_fix = [
            -int(instance.carrier_fixed_cost[m]) * e0[(m, t)]
            for (m, t) in mt_dead[sc]
            if int(instance.carrier_fixed_cost[m]) > 0
        ]
        model.addConstr(
            z >= c_nom + gp.quicksum(c_diff) + fix_nom + gp.quicksum(dead_fix) - reuse_factor * reuse_nom
        )

    model.update()
    return model, {"routes": active_list, "u": u, "x": x, "e0": e0, "w_nom": w_nom}


def _build_exact_stage_b_model(
    instance: Instance, initial_x: dict[int, int]
) -> tuple[Any, dict[str, Any]]:
    """Construit le PLNE exact complet (4 407 routes, e_scen resserré, réutilisation par scénario)."""
    import gurobipy as gp
    from gurobipy import GRB

    model = gp.Model(f"exact_b_{instance.name}")
    num_s, num_f, num_m, num_p, num_t = (
        instance.num_scenarios, instance.num_flows, instance.num_carriers,
        instance.num_ports, instance.num_sites,
    )
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    routes = list(range(instance.num_routes))

    u: dict[int, Any] = {}
    x: dict[int, Any] = {}
    for r in routes:
        n_f = int(instance.flow_n[int(instance.route_flow[r])])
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
        rs = [int(r) for r in instance.flow_routes[fid]]
        if n_f <= 0 or not rs:
            continue
        model.addConstr(gp.quicksum(u[r] for r in rs) >= 1)
        model.addConstr(gp.quicksum(u[r] for r in rs) <= 2)
        model.addConstr(gp.quicksum(x[r] for r in rs) == n_f)

    flow_scen_expr: list[list[dict[int, Any]]] = [[{} for _ in range(num_s)] for _ in range(num_f)]
    for fid in range(num_f):
        n_f = int(instance.flow_n[fid])
        rs = [int(r) for r in instance.flow_routes[fid]]
        if n_f <= 0 or not rs:
            continue
        pat_cache: dict[tuple[int, ...], dict[int, Any]] = {}
        max_d = float(max(0, n_f - 1))
        for sc in range(num_s):
            failed = tuple(r for r in rs if dis[sc, r])
            if not failed:
                flow_scen_expr[fid][sc] = {r: x[r] for r in rs}
                continue
            cached = pat_cache.get(failed)
            if cached is not None:
                flow_scen_expr[fid][sc] = cached
                continue
            fset = set(failed)
            surv = [r for r in rs if r not in fset]
            model.addConstr(gp.quicksum(u[r] for r in surv) >= 1)
            pmap: dict[int, Any] = {}
            deltas: list[Any] = []
            for r in surv:
                dv = model.addVar(lb=0.0, ub=max_d, vtype=GRB.CONTINUOUS)
                model.addConstr(x[r] + dv <= n_f * u[r])
                deltas.append(dv)
                pmap[r] = x[r] + dv
            model.addConstr(gp.quicksum(deltas) == gp.quicksum(x[r] for r in failed))
            pat_cache[failed] = pmap
            flow_scen_expr[fid][sc] = pmap

    routes_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
    routes_by_m: list[list[int]] = [[] for _ in range(num_m)]
    for r in routes:
        m = int(instance.route_carrier[r])
        routes_by_m[m].append(r)
        if m != spot_m:
            td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
            routes_by_mt[(m, td)].append(r)
            if ta != td:
                routes_by_mt[(m, ta)].append(r)

    e_scen: dict[tuple[int, int, int], Any] = {}
    e_var_routes: list[tuple[Any, tuple[int, ...]]] = []
    for (m, t), r_list in routes_by_mt.items():
        all_t = tuple(r_list)
        e0 = model.addVar(vtype=GRB.BINARY)
        _add_tight_e_links(model, u, e0, all_t, instance, dis)
        e_var_routes.append((e0, all_t))
        cache_mt: dict[tuple[int, ...], Any] = {all_t: e0}
        for sc in range(num_s):
            surv = tuple(r for r in all_t if not dis[sc, r])
            if not surv:
                continue
            ev = cache_mt.get(surv)
            if ev is None:
                ev = model.addVar(vtype=GRB.BINARY)
                model.addConstr(ev <= e0)
                _add_tight_e_links(model, u, ev, surv, instance, dis)
                cache_mt[surv] = ev
                e_var_routes.append((ev, surv))
            e_scen[(sc, m, t)] = ev

    w_nom = {m: model.addVar(vtype=GRB.BINARY) for m in range(num_m) if m != spot_m}
    w_var_routes: list[tuple[Any, tuple[int, ...]]] = [
        (w_nom[m], tuple(routes_by_m[m])) for m in w_nom
    ]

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
            all_a = [r for rl in arr_p.values() for r in rl]
            all_d = [r for rl in dep_p.values() for r in rl]
            cache_s = {(tuple(all_a), tuple(all_d)): gp.quicksum(nom_t)}
            for sc in range(num_s):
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
                        vs = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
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
                        vs = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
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
        p_t: list[list[Any]] = [[] for _ in range(num_p)]
        m_t: list[list[Any]] = [[] for _ in range(num_m)]
        v_t: list[Any] = []
        for fid in range(num_f):
            for r, xe in flow_scen_expr[fid][sc].items():
                p_t[int(instance.route_p_dep[r])].append(xe)
                p_t[int(instance.route_p_arr[r])].append(xe)
                m_t[int(instance.route_carrier[r])].append(xe)
                v_t.append(int(instance.route_unit_cost[r]) * xe)
        for p in range(num_p):
            if p_t[p]:
                model.addConstr(gp.quicksum(p_t[p]) <= int(instance.port_manut[p]))
        f_t: list[Any] = []
        for m in range(num_m):
            if not m_t[m]:
                continue
            load_e = gp.quicksum(m_t[m])
            if m == spot_m:
                model.addConstr(load_e <= int(instance.carrier_trans[m]))
                continue
            surv_m = tuple(r for r in routes_by_m[m] if not dis[sc, r])
            if len(surv_m) == len(routes_by_m[m]):
                w_sm = w_nom[m]
            else:
                w_sm = model.addVar(vtype=GRB.BINARY)
                model.addConstr(w_sm <= w_nom[m])
                w_var_routes.append((w_sm, surv_m))
            model.addConstr(load_e <= int(instance.carrier_trans[m]) * w_sm)
            min_req = int(instance.carrier_min_trans_int[m])
            if min_req > 0:
                model.addConstr(load_e >= min_req * w_sm)
            evs = [e_scen[(sc, m, t)] for t in range(num_t) if (sc, m, t) in e_scen]
            if evs:
                model.addConstr(gp.quicksum(evs) <= int(instance.carrier_max_sites[m]) * w_sm)
                for ev in evs:
                    model.addConstr(ev <= w_sm)
                c_fix = int(instance.carrier_fixed_cost[m])
                if c_fix > 0:
                    f_t.append(c_fix * gp.quicksum(evs))
        model.addConstr(z >= gp.quicksum(v_t) + gp.quicksum(f_t) - gp.quicksum(scen_reuse[sc]))

    handles = {
        "routes": routes, "u": u, "x": x,
        "e_var_routes": e_var_routes, "w_var_routes": w_var_routes,
    }
    _apply_complete_mipstart(handles, initial_x)
    model.update()
    return model, handles


def _apply_complete_mipstart(handles: dict[str, Any], x_map: dict[int, int]) -> None:
    """Renseigne tous les binaires ``(u, x, e0, e_scen, w_nom, w_sm)`` pour acceptation immédiate."""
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
            c = int(instance.route_unit_cost[r1]) * n_f
            is_sp = int(instance.route_carrier[r1]) == instance.spot_carrier_id
        else:
            (r1, q1), (r2, q2) = act[0], act[1]
            if dis[r1]:
                c, is_sp = int(instance.route_unit_cost[r2]) * n_f, int(instance.route_carrier[r2]) == instance.spot_carrier_id
            elif dis[r2]:
                c, is_sp = int(instance.route_unit_cost[r1]) * n_f, int(instance.route_carrier[r1]) == instance.spot_carrier_id
            else:
                c = int(instance.route_unit_cost[r1]) * q1 + int(instance.route_unit_cost[r2]) * q2
                is_sp = (
                    int(instance.route_carrier[r1]) == instance.spot_carrier_id
                    or int(instance.route_carrier[r2]) == instance.spot_carrier_id
                )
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


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
) -> None:
    """Exécute le Basin-Breaker global différentiel guidé par LP puis le polissage Stage B."""
    from gurobipy import GRB

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cur_sol, cur_cost = manager.load_best_with_cost()
    spot_m = instance.spot_carrier_id
    threads = 12
    global_budget = max(30.0, time_limit * 0.60)
    reuse_f = 0.72 if instance.name == "reliability" else (0.90 if instance.name == "strikes" else 0.98)

    # =========================================================================
    # ÉTAGE 1 : X-Ray LP différentiel + PLNE global guidé par LP (VarHint + NoRel)
    # =========================================================================
    wide_routes = _select_smart_routes(instance, cur_sol, port_diverse_per_carrier=2, extra_cheapest_per_flow=1)
    m_lp, h_lp = _build_diff_mip(instance, wide_routes, reuse_factor=reuse_f)
    for v in m_lp.getVars():
        if v.VType != GRB.CONTINUOUS:
            v.VType = GRB.CONTINUOUS
    m_lp.Params.OutputFlag = 0
    m_lp.Params.Method = 2
    m_lp.Params.Threads = threads
    m_lp.optimize()

    u_lp = {r: float(h_lp["u"][r].X) for r in h_lp["routes"]}
    e0_lp = {k: float(v.X) for k, v in h_lp["e0"].items()}
    w_lp = {m: float(v.X) for m, v in h_lp["w_nom"].items()}
    vol_lp = np.zeros(instance.num_carriers)
    for r in h_lp["routes"]:
        vol_lp[int(instance.route_carrier[r])] += float(h_lp["x"][r].X)
    m_lp.dispose()

    strong_c = {
        m for m in range(instance.num_carriers)
        if m != spot_m and vol_lp[m] >= max(250.0, 0.40 * float(instance.carrier_min_trans_int[m]))
    }
    pruned = {r for r, uv in u_lp.items() if uv > 1e-4}
    for fid in range(instance.num_flows):
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            pruned.add(r_sp)
        seen_m: set[int] = set()
        for r in sorted(
            (int(r) for r in instance.flow_routes[fid] if int(instance.route_carrier[r]) in strong_c),
            key=lambda r: int(instance.route_unit_cost[r]),
        ):
            cm = int(instance.route_carrier[r])
            if cm not in seen_m:
                pruned.add(r)
                seen_m.add(cm)

    use_ws = instance.num_scenarios < 25 and cur_sol is not None
    if use_ws and cur_sol is not None:
        pruned.update(int(r) for r, q in cur_sol.x.items() if q > 0)

    m_mip, h = _build_diff_mip(instance, pruned, reuse_factor=reuse_f)
    for m_id, wv in h["w_nom"].items():
        wv.BranchPriority = 100
        if vol_lp[m_id] < 100.0:
            wv.UB = 0.0
        elif vol_lp[m_id] >= 1.25 * float(instance.carrier_min_trans_int[m_id]):
            wv.VarHintVal = 1.0
            wv.VarHintPri = 2
            if not use_ws and cur_sol is not None:
                cur_m_vol = sum(q for r, q in cur_sol.x.items() if int(instance.route_carrier[r]) == m_id)
                if cur_m_vol == 0:
                    wv.LB = 1.0
        else:
            wv.VarHintVal = 1.0 if w_lp.get(m_id, 0.0) > 0.4 else 0.0
            wv.VarHintPri = 1

    for (m_id, t_id), ev in h["e0"].items():
        ev.BranchPriority = 50
        vl = e0_lp.get((m_id, t_id), 0.0)
        if vl > 0.35:
            ev.VarHintVal, ev.VarHintPri = 1.0, 1
        elif vl < 1e-4:
            ev.VarHintVal, ev.VarHintPri = 0.0, 1

    if use_ws and cur_sol is not None:
        active_pos = {int(r) for r, q in cur_sol.x.items() if q > 0}
        for r in h["routes"]:
            q = int(cur_sol.x.get(r, 0))
            h["u"][r].Start = 1.0 if q > 0 else 0.0
            h["x"][r].Start = float(q)
        for (m_id, t_id), ev in h["e0"].items():
            ev.Start = 1.0 if any(
                int(instance.route_carrier[r]) == m_id
                and (int(instance.route_t_dep[r]) == t_id or int(instance.route_t_arr[r]) == t_id)
                for r in active_pos
            ) else 0.0
        for m_id, wv in h["w_nom"].items():
            wv.Start = 1.0 if any(int(instance.route_carrier[r]) == m_id for r in active_pos) else 0.0

    m_mip.Params.OutputFlag = 0
    m_mip.Params.Method = 2
    m_mip.Params.MIPFocus = 1
    m_mip.Params.Heuristics = 0.45
    if not use_ws:
        m_mip.Params.NoRelHeurTime = min(30.0, global_budget * 0.25)
    m_mip.Params.RINS = 10
    m_mip.Params.Cuts = 1
    m_mip.Params.Seed = int(seed)
    m_mip.Params.Threads = threads
    m_mip.Params.TimeLimit = max(15.0, global_budget - (time.perf_counter() - t0))

    rlist = h["routes"]
    x_list = [h["x"][r] for r in rlist]
    best_basin: list[Any] = [None, float("inf")]

    def cb(cbm: Any, where: int) -> None:
        if where == GRB.Callback.MIPSOL:
            obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
            if obj < best_basin[1] + 2_000_000.0:
                vals = cbm.cbGetSolution(x_list)
                xm = {rlist[i]: int(round(v)) for i, v in enumerate(vals) if v > 0.5}
                ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.0)
                sol_c = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, sol_c)
                if chk.feasible:
                    if chk.cost < best_basin[1]:
                        best_basin[0], best_basin[1] = xm, chk.cost
                    manager.submit(sol_c, solver_name="finisher")

    m_mip.optimize(cb)
    if m_mip.SolCount > 0:
        xm = {rlist[i]: int(round(float(v.X))) for i, v in enumerate(x_list) if float(v.X) > 0.5}
        ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.5)
        sol_c = Solution(x=xm, y=ym)
        chk = manager.adapter.check_solution(instance, sol_c)
        if chk.feasible and chk.cost < best_basin[1]:
            best_basin[0], best_basin[1] = xm, chk.cost
        manager.submit(sol_c, solver_name="finisher")
    m_mip.dispose()

    # =========================================================================
    # ÉTAGE 2 : Polissage exact Fix-and-Optimize sur les 4 407 routes complètes
    # =========================================================================
    cur_sol, cur_cost = manager.load_best_with_cost()
    if best_basin[0] is not None and (cur_sol is None or best_basin[1] <= cur_cost * 1.03):
        seed_x, seed_c = dict(best_basin[0]), float(best_basin[1])
    elif cur_sol is not None:
        seed_x, seed_c = dict(cur_sol.x), float(cur_cost)
    else:
        return

    if time_limit - (time.perf_counter() - t0) <= 10.0:
        return

    model_b, h_b = _build_exact_stage_b_model(instance, seed_x)
    u_b, x_b, routes_b = h_b["u"], h_b["x"], h_b["routes"]
    x_b_list = [x_b[r] for r in routes_b]
    orig_u = {r: (u_b[r].LB, u_b[r].UB) for r in routes_b}
    orig_x = {r: (x_b[r].LB, x_b[r].UB) for r in routes_b}

    model_b.Params.OutputFlag = 0
    model_b.Params.MIPFocus = 1
    model_b.Params.StartNodeLimit = 5
    model_b.Params.Threads = threads
    model_b.Params.Seed = int(seed)

    num_f = instance.num_flows
    it, stagnant = 0, 0
    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 4.0:
            break
        mode = it % 6
        window = 85 if stagnant < 2 else 115
        if mode == 0:
            free_f = set(_worst_scenario_flows(instance, seed_x)[:window])
        elif mode == 1:
            hot = _bottleneck_port_flows(instance, seed_x)
            if len(hot) < window:
                hot.extend(f for f in _worst_scenario_flows(instance, seed_x) if f not in hot)
            free_f = set(hot[:window])
        elif mode == 2:
            low_d = _low_density_carrier_flows(instance, seed_x)
            free_f = set(rng.choice(low_d, size=window, replace=False).tolist() if len(low_d) > window else low_d)
        elif mode == 3:
            cm = set(rng.choice(instance.num_carriers, size=min(3, instance.num_carriers), replace=False).tolist()) | {spot_m}
            cands = list({int(instance.route_flow[r]) for r in seed_x if int(instance.route_carrier[r]) in cm})
            free_f = set(rng.choice(cands, size=window, replace=False).tolist() if len(cands) > window else cands)
        elif mode == 4:
            reutil_s = [t for t in range(instance.num_sites) if instance.site_reutil[t] > 0]
            sel_s = set(rng.choice(reutil_s, size=min(5, len(reutil_s)), replace=False).tolist())
            cands = [f for f in range(num_f) if int(instance.flow_t_dep[f]) in sel_s or int(instance.flow_t_arr[f]) in sel_s]
            free_f = set(rng.choice(cands, size=window, replace=False).tolist() if len(cands) > window else cands)
        else:
            free_f = set(rng.choice(num_f, size=min(window, num_f), replace=False).tolist())

        if not free_f:
            it += 1
            continue

        for r in routes_b:
            fid = int(instance.route_flow[r])
            qty = int(seed_x.get(r, 0))
            if fid in free_f:
                u_b[r].LB, u_b[r].UB = orig_u[r]
                x_b[r].LB, x_b[r].UB = orig_x[r]
            else:
                uv = 1.0 if qty > 0 else 0.0
                u_b[r].LB, u_b[r].UB = uv, uv
                x_b[r].LB, x_b[r].UB = float(qty), float(qty)
        _apply_complete_mipstart(h_b, seed_x)

        model_b.Params.TimeLimit = min(14.0 if stagnant < 2 else 20.0, rem)
        model_b.optimize()

        improved = False
        if model_b.SolCount > 0 and model_b.ObjVal < seed_c - 50.0:
            xm = {routes_b[i]: int(round(float(v.X))) for i, v in enumerate(x_b_list) if float(v.X) > 0.5}
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.2)
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible and chk.cost < seed_c - 1.0:
                seed_x, seed_c, improved = xm, chk.cost, True
                manager.submit(cand, solver_name="finisher")
        stagnant = 0 if improved else stagnant + 1
        it += 1

    model_b.dispose()
