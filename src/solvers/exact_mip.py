"""Solveur exact PLNE Gurobi + Fix-and-Optimize ultra-creux pour KIRO 2026.

Formulation linéaire compacte et borne duale 100 % valide :
1. Linéarisation exacte du reroutage en incréments ``delta_r^s = x_r^s - x_r >= 0``
   dédupliquée par motif de pannes ``D_f(s)`` : force exactement ``x_r^s in {0, x_r, n_f}``.
2. Compression des échanges ``e_{m,t}^s`` binaires par flux, resserrée sur ``e_nom``
   par cliques exactes (sans facteur 2) pour renforcer la borne duale LP/MIP.
3. Relaxation séparable valide des réutilisations par ``(site, compagnie, port)``,
   couplée à une récupération entière exacte de ``y`` (Gurobi ou LP + glouton + HiGHS).
4. MIPStart complet ``(u, x, e_nom, e_scen, w_nom, w_sm)`` et Fix-and-Optimize pire-cas.
"""

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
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
            f_r1[fid] = f_r2[fid] = rs[pos[0]]
            f_x1[fid] = xs[pos[0]]
        if pos.size == 2:
            f_r2[fid], f_x2[fid] = rs[pos[1]], xs[pos[1]]

    fail1 = instance.scenario_disabled[:, f_r1]
    fail2 = instance.scenario_disabled[:, f_r2]
    two = (f_x1 > 0) & (f_x2 > 0)
    n_mat = np.broadcast_to(instance.flow_n[None, :], (num_s, num_f))
    xs1 = np.where(two[None, :], np.where(fail1, 0, np.where(fail2, n_mat, f_x1[None, :])), f_x1[None, :])
    xs2 = np.where(two[None, :], np.where(fail2, 0, np.where(fail1, n_mat, f_x2[None, :])), 0)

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


def solve_exact_reuse_for_x(
    instance: Instance, x_map: dict[int, int], time_limit: float = 1.5
) -> dict[tuple[int, int], int]:
    """Résout le PLNE entier Min-Max de réutilisation ``y`` pour ``x`` fixé (Gurobi ou HiGHS)."""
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
    num_k, num_s, dis = len(pairs), instance.num_scenarios, instance.scenario_disabled
    t_start = time.perf_counter()

    # 1. Essai Gurobi MILP si disponible sans erreur de licence.
    try:
        import gurobipy as gp
        from gurobipy import GRB

        mdl = gp.Model("reuse_exact")
        try:
            mdl.Params.OutputFlag = 0
            mdl.Params.Threads = 4
            mdl.Params.TimeLimit = time_limit
            mdl.Params.MIPGap = 1e-6
            z_var = mdl.addVar(lb=0.0, ub=float(base_costs.max()), vtype=GRB.CONTINUOUS)
            out_g: dict[int, list[Any]] = defaultdict(list)
            in_g: dict[int, list[Any]] = defaultdict(list)
            site_g: dict[int, list[Any]] = defaultdict(list)
            y_vars, tie_terms = [], []
            for r1, r2, t_id, save in pairs:
                ub_k = float(min(x_map[r1], x_map[r2], int(instance.site_reutil[t_id])))
                v = mdl.addVar(lb=0.0, ub=ub_k, vtype=GRB.INTEGER)
                y_vars.append(v)
                out_g[r1].append(v)
                in_g[r2].append(v)
                site_g[t_id].append(v)
                tie_terms.append((-1e-6 * float(save)) * v)
            mdl.setObjective(z_var + gp.quicksum(tie_terms), GRB.MINIMIZE)
            for grp, lim_fn in ((out_g, lambda k: x_map[k]), (in_g, lambda k: x_map[k]), (site_g, lambda k: int(instance.site_reutil[k]))):
                for key_id, vs in grp.items():
                    mdl.addConstr(gp.quicksum(vs) <= float(lim_fn(key_id)))
            for sc in range(num_s):
                alive_t = [float(sv) * y_vars[k] for k, (r1, r2, _t, sv) in enumerate(pairs) if not dis[sc, r1] and not dis[sc, r2]]
                mdl.addConstr(z_var + gp.quicksum(alive_t) >= float(base_costs[sc]) if alive_t else z_var >= float(base_costs[sc]))
            mdl.optimize()
            if mdl.SolCount > 0:
                return {(r1, r2): int(round(float(y_vars[k].X))) for k, (r1, r2, _t, _s) in enumerate(pairs) if float(y_vars[k].X) > 0.5}
        finally:
            mdl.dispose()
    except Exception:
        pass

    # 2. Repli HiGHS : LP continu -> floor + complétion gloutonne -> MILP sur scénarios actifs.
    n_vars, z_idx = num_k + 1, num_k
    p_r1 = np.asarray([p[0] for p in pairs], dtype=np.int64)
    p_r2 = np.asarray([p[1] for p in pairs], dtype=np.int64)
    p_t = np.asarray([p[2] for p in pairs], dtype=np.int64)
    p_save = np.asarray([p[3] for p in pairs], dtype=np.int64)
    p_ub = np.asarray([min(x_map[r1], x_map[r2], int(instance.site_reutil[t_id])) for r1, r2, t_id, _ in pairs], dtype=np.int64)
    pair_idx = {(int(p_r1[k]), int(p_r2[k])): k for k in range(num_k)}

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[z_idx] = 1.0
    c_obj[:num_k] = -1e-6 * p_save.astype(np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.append(p_ub.astype(np.float64), float(base_costs.max()))

    out_g_idx: dict[int, list[int]] = defaultdict(list)
    in_g_idx: dict[int, list[int]] = defaultdict(list)
    site_g_idx: dict[int, list[int]] = defaultdict(list)
    for k, (r1, r2, t_id, _) in enumerate(pairs):
        out_g_idx[r1].append(k)
        in_g_idx[r2].append(k)
        site_g_idx[t_id].append(k)
    cap_constraints: list[tuple[list[int], int]] = (
        [(ks, x_map[r1]) for r1, ks in out_g_idx.items()]
        + [(ks, x_map[r2]) for r2, ks in in_g_idx.items()]
        + [(ks, int(instance.site_reutil[t_id])) for t_id, ks in site_g_idx.items()]
    )
    cap_rows, cap_cols, cap_vals, cap_rhs = [], [], [], []
    for row_id, (ks, lim) in enumerate(cap_constraints):
        cap_rows.extend([row_id] * len(ks))
        cap_cols.extend(ks)
        cap_vals.extend([1.0] * len(ks))
        cap_rhs.append(float(lim))

    alive = (~dis[:, p_r1]) & (~dis[:, p_r2])
    alive_save = np.where(alive, p_save[None, :], 0).astype(np.int64)

    def _build_mat(scen_indices: list[int] | range) -> tuple[csc_matrix, np.ndarray]:
        rows, cols, vals, rhs = list(cap_rows), list(cap_cols), list(cap_vals), list(cap_rhs)
        rid = len(cap_constraints)
        for sc in scen_indices:
            rows.append(rid)
            cols.append(z_idx)
            vals.append(-1.0)
            for k in np.flatnonzero(alive[sc]):
                rows.append(rid)
                cols.append(int(k))
                vals.append(-float(p_save[k]))
            rhs.append(-float(base_costs[sc]))
            rid += 1
        return csc_matrix((vals, (rows, cols)), shape=(rid, n_vars)), np.asarray(rhs, dtype=np.float64)

    def _repair_and_check(y_vec: np.ndarray) -> np.ndarray:
        y_out = np.clip(y_vec, 0, p_ub).copy()
        for ks, lim in cap_constraints:
            excess = int(y_out[ks].sum()) - lim
            for k in ks:
                if excess <= 0:
                    break
                dec = min(excess, int(y_out[k]))
                y_out[k] -= dec
                excess -= dec
        return y_out

    def _eval_y(y_vec: np.ndarray) -> tuple[int, int]:
        return int((base_costs - (alive_save @ y_vec)).max()), -int(np.dot(p_save, y_vec))

    mat_full, rhs_full = _build_mat(range(num_s))
    lp_res = linprog(
        c=c_obj, A_ub=mat_full, b_ub=rhs_full, bounds=list(zip(lb, ub)),
        method="highs", options={"time_limit": min(0.5, max(0.1, time_limit * 0.35))},
    )
    if lp_res.success and lp_res.x is not None:
        y_greedy = _repair_and_check(np.floor(np.clip(lp_res.x[:num_k], 0.0, ub[:num_k]) + 1e-9).astype(np.int64))
        z_lp = float(lp_res.x[z_idx])
        lp_scen_cost = base_costs - (alive_save @ lp_res.x[:num_k])
    else:
        y_greedy = np.zeros(num_k, dtype=np.int64)
        z_lp = 0.0
        lp_scen_cost = base_costs.astype(np.float64)

    # Complétion gloutonne sur capacités résiduelles en ciblant le scénario pire-cas.
    rem_out = {r1: x_map[r1] - int(y_greedy[ks].sum()) for r1, ks in out_g_idx.items()}
    rem_in = {r2: x_map[r2] - int(y_greedy[ks].sum()) for r2, ks in in_g_idx.items()}
    rem_site = {t_id: int(instance.site_reutil[t_id]) - int(y_greedy[ks].sum()) for t_id, ks in site_g_idx.items()}
    cur_costs = base_costs - (alive_save @ y_greedy)
    while True:
        worst_sc = int(np.argmax(cur_costs))
        worst_c = int(cur_costs[worst_sc])
        best_k, best_cap, best_rank = -1, 0, (-1, -1)
        for k in np.flatnonzero(alive[worst_sc]):
            k_i = int(k)
            cap_k = min(rem_out[int(p_r1[k_i])], rem_in[int(p_r2[k_i])], rem_site[int(p_t[k_i])], int(p_ub[k_i] - y_greedy[k_i]))
            if cap_k > 0:
                sv = int(p_save[k_i])
                rk = (int(np.sum(alive[:, k_i] & (cur_costs >= worst_c - sv))), sv)
                if rk > best_rank:
                    best_rank, best_k, best_cap = rk, k_i, cap_k
        if best_k < 0:
            break
        sv = int(p_save[best_k])
        other = ~alive[:, best_k]
        take = min(best_cap, max(1, (worst_c - int(cur_costs[other].max()) + sv - 1) // sv)) if np.any(other) else best_cap
        y_greedy[best_k] += take
        rem_out[int(p_r1[best_k])] -= take
        rem_in[int(p_r2[best_k])] -= take
        rem_site[int(p_t[best_k])] -= take
        cur_costs -= alive_save[:, best_k] * take

    for k_i in np.argsort(-p_save):
        k_i = int(k_i)
        cap_k = min(rem_out[int(p_r1[k_i])], rem_in[int(p_r2[k_i])], rem_site[int(p_t[k_i])], int(p_ub[k_i] - y_greedy[k_i]))
        if cap_k > 0:
            y_greedy[k_i] += cap_k
            rem_out[int(p_r1[k_i])] -= cap_k
            rem_in[int(p_r2[k_i])] -= cap_k
            rem_site[int(p_t[k_i])] -= cap_k

    best_y, best_score = y_greedy, _eval_y(y_greedy)
    nom_dict = compute_optimal_reuse(instance, x_map)
    if nom_dict:
        y_nom = np.zeros(num_k, dtype=np.int64)
        for pair, qty in nom_dict.items():
            if pair in pair_idx and qty > 0:
                y_nom[pair_idx[pair]] = int(qty)
        y_nom = _repair_and_check(y_nom)
        if _eval_y(y_nom) < best_score:
            best_y, best_score = y_nom, _eval_y(y_nom)

    # Sélectionne les scénarios potentiellement actifs pour le MILP HiGHS (+ coupes paresseuses).
    if lp_res.success and lp_res.x is not None:
        margin = max(100.0, 2.0 * max(0.0, float(best_score[0]) - z_lp))
        cand_sc = [sc for sc in range(num_s) if base_costs[sc] >= z_lp - 1e-6 and lp_scen_cost[sc] >= z_lp - margin]
        if not cand_sc:
            cand_sc = [int(sc) for sc in np.argsort(-lp_scen_cost)[: min(15, num_s)]]
        elif len(cand_sc) > 50:
            cand_sc = sorted(cand_sc, key=lambda sc: float(lp_scen_cost[sc]), reverse=True)[:50]
    else:
        cand_sc = [int(sc) for sc in np.argsort(-base_costs)[: min(30, num_s)]]

    integrality = np.ones(n_vars, dtype=np.int8)
    integrality[z_idx] = 0
    active_set, active_list = set(cand_sc), list(cand_sc)
    for _ in range(3):
        rem_tl = time_limit - (time.perf_counter() - t_start)
        if rem_tl <= 0.05:
            break
        mat_red, rhs_red = _build_mat(active_list)
        res = milp(
            c=c_obj, integrality=integrality, bounds=Bounds(lb, ub),
            constraints=LinearConstraint(mat_red, -np.inf, rhs_red),
            options={"time_limit": rem_tl, "mip_rel_gap": 1e-6},
        )
        if not res.success or res.x is None:
            break
        y_milp = _repair_and_check(np.round(np.clip(res.x[:num_k], 0.0, ub[:num_k])).astype(np.int64))
        m_score = _eval_y(y_milp)
        if m_score < best_score:
            best_y, best_score = y_milp, m_score
        worst_sc = int(np.argmax(base_costs - (alive_save @ y_milp)))
        if worst_sc in active_set or float((base_costs - (alive_save @ y_milp))[worst_sc]) <= float(res.x[z_idx]) + 1.0:
            break
        active_set.add(worst_sc)
        active_list.append(worst_sc)

    return {(r1, r2): int(best_y[k]) for k, (r1, r2, _t, _s) in enumerate(pairs) if best_y[k] > 0}


def _worst_scenario_flows(instance: Instance, x_map: dict[int, int]) -> list[int]:
    """Renvoie les flux classés par coût décroissant dans le scénario pire-cas courant."""
    worst_sc = int(np.argmax(_compute_scenario_base_costs(instance, x_map)))
    dis = instance.scenario_disabled[worst_sc]
    flow_costs: list[tuple[int, int]] = []
    for fid in range(instance.num_flows):
        act = [(int(r), int(x_map[int(r)])) for r in instance.flow_routes[fid] if x_map.get(int(r), 0) > 0]
        if not act:
            continue
        n_f = int(instance.flow_n[fid])
        if len(act) == 1:
            r1 = act[0][0]
            c = int(instance.route_unit_cost[r1]) * n_f
            is_spot = int(instance.route_carrier[r1]) == instance.spot_carrier_id
        else:
            (r1, q1), (r2, q2) = act[0], act[1]
            if dis[r1] or dis[r2]:
                surv_r = r2 if dis[r1] else r1
                c = int(instance.route_unit_cost[surv_r]) * n_f
                is_spot = int(instance.route_carrier[surv_r]) == instance.spot_carrier_id
            else:
                c = int(instance.route_unit_cost[r1]) * q1 + int(instance.route_unit_cost[r2]) * q2
                is_spot = instance.spot_carrier_id in (int(instance.route_carrier[r1]), int(instance.route_carrier[r2]))
        flow_costs.append((c * (2 if is_spot else 1), fid))
    flow_costs.sort(reverse=True)
    return [fid for _, fid in flow_costs]


def _record_lower_bound(instance_name: str, bound: float, best_cost: float) -> None:
    """Enregistre la borne inférieure duale Gurobi dans ``runs/strategy_board.json``."""
    if not np.isfinite(bound) or bound <= 0:
        return
    board_path = Path("runs") / "strategy_board.json"
    board_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        board: dict[str, Any] = json.loads(board_path.read_text(encoding="utf-8")) if board_path.exists() else {}
    except Exception:
        board = {}
    lbs = board.setdefault("lower_bounds", {})
    best_lb = max(float(lbs.get(instance_name, 0.0)), float(bound))
    lbs[instance_name] = round(best_lb, 2)
    has_best = best_cost < float("inf") and best_cost > 0
    board.setdefault("mip_status", {})[instance_name] = {
        "best_bound": round(best_lb, 2),
        "best_cost": round(best_cost, 2) if has_best else None,
        "gap_pct": round(100.0 * (best_cost - best_lb) / best_cost, 3) if has_best else None,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    board_path.write_text(json.dumps(board, indent=2, ensure_ascii=False), encoding="utf-8")


def _apply_mipstart(handles: dict[str, Any], x_map: dict[int, int]) -> None:
    """Renseigne le MIPStart complet ``(u, x, e_nom, e_scen, w_nom, w_sm)``."""
    active_pos = {int(r) for r, q in x_map.items() if q > 0}
    u, x = handles["u"], handles["x"]
    for r in range(len(u)):
        qty = int(x_map.get(r, 0))
        u[r].Start = 1.0 if qty > 0 else 0.0
        x[r].Start = float(qty)
    for ev, r_tuple in handles["e_var_routes"]:
        ev.Start = 1.0 if any(r in active_pos for r in r_tuple) else 0.0
    for wv, r_tuple in handles["w_var_routes"]:
        wv.Start = 1.0 if any(r in active_pos for r in r_tuple) else 0.0


def _build_gurobi_model(instance: Instance, initial_sol: Solution | None) -> tuple[Any, dict[str, Any]]:
    """Construit le PLNE Gurobi ultra-creux (reroutage Delta + e_nom resserré + Y séparable)."""
    import gurobipy as gp
    from gurobipy import GRB

    model = gp.Model(f"kiro2026_{instance.name}")
    num_s, num_f, num_r = instance.num_scenarios, instance.num_flows, instance.num_routes
    num_m, num_p, num_t = instance.num_carriers, instance.num_ports, instance.num_sites
    spot_m, dis = instance.spot_carrier_id, instance.scenario_disabled

    # 1. Variables nominales u_r in {0,1} et x_r in Z+
    u = np.empty(num_r, dtype=object)
    x = np.empty(num_r, dtype=object)
    for r in range(num_r):
        n_f = int(instance.flow_n[int(instance.route_flow[r])])
        max_x = max(0, n_f - 1) if bool(np.any(dis[:, r])) else n_f
        u[r] = model.addVar(vtype=GRB.BINARY, name=f"u_{r}")
        x[r] = model.addVar(lb=0.0, ub=float(max_x), vtype=GRB.INTEGER, name=f"x_{r}")
        if max_x == 0:
            u[r].UB = 0.0
        else:
            model.addConstr(x[r] >= u[r])
            model.addConstr(x[r] <= max_x * u[r])

    for fid in range(num_f):
        n_f, rs = int(instance.flow_n[fid]), instance.flow_routes[fid]
        if n_f <= 0:
            for r in rs:
                u[int(r)].UB = 0.0
                x[int(r)].UB = 0.0
            continue
        sum_u = gp.quicksum(u[int(r)] for r in rs)
        model.addConstr(sum_u >= 1)
        model.addConstr(sum_u <= 2)
        model.addConstr(gp.quicksum(x[int(r)] for r in rs) == n_f)

    # 2. Reroutage exact en incrément delta_r = x_r^s - x_r >= 0 dédupliqué par motif D_f(s)
    flow_scen_expr: list[list[dict[int, Any]]] = [[{} for _ in range(num_s)] for _ in range(num_f)]
    for fid in range(num_f):
        n_f = int(instance.flow_n[fid])
        if n_f <= 0:
            continue
        rs = [int(r) for r in instance.flow_routes[fid]]
        pattern_cache: dict[tuple[int, ...], dict[int, Any]] = {}
        max_delta = float(max(0, n_f - 1))
        for sc in range(num_s):
            failed = tuple(r for r in rs if dis[sc, r])
            if not failed:
                flow_scen_expr[fid][sc] = {r: x[r] for r in rs}
                continue
            cached = pattern_cache.get(failed)
            if cached is None:
                failed_set = set(failed)
                surv = [r for r in rs if r not in failed_set]
                model.addConstr(gp.quicksum(u[r] for r in surv) >= 1)
                cached, deltas = {}, []
                for r in surv:
                    d_var = model.addVar(lb=0.0, ub=max_delta, vtype=GRB.CONTINUOUS)
                    model.addConstr(x[r] + d_var <= n_f * u[r])
                    deltas.append(d_var)
                    cached[r] = x[r] + d_var
                model.addConstr(gp.quicksum(deltas) == gp.quicksum(x[r] for r in failed))
                pattern_cache[failed] = cached
            flow_scen_expr[fid][sc] = cached

    # 3. Échanges compagnie-site e_{m,t}^s : e_nom resserré par cliques exactes, e_scen compressé
    routes_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
    routes_by_m: list[list[int]] = [[] for _ in range(num_m)]
    for r in range(num_r):
        m = int(instance.route_carrier[r])
        routes_by_m[m].append(r)
        if m == spot_m:
            continue
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        routes_by_mt[(m, td)].append(r)
        if ta != td:
            routes_by_mt[(m, ta)].append(r)

    e_scen: dict[tuple[int, int, int], Any] = {}
    e_var_routes: list[tuple[Any, tuple[int, ...]]] = []
    for (m, t), r_list in routes_by_mt.items():
        all_tuple = tuple(r_list)
        e0 = model.addVar(vtype=GRB.BINARY, name=f"e0_{m}_{t}")
        by_flow_all: dict[int, list[int]] = defaultdict(list)
        for r in all_tuple:
            by_flow_all[int(instance.route_flow[r])].append(r)
        for rs_fm in by_flow_all.values():
            if len(rs_fm) == 1:
                model.addConstr(u[rs_fm[0]] <= e0)
            elif bool(np.any(np.all(dis[:, rs_fm], axis=1))):
                model.addConstr(gp.quicksum(u[r] for r in rs_fm) <= e0)
            else:
                for r in rs_fm:
                    model.addConstr(u[r] <= e0)
        e_var_routes.append((e0, all_tuple))

        cache_mt: dict[tuple[int, ...], Any] = {all_tuple: e0}
        for sc in range(num_s):
            surv = tuple(r for r in all_tuple if not dis[sc, r])
            if not surv:
                continue
            ev = cache_mt.get(surv)
            if ev is None:
                ev = model.addVar(vtype=GRB.BINARY)
                model.addConstr(ev <= e0)
                by_flow_s: dict[int, list[int]] = defaultdict(list)
                for r in surv:
                    by_flow_s[int(instance.route_flow[r])].append(r)
                for rs_fm in by_flow_s.values():
                    if len(rs_fm) == 1:
                        model.addConstr(u[rs_fm[0]] <= ev)
                    else:
                        model.addConstr(gp.quicksum(u[r] for r in rs_fm) <= 2 * ev)
                cache_mt[surv] = ev
                e_var_routes.append((ev, surv))
            e_scen[(sc, m, t)] = ev

    # 4. Compagnies w_{s,m}
    w_nom = {m: model.addVar(vtype=GRB.BINARY, name=f"w0_{m}") for m in range(num_m) if m != spot_m}
    w_var_routes: list[tuple[Any, tuple[int, ...]]] = [
        (w_nom[m], tuple(routes_by_m[m])) for m in w_nom
    ]

    # 5. Relaxation séparable valide des réutilisations par (site, compagnie, port)
    scen_reuse_terms: list[list[Any]] = [[] for _ in range(num_s)]
    for t in range(num_t):
        cap_t = int(instance.site_reutil[t])
        if cap_t <= 0:
            continue
        site_k_vars: list[Any] = []
        for m in range(num_m):
            arr_by_p: dict[int, list[int]] = defaultdict(list)
            dep_by_p: dict[int, list[int]] = defaultdict(list)
            for r in routes_by_m[m]:
                if int(instance.route_t_arr[r]) == t:
                    arr_by_p[int(instance.route_p_arr[r])].append(r)
                if int(instance.route_t_dep[r]) == t:
                    dep_by_p[int(instance.route_p_dep[r])].append(r)
            if not arr_by_p or not dep_by_p:
                continue

            k_tm = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
            site_k_vars.append(k_tm)
            q_arr0: dict[int, Any] = {}
            q_dep0: dict[int, Any] = {}
            nom_save_terms: list[Any] = []
            for p_dict, q_dict in ((arr_by_p, q_arr0), (dep_by_p, q_dep0)):
                for p, r_list in p_dict.items():
                    v = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                    model.addConstr(v <= gp.quicksum(x[r] for r in r_list))
                    q_dict[p] = v
                    c_tp = int(instance.truck_cost[t, p])
                    if c_tp > 0:
                        nom_save_terms.append(c_tp * v)
                model.addConstr(gp.quicksum(q_dict.values()) == k_tm)

            all_arr = [r for rl in arr_by_p.values() for r in rl]
            all_dep = [r for rl in dep_by_p.values() for r in rl]
            scen_save_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], Any] = {
                (tuple(all_arr), tuple(all_dep)): gp.quicksum(nom_save_terms)
            }
            for sc in range(num_s):
                s_arr = tuple(r for r in all_arr if not dis[sc, r])
                s_dep = tuple(r for r in all_dep if not dis[sc, r])
                if not s_arr or not s_dep:
                    continue
                key = (s_arr, s_dep)
                cached_expr = scen_save_cache.get(key)
                if cached_expr is None:
                    ks_tm = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                    model.addConstr(ks_tm <= k_tm)
                    st_terms: list[Any] = []
                    for p_dict, q0, s_set in ((arr_by_p, q_arr0, set(s_arr)), (dep_by_p, q_dep0, set(s_dep))):
                        q_s: list[Any] = []
                        for p, r_list in p_dict.items():
                            sv_p = [r for r in r_list if r in s_set]
                            if not sv_p:
                                continue
                            vs = model.addVar(lb=0.0, ub=float(cap_t), vtype=GRB.CONTINUOUS)
                            model.addConstr(vs <= q0[p])
                            if len(sv_p) < len(r_list):
                                model.addConstr(vs <= gp.quicksum(x[r] for r in sv_p))
                            q_s.append(vs)
                            c_tp = int(instance.truck_cost[t, p])
                            if c_tp > 0:
                                st_terms.append(c_tp * vs)
                        model.addConstr(gp.quicksum(q_s) == ks_tm)
                    cached_expr = gp.quicksum(st_terms)
                    scen_save_cache[key] = cached_expr
                scen_reuse_terms[sc].append(cached_expr)

        if site_k_vars:
            model.addConstr(gp.quicksum(site_k_vars) <= cap_t)

    # 6. Contraintes par scénario (ports, compagnies, sites, coût pire-cas z)
    z = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="z_max")
    model.setObjective(z, GRB.MINIMIZE)

    for sc in range(num_s):
        port_terms: list[list[Any]] = [[] for _ in range(num_p)]
        carrier_terms: list[list[Any]] = [[] for _ in range(num_m)]
        var_terms: list[Any] = []
        for fid in range(num_f):
            for r, x_expr in flow_scen_expr[fid][sc].items():
                port_terms[int(instance.route_p_dep[r])].append(x_expr)
                port_terms[int(instance.route_p_arr[r])].append(x_expr)
                carrier_terms[int(instance.route_carrier[r])].append(x_expr)
                var_terms.append(int(instance.route_unit_cost[r]) * x_expr)

        for p in range(num_p):
            if port_terms[p]:
                model.addConstr(gp.quicksum(port_terms[p]) <= int(instance.port_manut[p]))

        fixed_terms: list[Any] = []
        for m in range(num_m):
            if not carrier_terms[m]:
                continue
            load_expr = gp.quicksum(carrier_terms[m])
            if m == spot_m:
                model.addConstr(load_expr <= int(instance.carrier_trans[m]))
                continue
            surv_m = tuple(r for r in routes_by_m[m] if not dis[sc, r])
            if len(surv_m) == len(routes_by_m[m]):
                w_sm = w_nom[m]
            else:
                w_sm = model.addVar(vtype=GRB.BINARY)
                model.addConstr(w_sm <= w_nom[m])
                w_var_routes.append((w_sm, surv_m))

            model.addConstr(load_expr <= int(instance.carrier_trans[m]) * w_sm)
            min_req = int(instance.carrier_min_trans_int[m])
            if min_req > 0:
                model.addConstr(load_expr >= min_req * w_sm)

            e_vars_sm = [e_scen[(sc, m, t)] for t in range(num_t) if (sc, m, t) in e_scen]
            if e_vars_sm:
                model.addConstr(gp.quicksum(e_vars_sm) <= int(instance.carrier_max_sites[m]) * w_sm)
                for ev in e_vars_sm:
                    model.addConstr(ev <= w_sm)
                c_fix = int(instance.carrier_fixed_cost[m])
                if c_fix > 0:
                    fixed_terms.append(c_fix * gp.quicksum(e_vars_sm))

        model.addConstr(z >= gp.quicksum(var_terms) + gp.quicksum(fixed_terms) - gp.quicksum(scen_reuse_terms[sc]))

    handles = {"u": u, "x": x, "z": z, "e_var_routes": e_var_routes, "w_var_routes": w_var_routes}
    if initial_sol is not None:
        _apply_mipstart(handles, initial_sol.x)
    model.update()
    return model, handles


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 120.0,
    seed: int = 42,
) -> None:
    """Résout le PLNE ultra-creux Gurobi + Fix-and-Optimize ciblé sur le scénario pire-cas."""
    from gurobipy import GRB

    t0 = time.perf_counter()
    initial_sol, best_cost = manager.load_best_with_cost()
    model, handles = _build_gurobi_model(instance, initial_sol)
    u, x = handles["u"], handles["x"]
    build_sec = time.perf_counter() - t0
    remaining = max(5.0, time_limit - build_sec)

    model.Params.OutputFlag = 1
    model.Params.TimeLimit = remaining * 0.65 if remaining > 50.0 else remaining
    model.Params.MIPGap = 1e-4
    model.Params.MIPFocus = 1
    model.Params.Method = 2
    model.Params.Seed = int(seed)
    model.Params.Threads = 14

    last_submitted, x_list = [best_cost], list(x)

    def _extract_and_submit(x_vals: list[float], mip_obj: float, label: str) -> float:
        x_map = {r: int(round(val)) for r, val in enumerate(x_vals) if val > 0.5}
        sol = Solution(x=x_map, y=solve_exact_reuse_for_x(instance, x_map, time_limit=1.5))
        accepted, res = manager.submit(sol, solver_name=label)
        if accepted:
            print(f"[exact_mip:{instance.name}] NOUVEAU RECORD {res.cost:,.0f} (MIP={mip_obj:,.0f}, t={time.perf_counter()-t0:.1f}s)", flush=True)
            return res.cost
        return res.cost if res.feasible else float("inf")

    def callback(cb_model: Any, where: int) -> None:
        if where == GRB.Callback.MIPSOL:
            obj = float(cb_model.cbGet(GRB.Callback.MIPSOL_OBJ))
            if obj < last_submitted[0] - 50.0:
                cost = _extract_and_submit(cb_model.cbGetSolution(x_list), obj, "exact_mip")
                if cost < last_submitted[0]:
                    last_submitted[0] = cost

    print(f"[exact_mip:{instance.name}] Modèle en {build_sec:.1f}s : {model.NumVars} vars ({model.NumBinVars} bin), {model.NumConstrs} constrs", flush=True)
    model.optimize(callback)

    dual_bound = float(model.ObjBound) if model.Status != GRB.INFEASIBLE else 0.0
    if model.SolCount > 0:
        _extract_and_submit([float(v.X) for v in x_list], float(model.ObjVal), "exact_mip")

    cur_sol, cur_cost = manager.load_best_with_cost()
    _record_lower_bound(instance.name, dual_bound, cur_cost)
    print(f"[exact_mip:{instance.name}] Fin Phase 1 : status={model.Status}, bound={dual_bound:,.0f}, best={cur_cost:,.0f}", flush=True)

    # Phase 2 : Fix-and-Optimize ciblé sur le scénario pire-cas, les compagnies et les sites
    left = time_limit - (time.perf_counter() - t0)
    if left > 8.0 and cur_sol is not None and (cur_cost - dual_bound) > max(100.0, 1e-4 * cur_cost):
        rng = np.random.default_rng(seed)
        model.Params.OutputFlag = 0
        model.Params.MIPFocus = 1
        num_f = instance.num_flows
        orig_u_bounds = [(v.LB, v.UB) for v in u]
        orig_x_bounds = [(v.LB, v.UB) for v in x]
        cur_x_map, it = dict(cur_sol.x), 0

        while (rem := time_limit - (time.perf_counter() - t0)) > 2.0:
            mode = it % 4
            if mode == 0:
                ranked = _worst_scenario_flows(instance, cur_x_map)
                free_flows = set(ranked[: min(75, len(ranked))])
            elif mode == 1:
                chosen_m = set(rng.choice(instance.num_carriers, size=min(3, instance.num_carriers), replace=False).tolist()) | {instance.spot_carrier_id}
                free_flows = {int(instance.route_flow[r]) for r in cur_x_map if int(instance.route_carrier[r]) in chosen_m}
                if len(free_flows) > 85:
                    free_flows = set(rng.choice(list(free_flows), size=85, replace=False).tolist())
            elif mode == 2:
                reutil_s = [t for t in range(instance.num_sites) if instance.site_reutil[t] > 0]
                sel_sites = set(rng.choice(reutil_s, size=min(5, len(reutil_s)), replace=False).tolist()) if reutil_s else set()
                free_flows = {f for f in range(num_f) if int(instance.flow_t_dep[f]) in sel_sites or int(instance.flow_t_arr[f]) in sel_sites}
            else:
                free_flows = set(rng.choice(num_f, size=min(80, num_f), replace=False).tolist())

            if not free_flows:
                it += 1
                continue

            for r in range(instance.num_routes):
                qty = int(cur_x_map.get(r, 0))
                if int(instance.route_flow[r]) in free_flows:
                    u[r].LB, u[r].UB = orig_u_bounds[r]
                    x[r].LB, x[r].UB = orig_x_bounds[r]
                else:
                    u[r].LB = u[r].UB = 1.0 if qty > 0 else 0.0
                    x[r].LB = x[r].UB = float(qty)
            _apply_mipstart(handles, cur_x_map)

            model.Params.TimeLimit = min(12.0, rem)
            model.optimize()
            if model.SolCount > 0 and model.ObjVal < cur_cost - 50.0:
                new_cost = _extract_and_submit([float(v.X) for v in x_list], float(model.ObjVal), "exact_mip")
                if new_cost < cur_cost - 1e-6:
                    cur_cost = new_cost
                    reloaded, _ = manager.load_best_with_cost()
                    if reloaded is not None:
                        cur_x_map = dict(reloaded.x)
            it += 1

        _record_lower_bound(instance.name, dual_bound, cur_cost)
