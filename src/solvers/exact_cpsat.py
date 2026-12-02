"""Solveur exact et LNS basé sur OR-Tools CP-SAT pour KIRO 2026.

Exploite une formulation linéaire exacte et très creuse du reroutage multi-scénarios :
- Déduplication exacte des variables ``x^s`` par signature de panne et des contrats
  ``e_{m,t}^s`` par ensemble de routes actives ;
- Agrégation exacte des contrats et économies de réutilisation ``save_m`` par compagnie
  lorsque les pannes portent sur des compagnies entières (ex. ``alliances``) ;
- Représentation différentielle ``nom_var + delta(s)`` sur les scénarios clairsemés
  (ex. ``strikes``, ``reliability``) et construction vectorisée via ``LinearExpr.weighted_sum`` ;
- Optimisation exacte pire-cas des réutilisations ``y`` (HiGHS LP/MILP sur scénarios
  critiques) appelée en direct sur chaque incumbent extrait.
"""

from collections import defaultdict
from dataclasses import dataclass
import math
import os
import time
from typing import Any

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers import baseline as baseline_solver

# Stocke les statistiques détaillées de la dernière exécution par nom d'instance.
LAST_STATS: dict[str, dict[str, Any]] = {}


@dataclass
class _InstanceMeta:
    """Métadonnées structurelles précalculées pour accélérer la modélisation CP-SAT."""

    has_nominal_scen: bool
    nominal_scen_id: int
    whole_carrier_scens: bool
    carrier_whole_scen: np.ndarray
    scen_carrier_alive: np.ndarray
    reutil_sites: tuple[int, ...]


def _analyze_instance(instance: Instance) -> _InstanceMeta:
    """Analyse les propriétés structurelles des scénarios et des compagnies."""
    dis = instance.scenario_disabled
    num_s = instance.num_scenarios
    num_m = instance.num_carriers

    zero_scens = np.flatnonzero(np.sum(dis, axis=1) == 0)
    has_nominal = zero_scens.size > 0
    nominal_id = int(zero_scens[0]) if has_nominal else -1

    carrier_whole = np.ones(num_m, dtype=np.bool_)
    scen_carrier_alive = np.ones((num_s, num_m), dtype=np.bool_)
    for m in range(num_m):
        r_mask = instance.route_carrier == m
        if not np.any(r_mask):
            scen_carrier_alive[:, m] = False
            continue
        sub = dis[:, r_mask]
        any_d = np.any(sub, axis=1)
        all_d = np.all(sub, axis=1)
        if np.any(any_d & (~all_d)):
            carrier_whole[m] = False
        scen_carrier_alive[:, m] = ~all_d

    whole_all = bool(np.all(carrier_whole))
    reutil_sites = tuple(int(t) for t in np.flatnonzero(instance.site_reutil > 0))
    return _InstanceMeta(
        has_nominal_scen=has_nominal,
        nominal_scen_id=nominal_id,
        whole_carrier_scens=whole_all,
        carrier_whole_scen=carrier_whole,
        scen_carrier_alive=scen_carrier_alive,
        reutil_sites=reutil_sites,
    )


def _eval_x_scenarios(
    instance: Instance, x_map: dict[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcule ``x_scen``, coûts hors ``y`` et charges par scénario pour un ``x`` donné."""
    num_s = instance.num_scenarios
    num_r = instance.num_routes
    x_nom = np.zeros(num_r, dtype=np.int64)
    for r_id, qty in x_map.items():
        if qty > 0:
            x_nom[int(r_id)] = int(qty)

    x_scen = np.zeros((num_s, num_r), dtype=np.int64)
    for fid in range(instance.num_flows):
        rs = instance.flow_routes[fid]
        xs = x_nom[rs]
        pos = np.flatnonzero(xs > 0)
        n_f = int(instance.flow_n[fid])
        if pos.size == 1:
            r1 = int(rs[pos[0]])
            x_scen[:, r1] = np.where(instance.scenario_disabled[:, r1], 0, n_f)
        elif pos.size == 2:
            r1, r2 = int(rs[pos[0]]), int(rs[pos[1]])
            x1, x2 = int(xs[pos[0]]), int(xs[pos[1]])
            d1 = instance.scenario_disabled[:, r1]
            d2 = instance.scenario_disabled[:, r2]
            x_scen[:, r1] = np.where(d1, 0, np.where(d2, n_f, x1))
            x_scen[:, r2] = np.where(d2, 0, np.where(d1, n_f, x2))

    act_r = np.flatnonzero(x_nom > 0)
    act_c = instance.route_carrier[act_r]
    act_pd = instance.route_p_dep[act_r]
    act_pa = instance.route_p_arr[act_r]
    act_td = instance.route_t_dep[act_r]
    act_ta = instance.route_t_arr[act_r]
    act_uc = instance.route_unit_cost[act_r]

    base_sc = np.zeros(num_s, dtype=np.int64)
    port_load = np.zeros((num_s, instance.num_ports), dtype=np.int64)
    carrier_load = np.zeros((num_s, instance.num_carriers), dtype=np.int64)
    for sc in range(num_s):
        xs = x_scen[sc, act_r]
        port_load[sc] = np.bincount(
            act_pd, weights=xs, minlength=instance.num_ports
        ) + np.bincount(act_pa, weights=xs, minlength=instance.num_ports)
        carrier_load[sc] = np.bincount(
            act_c, weights=xs, minlength=instance.num_carriers
        )
        pos = xs > 0
        e_mt = np.zeros((instance.num_carriers, instance.num_sites), dtype=np.int8)
        e_mt[act_c[pos], act_td[pos]] = 1
        e_mt[act_c[pos], act_ta[pos]] = 1
        fixed = int(np.dot(e_mt.sum(axis=1), instance.carrier_fixed_cost))
        base_sc[sc] = int(np.dot(xs, act_uc)) + fixed

    return x_nom, x_scen, base_sc, port_load, carrier_load


def _match_marginals_to_y(
    instance: Instance,
    y_out: dict[int, int],
    y_in: dict[int, int],
) -> dict[tuple[int, int], int]:
    """Décompose exactement des marginales entières ``(y_out, y_in)`` en couples ``y``."""
    arr_by_tm: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    dep_by_tm: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    for r1, qty in y_out.items():
        if qty > 0:
            key = (int(instance.route_t_arr[r1]), int(instance.route_carrier[r1]))
            arr_by_tm[key].append((r1, qty))
    for r2, qty in y_in.items():
        if qty > 0:
            key = (int(instance.route_t_dep[r2]), int(instance.route_carrier[r2]))
            dep_by_tm[key].append((r2, qty))

    y_map: dict[tuple[int, int], int] = {}
    for key, arrs in arr_by_tm.items():
        deps = dep_by_tm.get(key)
        if not deps:
            continue
        arrs.sort(key=lambda it: int(instance.route_truck_arr_cost[it[0]]), reverse=True)
        deps.sort(key=lambda it: int(instance.route_truck_dep_cost[it[0]]), reverse=True)
        i = j = 0
        rem_a = arrs[0][1]
        rem_d = deps[0][1]
        while i < len(arrs) and j < len(deps):
            take = rem_a if rem_a < rem_d else rem_d
            if take > 0:
                y_map[(arrs[i][0], deps[j][0])] = take
            rem_a -= take
            rem_d -= take
            if rem_a == 0:
                i += 1
                if i < len(arrs):
                    rem_a = arrs[i][1]
            if rem_d == 0:
                j += 1
                if j < len(deps):
                    rem_d = deps[j][1]
    return y_map


def _eval_y_worst_cost(
    instance: Instance, base_sc: np.ndarray, y_map: dict[tuple[int, int], int]
) -> int:
    """Évalue exactement le coût pire-cas de ``base_sc`` diminué des gains de ``y_map``."""
    if not y_map:
        return int(base_sc.max())
    r1s = np.array([k[0] for k in y_map], dtype=np.int64)
    r2s = np.array([k[1] for k in y_map], dtype=np.int64)
    vals = np.array(list(y_map.values()), dtype=np.int64)
    gains = (
        instance.route_truck_arr_cost[r1s] + instance.route_truck_dep_cost[r2s]
    ) * vals
    alive = (~instance.scenario_disabled[:, r1s]) & (~instance.scenario_disabled[:, r2s])
    savings = alive.astype(np.int64) @ gains
    return int((base_sc - savings).max())


def _round_marginals_feasible(
    instance: Instance,
    active_tms: list[tuple[int, int]],
    out_routes: list[int],
    in_routes: list[int],
    tm_out_idx: dict[tuple[int, int], list[int]],
    tm_in_idx: dict[tuple[int, int], list[int]],
    sol_v: np.ndarray,
    x_nom: np.ndarray,
    base_sc: np.ndarray,
    meta: _InstanceMeta,
) -> tuple[dict[tuple[int, int], int], int]:
    """Arrondit de manière faisable un vecteur LP/MILP de marginales + glouton résiduel."""
    n_out = len(out_routes)
    y_out_arr = np.zeros(n_out, dtype=np.int64)
    y_in_arr = np.zeros(len(in_routes), dtype=np.int64)

    # Plancher strict puis équilibrage exact par couple (t, m) et respect de site_reutil[t].
    site_used = np.zeros(instance.num_sites, dtype=np.int64)
    for tm in active_tms:
        t, _m = tm
        o_idxs = tm_out_idx[tm]
        i_idxs = tm_in_idx[tm]
        o_vals = [
            min(int(x_nom[out_routes[i]]), max(0, int(math.floor(sol_v[i] + 1e-9))))
            for i in o_idxs
        ]
        i_vals = [
            min(int(x_nom[in_routes[j]]), max(0, int(math.floor(sol_v[n_out + j] + 1e-9))))
            for j in i_idxs
        ]
        rem_site = max(0, int(instance.site_reutil[t]) - int(site_used[t]))
        target = min(sum(o_vals), sum(i_vals), rem_site)
        if sum(o_vals) > target:
            diff = sum(o_vals) - target
            for k in sorted(
                range(len(o_vals)),
                key=lambda k: int(instance.route_truck_arr_cost[out_routes[o_idxs[k]]]),
            ):
                cut = min(diff, o_vals[k])
                o_vals[k] -= cut
                diff -= cut
                if diff == 0:
                    break
        if sum(i_vals) > target:
            diff = sum(i_vals) - target
            for k in sorted(
                range(len(i_vals)),
                key=lambda k: int(instance.route_truck_dep_cost[in_routes[i_idxs[k]]]),
            ):
                cut = min(diff, i_vals[k])
                i_vals[k] -= cut
                diff -= cut
                if diff == 0:
                    break
        for k, i in enumerate(o_idxs):
            y_out_arr[i] = o_vals[k]
        for k, j in enumerate(i_idxs):
            y_in_arr[j] = i_vals[k]
        site_used[t] += target

    # Glouton résiduel sur le scénario pire-cas courant pour récupérer les arrondis perdus.
    cur_sc = base_sc.copy()
    for tm in active_tms:
        _t, m = tm
        gain_tm = sum(
            int(y_out_arr[i]) * int(instance.route_truck_arr_cost[out_routes[i]])
            for i in tm_out_idx[tm]
            if y_out_arr[i] > 0
        ) + sum(
            int(y_in_arr[j]) * int(instance.route_truck_dep_cost[in_routes[j]])
            for j in tm_in_idx[tm]
            if y_in_arr[j] > 0
        )
        if gain_tm > 0:
            cur_sc[meta.scen_carrier_alive[:, m]] -= gain_tm

    for _ in range(64):
        ws = int(np.argmax(cur_sc))
        best_move: tuple[int, tuple[int, int], int, int, int] | None = None
        for tm in active_tms:
            t, m = tm
            if not meta.scen_carrier_alive[ws, m]:
                continue
            rem_t = int(instance.site_reutil[t]) - int(site_used[t])
            if rem_t <= 0:
                continue
            best_i = -1
            best_ci = -1
            for i in tm_out_idx[tm]:
                if int(x_nom[out_routes[i]]) - int(y_out_arr[i]) > 0:
                    c = int(instance.route_truck_arr_cost[out_routes[i]])
                    if c > best_ci:
                        best_ci = c
                        best_i = i
            if best_i < 0:
                continue
            best_j = -1
            best_cj = -1
            for j in tm_in_idx[tm]:
                if int(x_nom[in_routes[j]]) - int(y_in_arr[j]) > 0:
                    c = int(instance.route_truck_dep_cost[in_routes[j]])
                    if c > best_cj:
                        best_cj = c
                        best_j = j
            if best_j < 0:
                continue
            unit_g = best_ci + best_cj
            if unit_g > 0 and (best_move is None or unit_g > best_move[0]):
                cap = min(
                    rem_t,
                    int(x_nom[out_routes[best_i]]) - int(y_out_arr[best_i]),
                    int(x_nom[in_routes[best_j]]) - int(y_in_arr[best_j]),
                )
                best_move = (unit_g, tm, best_i, best_j, cap)
        if best_move is None:
            break
        unit_g, (t, m), best_i, best_j, cap = best_move
        # N'alloue que le volume nécessaire pour faire descendre ws ou tout le cap si utile.
        other_max = int(np.max(np.delete(cur_sc, ws))) if cur_sc.size > 1 else 0
        gap_ws = max(1, int(cur_sc[ws]) - other_max)
        take = min(cap, max(1, (gap_ws + unit_g - 1) // unit_g))
        y_out_arr[best_i] += take
        y_in_arr[best_j] += take
        site_used[t] += take
        cur_sc[meta.scen_carrier_alive[:, m]] -= take * unit_g

    y_out_d = {out_routes[i]: int(y_out_arr[i]) for i in np.flatnonzero(y_out_arr > 0)}
    y_in_d = {in_routes[j]: int(y_in_arr[j]) for j in np.flatnonzero(y_in_arr > 0)}
    y_map = _match_marginals_to_y(instance, y_out_d, y_in_d)
    return y_map, _eval_y_worst_cost(instance, base_sc, y_map)


def compute_minmax_reuse(
    instance: Instance,
    x_map: dict[int, int],
    meta: _InstanceMeta,
    solve_mip: bool = True,
    mip_time_limit: float = 0.25,
) -> tuple[dict[tuple[int, int], int], int]:
    """Calcule une réutilisation ``y`` entière optimisée (LP exact + arrondi + MILP filtré)."""
    if not meta.has_nominal_scen:
        y_nom = baseline_solver.compute_optimal_reuse(instance, x_map)
        _, _, base_sc, _, _ = _eval_x_scenarios(instance, x_map)
        return y_nom, _eval_y_worst_cost(instance, base_sc, y_nom)

    x_nom, _, base_sc, _, _ = _eval_x_scenarios(instance, x_map)
    act_r = np.flatnonzero(x_nom > 0)
    if act_r.size == 0 or not meta.reutil_sites:
        return {}, int(base_sc.max())

    reutil_set = set(meta.reutil_sites)
    arr_by_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
    dep_by_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in act_r:
        r_i = int(r)
        m = int(instance.route_carrier[r_i])
        ta = int(instance.route_t_arr[r_i])
        td = int(instance.route_t_dep[r_i])
        if ta in reutil_set:
            arr_by_tm[(ta, m)].append(r_i)
        if td in reutil_set:
            dep_by_tm[(td, m)].append(r_i)

    active_tms = [k for k in arr_by_tm if k in dep_by_tm]
    if not active_tms:
        return {}, int(base_sc.max())

    max_possible_save = 0
    for t in meta.reutil_sites:
        max_a = max(
            (
                int(instance.route_truck_arr_cost[r])
                for (tt, _), rs in arr_by_tm.items()
                if tt == t
                for r in rs
            ),
            default=0,
        )
        max_d = max(
            (
                int(instance.route_truck_dep_cost[r])
                for (tt, _), rs in dep_by_tm.items()
                if tt == t
                for r in rs
            ),
            default=0,
        )
        max_possible_save += int(instance.site_reutil[t]) * (max_a + max_d)

    worst_base = int(base_sc.max())
    crit_scens = [
        sc
        for sc in range(instance.num_scenarios)
        if int(base_sc[sc]) >= worst_base - max_possible_save
    ]

    # Référence rapide gloutonne nominale pour ne jamais dégrader un incumbent.
    y_nom = baseline_solver.compute_optimal_reuse(instance, x_map)
    best_val = _eval_y_worst_cost(instance, base_sc, y_nom)
    best_y: dict[tuple[int, int], int] = y_nom

    # Cas 1 : pannes par compagnies entières -> LP exact (linprog) + arrondi + MILP exact (gap=0).
    if meta.whole_carrier_scens:
        out_routes: list[int] = []
        in_routes: list[int] = []
        tm_out_idx: dict[tuple[int, int], list[int]] = {}
        tm_in_idx: dict[tuple[int, int], list[int]] = {}
        for tm in active_tms:
            tm_out_idx[tm] = list(
                range(len(out_routes), len(out_routes) + len(arr_by_tm[tm]))
            )
            out_routes.extend(arr_by_tm[tm])
            tm_in_idx[tm] = list(
                range(len(in_routes), len(in_routes) + len(dep_by_tm[tm]))
            )
            in_routes.extend(dep_by_tm[tm])

        n_out = len(out_routes)
        n_in = len(in_routes)
        z_col = n_out + n_in
        n_vars = z_col + 1

        ub = np.empty(n_vars, dtype=np.float64)
        for i, r in enumerate(out_routes):
            t = int(instance.route_t_arr[r])
            ub[i] = float(min(int(x_nom[r]), int(instance.site_reutil[t])))
        for j, r in enumerate(in_routes):
            t = int(instance.route_t_dep[r])
            ub[n_out + j] = float(min(int(x_nom[r]), int(instance.site_reutil[t])))
        ub[z_col] = float(worst_base)

        eq_rows: list[int] = []
        eq_cols: list[int] = []
        eq_vals: list[float] = []
        site_tms: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for eq_i, tm in enumerate(active_tms):
            site_tms[tm[0]].append(tm)
            for idx in tm_out_idx[tm]:
                eq_rows.append(eq_i); eq_cols.append(idx); eq_vals.append(1.0)
            for idx in tm_in_idx[tm]:
                eq_rows.append(eq_i); eq_cols.append(n_out + idx); eq_vals.append(-1.0)
        A_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(len(active_tms), n_vars))
        b_eq = np.zeros(len(active_tms), dtype=np.float64)

        ub_rows: list[int] = []
        ub_cols: list[int] = []
        ub_vals: list[float] = []
        b_ub: list[float] = []
        r_idx = 0
        for t, tms in site_tms.items():
            for tm in tms:
                for idx in tm_out_idx[tm]:
                    ub_rows.append(r_idx); ub_cols.append(idx); ub_vals.append(1.0)
            b_ub.append(float(instance.site_reutil[t])); r_idx += 1

        out_m = np.array([int(instance.route_carrier[r]) for r in out_routes], dtype=np.int64)
        in_m = np.array([int(instance.route_carrier[r]) for r in in_routes], dtype=np.int64)
        out_c = np.array([int(instance.route_truck_arr_cost[r]) for r in out_routes], dtype=np.float64)
        in_c = np.array([int(instance.route_truck_dep_cost[r]) for r in in_routes], dtype=np.float64)
        for sc in crit_scens:
            alive_m = meta.scen_carrier_alive[sc]
            for i in range(n_out):
                if alive_m[out_m[i]] and out_c[i] > 0.0:
                    ub_rows.append(r_idx); ub_cols.append(i); ub_vals.append(-out_c[i])
            for j in range(n_in):
                if alive_m[in_m[j]] and in_c[j] > 0.0:
                    ub_rows.append(r_idx); ub_cols.append(n_out + j); ub_vals.append(-in_c[j])
            ub_rows.append(r_idx); ub_cols.append(z_col); ub_vals.append(-1.0)
            b_ub.append(float(-base_sc[sc])); r_idx += 1

        A_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_idx, n_vars))
        b_ub_arr = np.asarray(b_ub, dtype=np.float64)
        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[z_col] = 1.0

        res_lp = linprog(
            c=c_obj,
            A_ub=A_ub,
            b_ub=b_ub_arr,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=list(zip(np.zeros(n_vars), ub)),
            method="highs",
        )
        lp_ceil = 0
        is_exact_int = False
        if res_lp.success and res_lp.x is not None:
            lp_ceil = int(math.ceil(float(res_lp.fun) - 1e-6))
            is_exact_int = bool(np.all(np.abs(res_lp.x[:z_col] - np.rint(res_lp.x[:z_col])) <= 1e-5))
            cand_y, cand_val = _round_marginals_feasible(
                instance, active_tms, out_routes, in_routes,
                tm_out_idx, tm_in_idx, res_lp.x, x_nom, base_sc, meta,
            )
            if cand_val < best_val:
                best_val = cand_val
                best_y = cand_y

        if solve_mip and not is_exact_int and best_val > lp_ceil:
            # Filtre les scénarios réellement actifs (base_sc > lp_ceil) pour le MILP exact.
            m_rows: list[int] = list(eq_rows)
            m_cols: list[int] = list(eq_cols)
            m_vals: list[float] = list(eq_vals)
            c_lb = [0.0] * len(active_tms)
            c_ub = [0.0] * len(active_tms)
            mr_idx = len(active_tms)
            for t, tms in site_tms.items():
                for tm in tms:
                    for idx in tm_out_idx[tm]:
                        m_rows.append(mr_idx); m_cols.append(idx); m_vals.append(1.0)
                c_lb.append(-np.inf); c_ub.append(float(instance.site_reutil[t])); mr_idx += 1
            for sc in crit_scens:
                if int(base_sc[sc]) <= lp_ceil:
                    continue
                alive_m = meta.scen_carrier_alive[sc]
                for i in range(n_out):
                    if alive_m[out_m[i]] and out_c[i] > 0.0:
                        m_rows.append(mr_idx); m_cols.append(i); m_vals.append(-out_c[i])
                for j in range(n_in):
                    if alive_m[in_m[j]] and in_c[j] > 0.0:
                        m_rows.append(mr_idx); m_cols.append(n_out + j); m_vals.append(-in_c[j])
                m_rows.append(mr_idx); m_cols.append(z_col); m_vals.append(-1.0)
                c_lb.append(-np.inf); c_ub.append(float(-base_sc[sc])); mr_idx += 1

            A_mip = csc_matrix((m_vals, (m_rows, m_cols)), shape=(mr_idx, n_vars))
            integrality = np.ones(n_vars, dtype=np.int8)
            integrality[z_col] = 0
            # mip_rel_gap=0.0 obligatoire car 1e-4 sur 280M = 28 kUSD de perte !
            res_mip = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(np.zeros(n_vars), ub),
                constraints=LinearConstraint(A_mip, c_lb, c_ub),
                options={"time_limit": mip_time_limit, "mip_rel_gap": 0.0},
            )
            if res_mip.x is not None:
                mip_y, mip_val = _round_marginals_feasible(
                    instance, active_tms, out_routes, in_routes,
                    tm_out_idx, tm_in_idx, res_mip.x, x_nom, base_sc, meta,
                )
                if mip_val < best_val:
                    best_val = mip_val
                    best_y = mip_y

        return best_y, best_val

    # Cas 2 : pannes partielles (reliability / strikes) -> LP exact (linprog) + arrondi + MILP filtré.
    pairs: list[tuple[int, int, int, int]] = []
    for t, m in active_tms:
        for r1 in arr_by_tm[(t, m)]:
            c1 = int(instance.route_truck_arr_cost[r1])
            for r2 in dep_by_tm[(t, m)]:
                g = c1 + int(instance.route_truck_dep_cost[r2])
                if g > 0:
                    pairs.append((r1, r2, t, g))
    if not pairs:
        return best_y, best_val

    n_p = len(pairs)
    n_vars = n_p + 1
    cap_rows: list[int] = []
    cap_cols: list[int] = []
    cap_vals: list[float] = []
    cap_ub: list[float] = []
    r1_row: dict[int, int] = {}
    r2_row: dict[int, int] = {}
    t_row: dict[int, int] = {}
    r_idx = 0

    for p_i, (r1, r2, t, _g) in enumerate(pairs):
        if r1 not in r1_row:
            r1_row[r1] = r_idx
            cap_ub.append(float(x_nom[r1]))
            r_idx += 1
        cap_rows.append(r1_row[r1]); cap_cols.append(p_i); cap_vals.append(1.0)
        if r2 not in r2_row:
            r2_row[r2] = r_idx
            cap_ub.append(float(x_nom[r2]))
            r_idx += 1
        cap_rows.append(r2_row[r2]); cap_cols.append(p_i); cap_vals.append(1.0)
        if t not in t_row:
            t_row[t] = r_idx
            cap_ub.append(float(instance.site_reutil[t]))
            r_idx += 1
        cap_rows.append(t_row[t]); cap_cols.append(p_i); cap_vals.append(1.0)

    r1_arr = np.array([q[0] for q in pairs], dtype=np.int64)
    r2_arr = np.array([q[1] for q in pairs], dtype=np.int64)
    g_arr = np.array([q[3] for q in pairs], dtype=np.float64)

    rows = list(cap_rows)
    cols = list(cap_cols)
    vals = list(cap_vals)
    c_ub_list = list(cap_ub)
    lp_r_idx = r_idx
    for sc in crit_scens:
        alive = (~instance.scenario_disabled[sc, r1_arr]) & (
            ~instance.scenario_disabled[sc, r2_arr]
        )
        a_idx = np.flatnonzero(alive)
        rows.extend([lp_r_idx] * (a_idx.size + 1))
        cols.extend(a_idx.tolist() + [n_p])
        vals.extend((-g_arr[a_idx]).tolist() + [-1.0])
        c_ub_list.append(float(-base_sc[sc]))
        lp_r_idx += 1

    A_lp = csc_matrix((vals, (rows, cols)), shape=(lp_r_idx, n_vars))
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[n_p] = 1.0

    res_lp = linprog(
        c=c_obj,
        A_ub=A_lp,
        b_ub=np.asarray(c_ub_list, dtype=np.float64),
        bounds=(0.0, None),
        method="highs",
    )

    if res_lp.success and res_lp.x is not None:
        y_lp = res_lp.x[:n_p]
        lp_ceil = int(math.ceil(float(res_lp.fun) - 1e-6))
        y_floor = np.maximum(0, np.floor(y_lp + 1e-9)).astype(np.int64)
        is_exact_int = bool(np.all(np.abs(y_lp - np.rint(y_lp)) <= 1e-5))

        # Vérification / clamp strict des capacités puis glouton résiduel sur le pire scénario.
        rem_r1 = {r: int(x_nom[r]) for r in r1_row}
        rem_r2 = {r: int(x_nom[r]) for r in r2_row}
        rem_t = {t: int(instance.site_reutil[t]) for t in t_row}
        cand_y: dict[tuple[int, int], int] = {}
        cur_sc = base_sc.copy()
        for i in np.flatnonzero(y_floor > 0):
            i_int = int(i)
            r1, r2, t, g = pairs[i_int]
            q = min(int(y_floor[i_int]), rem_r1[r1], rem_r2[r2], rem_t[t])
            if q > 0:
                cand_y[(r1, r2)] = q
                rem_r1[r1] -= q
                rem_r2[r2] -= q
                rem_t[t] -= q
                alive_s = (~instance.scenario_disabled[:, r1]) & (
                    ~instance.scenario_disabled[:, r2]
                )
                cur_sc[alive_s] -= q * g

        if not is_exact_int:
            # 1) Complète d'abord les variables fractionnaires du LP, 2) puis tout couple utile sur ws.
            frac_idx = np.flatnonzero((y_lp - y_floor) > 1e-5)
            frac_order = sorted(frac_idx.tolist(), key=lambda i: pairs[i][3], reverse=True)
            all_order = sorted(range(n_p), key=lambda i: pairs[i][3], reverse=True)
            for pass_order in (frac_order, all_order):
                for _ in range(len(pass_order) + 1):
                    ws = int(np.argmax(cur_sc))
                    picked = -1
                    for i in pass_order:
                        r1, r2, t, g = pairs[i]
                        if (
                            rem_r1[r1] > 0
                            and rem_r2[r2] > 0
                            and rem_t[t] > 0
                            and not instance.scenario_disabled[ws, r1]
                            and not instance.scenario_disabled[ws, r2]
                        ):
                            picked = i
                            break
                    if picked < 0:
                        break
                    r1, r2, t, g = pairs[picked]
                    cap = min(rem_r1[r1], rem_r2[r2], rem_t[t])
                    other_max = int(np.max(np.delete(cur_sc, ws))) if cur_sc.size > 1 else 0
                    gap_ws = max(1, int(cur_sc[ws]) - other_max)
                    take = min(cap, max(1, (gap_ws + g - 1) // g))
                    cand_y[(r1, r2)] = cand_y.get((r1, r2), 0) + take
                    rem_r1[r1] -= take
                    rem_r2[r2] -= take
                    rem_t[t] -= take
                    alive_s = (~instance.scenario_disabled[:, r1]) & (
                        ~instance.scenario_disabled[:, r2]
                    )
                    cur_sc[alive_s] -= take * g

        cand_val = _eval_y_worst_cost(instance, base_sc, cand_y)
        if cand_val < best_val:
            best_val = cand_val
            best_y = cand_y

        if solve_mip and not is_exact_int and best_val > lp_ceil:
            # MILP filtré sur les seuls scénarios potentiellement actifs (base_sc > lp_ceil).
            m_rows = list(cap_rows)
            m_cols = list(cap_cols)
            m_vals = list(cap_vals)
            m_ub = list(cap_ub)
            mr_idx = r_idx
            for sc in crit_scens:
                if int(base_sc[sc]) <= lp_ceil:
                    continue
                alive = (~instance.scenario_disabled[sc, r1_arr]) & (
                    ~instance.scenario_disabled[sc, r2_arr]
                )
                a_idx = np.flatnonzero(alive)
                m_rows.extend([mr_idx] * (a_idx.size + 1))
                m_cols.extend(a_idx.tolist() + [n_p])
                m_vals.extend((-g_arr[a_idx]).tolist() + [-1.0])
                m_ub.append(float(-base_sc[sc]))
                mr_idx += 1

            A_mip = csc_matrix((m_vals, (m_rows, m_cols)), shape=(mr_idx, n_vars))
            integrality = np.ones(n_vars, dtype=np.int8)
            integrality[n_p] = 0
            res_mip = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(np.zeros(n_vars), np.full(n_vars, np.inf)),
                constraints=LinearConstraint(A_mip, -np.inf, np.asarray(m_ub, dtype=np.float64)),
                options={"time_limit": mip_time_limit, "mip_rel_gap": 0.0},
            )
            if res_mip.x is not None:
                ym = np.maximum(0, np.rint(res_mip.x[:n_p])).astype(np.int64)
                # Sécurise la faisabilité stricte contre tout écart d'arrondi numérique.
                r1_c = {r: int(x_nom[r]) for r in r1_row}
                r2_c = {r: int(x_nom[r]) for r in r2_row}
                t_c = {t: int(instance.site_reutil[t]) for t in t_row}
                mip_y: dict[tuple[int, int], int] = {}
                for i in np.flatnonzero(ym > 0):
                    r1, r2, t, _g = pairs[int(i)]
                    q = min(int(ym[int(i)]), r1_c[r1], r2_c[r2], t_c[t])
                    if q > 0:
                        mip_y[(r1, r2)] = q
                        r1_c[r1] -= q
                        r2_c[r2] -= q
                        t_c[t] -= q
                mip_val = _eval_y_worst_cost(instance, base_sc, mip_y)
                if mip_val < best_val:
                    best_val = mip_val
                    best_y = mip_y

    return best_y, best_val


def _select_compact_routes(
    instance: Instance,
    base_x: dict[int, int],
    meta: _InstanceMeta,
    max_carriers_per_flow: int = 5,
) -> dict[int, list[int]]:
    """Sélectionne un noyau compact (1 route / compagnie parmi les meilleures) pour P1."""
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    selected: dict[int, list[int]] = {}

    for fid in range(instance.num_flows):
        rs = instance.flow_routes[fid]
        keep: set[int] = set()
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            keep.add(r_sp)

        by_carrier: dict[int, list[int]] = defaultdict(list)
        for r in rs:
            r_i = int(r)
            if base_x.get(r_i, 0) > 0:
                keep.add(r_i)
            m = int(instance.route_carrier[r_i])
            if m != spot_m:
                by_carrier[m].append(r_i)

        best_per_c: list[tuple[int, int, int]] = []
        for m, r_list in by_carrier.items():
            r_list.sort(key=lambda r: int(instance.route_unit_cost[r]))
            best_r = r_list[0]
            best_per_c.append((int(instance.route_unit_cost[best_r]), m, best_r))
        best_per_c.sort()

        for _, m, r0 in best_per_c[:max_carriers_per_flow]:
            keep.add(r0)
            if not meta.carrier_whole_scen[m] and np.any(dis[:, r0]):
                for r_alt in by_carrier[m][1:]:
                    if not np.any(dis[:, r_alt]):
                        keep.add(r_alt)
                        break

        selected[fid] = sorted(keep)
    return selected


def _select_lns_routes(
    instance: Instance,
    meta: _InstanceMeta,
    base_x: dict[int, int],
    free_flows: set[int],
    focus_carriers: set[int] | None = None,
    exclude_carriers: set[int] | None = None,
    max_per_carrier: int = 2,
    max_other_carriers: int = 5,
) -> dict[int, list[int]]:
    """Sélectionne un jeu compact et riche de routes candidates pour CP-SAT LNS."""
    excl = exclude_carriers or set()
    focus = focus_carriers or set()
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    use_all = len(free_flows) <= 28 and not excl

    selected: dict[int, list[int]] = {}
    for fid in free_flows:
        rs = instance.flow_routes[fid]
        if use_all:
            selected[fid] = [int(r) for r in rs]
            continue

        keep: set[int] = set()
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            keep.add(r_sp)

        by_carrier: dict[int, list[int]] = defaultdict(list)
        for r in rs:
            r_i = int(r)
            m = int(instance.route_carrier[r_i])
            if m in excl:
                continue
            if base_x.get(r_i, 0) > 0:
                keep.add(r_i)
            if m != spot_m:
                by_carrier[m].append(r_i)

        # Pour les compagnies focus : garde jusqu'à 4 routes + secours port-disjoint (ou 100% si <= 5).
        # Pour les autres compagnies : garde les top-K compagnies les moins chères (top 2 routes + secours).
        other_ranked: list[tuple[int, int, list[int]]] = []
        for m, r_list in by_carrier.items():
            r_list.sort(key=lambda r: int(instance.route_unit_cost[r]))
            if m in focus:
                limit = len(r_list) if len(r_list) <= 5 else 4
                for r in r_list[:limit]:
                    keep.add(r)
                if not meta.carrier_whole_scen[m] and len(r_list) > limit:
                    r0 = r_list[0]
                    d0 = dis[:, r0]
                    if np.any(d0):
                        for r_alt in r_list[limit:]:
                            if not np.any(d0 & dis[:, r_alt]):
                                keep.add(r_alt)
                                break
            else:
                other_ranked.append((int(instance.route_unit_cost[r_list[0]]), m, r_list))

        other_ranked.sort()
        for _uc, m, r_list in other_ranked[:max_other_carriers]:
            for r in r_list[:max_per_carrier]:
                keep.add(r)
            if not meta.carrier_whole_scen[m] and len(r_list) > max_per_carrier:
                r0 = r_list[0]
                d0 = dis[:, r0]
                if np.any(d0):
                    best_alt = -1
                    best_ov = int(np.sum(d0)) + 1
                    for r_alt in r_list[max_per_carrier:]:
                        ov = int(np.sum(d0 & dis[:, r_alt]))
                        if ov < best_ov:
                            best_ov = ov
                            best_alt = r_alt
                            if ov == 0:
                                break
                    if best_alt >= 0:
                        keep.add(best_alt)

        selected[fid] = sorted(keep)
    return selected


def _build_cp_model(
    instance: Instance,
    meta: _InstanceMeta,
    base_x: dict[int, int],
    base_y: dict[tuple[int, int], int],
    free_flows: set[int],
    cand_routes_map: dict[int, list[int]],
    include_reuse: bool = True,
    force_open_carrier: int | None = None,
    force_close_carriers: set[int] | None = None,
) -> tuple[cp_model.CpModel, Any, int]:
    """Construit un modèle CP-SAT creux et vectorisé (global ou LNS) avec hint complet."""
    model = cp_model.CpModel()
    num_s = instance.num_scenarios
    num_p = instance.num_ports
    num_m = instance.num_carriers
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    excl_m = force_close_carriers or set()
    use_hint = force_open_carrier is None and not excl_m

    fixed_x: dict[int, int] = {}
    fixed_port_load = np.zeros((num_s, num_p), dtype=np.int64)
    fixed_carrier_load = np.zeros((num_s, num_m), dtype=np.int64)
    fixed_e_mt = np.zeros((num_s, num_m, num_t), dtype=np.bool_)
    fixed_var_cost = np.zeros(num_s, dtype=np.int64)

    base_x_nom, base_x_scen, _, _, _ = _eval_x_scenarios(instance, base_x)

    for fid in range(instance.num_flows):
        if fid in free_flows:
            continue
        for r in instance.flow_routes[fid]:
            r_i = int(r)
            q_nom = int(base_x_nom[r_i])
            if q_nom <= 0:
                continue
            fixed_x[r_i] = q_nom
            xs = base_x_scen[:, r_i]
            pd = int(instance.route_p_dep[r_i])
            pa = int(instance.route_p_arr[r_i])
            m = int(instance.route_carrier[r_i])
            td = int(instance.route_t_dep[r_i])
            ta = int(instance.route_t_arr[r_i])
            uc = int(instance.route_unit_cost[r_i])
            fixed_port_load[:, pd] += xs
            fixed_port_load[:, pa] += xs
            fixed_carrier_load[:, m] += xs
            fixed_var_cost += xs * uc
            pos = xs > 0
            fixed_e_mt[pos, m, td] = True
            fixed_e_mt[pos, m, ta] = True

    # 1. Variables u[r], x[r] et reroutage dédupliqué x^s[r] des flux libres.
    u_var: dict[int, cp_model.IntVar] = {}
    x_var: dict[int, cp_model.IntVar] = {}
    scen_free_xs: list[list[tuple[int, Any]]] = [[] for _ in range(num_s)]
    # Suit par scénario quels flux libres ont au moins une panne (pour forme différentielle).
    scen_aff_deltas: list[list[tuple[list[int], list[tuple[int, Any]]]]] = [
        [] for _ in range(num_s)
    ]
    scen_aff_count = np.zeros(num_s, dtype=np.int32)
    free_flow_list = sorted(fid for fid in free_flows if int(instance.flow_n[fid]) > 0)
    num_free_flows = len(free_flow_list)

    free_flow_routes: dict[int, list[int]] = {}
    for fid in free_flow_list:
        n_f = int(instance.flow_n[fid])
        r_set = {
            int(r)
            for r in cand_routes_map[fid]
            if int(instance.route_carrier[int(r)]) not in excl_m
        }
        if not excl_m:
            for r in instance.flow_routes[fid]:
                r_i = int(r)
                if base_x_nom[r_i] > 0:
                    r_set.add(r_i)
        else:
            r_sp = int(instance.flow_spot_route[fid])
            if r_sp >= 0:
                r_set.add(r_sp)
        r_list = sorted(r_set)
        free_flow_routes[fid] = r_list

        # Hint réparé pour force_close (basculer les flux de la compagnie fermée vers SPOT)
        # ou hint partiel conservant les flux non impactés pour démarrer CP-SAT instantanément.
        flow_uses_excl = bool(excl_m) and any(
            base_x_nom[int(r)] > 0 and int(instance.route_carrier[int(r)]) in excl_m
            for r in instance.flow_routes[fid]
        )
        r_sp_fid = int(instance.flow_spot_route[fid])

        f_u: list[cp_model.IntVar] = []
        f_x: list[cp_model.IntVar] = []
        for r in r_list:
            uv = model.new_bool_var(f"u_{r}")
            xv = model.new_int_var(0, n_f, f"x_{r}")
            model.add(xv >= uv)
            model.add(xv <= n_f * uv)
            if use_hint:
                q0 = int(base_x_nom[r])
                model.add_hint(uv, 1 if q0 > 0 else 0)
                model.add_hint(xv, q0)
            elif excl_m:
                q_rep = n_f if (flow_uses_excl and r == r_sp_fid) else (0 if flow_uses_excl else int(base_x_nom[r]))
                model.add_hint(uv, 1 if q_rep > 0 else 0)
                model.add_hint(xv, q_rep)
            u_var[r] = uv
            x_var[r] = xv
            f_u.append(uv)
            f_x.append(xv)

        sum_u = cp_model.LinearExpr.sum(f_u)
        model.add(sum_u >= 1)
        model.add(sum_u <= 2)
        model.add(cp_model.LinearExpr.sum(f_x) == n_f)

        r_arr = np.asarray(r_list, dtype=np.int64)
        sig_cache: dict[bytes, list[tuple[int, Any]]] = {}
        for sc in range(num_s):
            d_mask = dis[sc, r_arr]
            if not np.any(d_mask):
                for r in r_list:
                    scen_free_xs[sc].append((r, x_var[r]))
                continue

            scen_aff_count[sc] += 1
            key = d_mask.tobytes()
            cached = sig_cache.get(key)
            if cached is None:
                alive_r = [r_list[k] for k in range(len(r_list)) if not d_mask[k]]
                model.add(cp_model.LinearExpr.sum([u_var[r] for r in alive_r]) >= 1)
                if len(alive_r) == 1:
                    cached = [(alive_r[0], n_f)]
                else:
                    cached = []
                    xs_vars_sig: list[cp_model.IntVar] = []
                    for r in alive_r:
                        v = model.new_int_var(0, n_f, f"xs_{sc}_{r}")
                        model.add(v <= n_f * u_var[r])
                        model.add(v >= x_var[r])
                        if use_hint:
                            model.add_hint(v, int(base_x_scen[sc, r]))
                        cached.append((r, v))
                        xs_vars_sig.append(v)
                    model.add(cp_model.LinearExpr.sum(xs_vars_sig) == n_f)
                sig_cache[key] = cached
            scen_free_xs[sc].extend(cached)
            scen_aff_deltas[sc].append((r_list, cached))

    # 2. Contraintes de manutention des ports (Éq. 9) vectorisées.
    for sc in range(num_s):
        port_vars: dict[int, list[cp_model.IntVar]] = defaultdict(list)
        port_coeffs: dict[int, list[int]] = defaultdict(list)
        port_const: dict[int, int] = defaultdict(int)
        for r, var_or_c in scen_free_xs[sc]:
            pd = int(instance.route_p_dep[r])
            pa = int(instance.route_p_arr[r])
            if isinstance(var_or_c, int):
                port_const[pd] += var_or_c
                port_const[pa] += var_or_c
            elif pd == pa:
                port_vars[pd].append(var_or_c)
                port_coeffs[pd].append(2)
            else:
                port_vars[pd].append(var_or_c)
                port_coeffs[pd].append(1)
                port_vars[pa].append(var_or_c)
                port_coeffs[pa].append(1)
        for p, v_list in port_vars.items():
            rem_cap = int(instance.port_manut[p]) - int(fixed_port_load[sc, p]) - port_const[p]
            model.add(cp_model.LinearExpr.weighted_sum(v_list, port_coeffs[p]) <= rem_cap)

    # 3. Activation des sites e_{m,t}^s (dédupliquée) et contraintes compagnies.
    e_cache: dict[tuple[int, int, tuple[int, ...]], cp_model.IntVar] = {}
    scen_e_vars: list[list[tuple[int, cp_model.IntVar]]] = [[] for _ in range(num_s)]
    fixed_contracts_cost = np.zeros(num_s, dtype=np.int64)
    seen_max_site_cons: set[tuple[int, int, tuple[int, ...]]] = set()

    scen_carrier_vars: list[dict[int, list[cp_model.IntVar]]] = [
        defaultdict(list) for _ in range(num_s)
    ]
    scen_carrier_const: list[dict[int, int]] = [defaultdict(int) for _ in range(num_s)]
    scen_mt_routes: list[dict[tuple[int, int], list[int]]] = [
        defaultdict(list) for _ in range(num_s)
    ]

    for sc in range(num_s):
        for r, var_or_c in scen_free_xs[sc]:
            m = int(instance.route_carrier[r])
            if isinstance(var_or_c, int):
                scen_carrier_const[sc][m] += var_or_c
            else:
                scen_carrier_vars[sc][m].append(var_or_c)
            if m != spot_m:
                td = int(instance.route_t_dep[r])
                ta = int(instance.route_t_arr[r])
                if not fixed_e_mt[sc, m, td]:
                    scen_mt_routes[sc][(m, td)].append(r)
                if ta != td and not fixed_e_mt[sc, m, ta]:
                    scen_mt_routes[sc][(m, ta)].append(r)

    # Variables partagées w_m et agrégation sites_m pour compagnies à pannes entières.
    shared_w: dict[int, cp_model.IntVar] = {}
    shared_sites_var: dict[int, cp_model.IntVar] = {}
    for m in range(num_m):
        if m == spot_m:
            continue
        if meta.carrier_whole_scen[m] and meta.has_nominal_scen:
            s0 = meta.nominal_scen_id
            if (
                fixed_carrier_load[s0, m] == 0
                and scen_carrier_const[s0].get(m, 0) == 0
                and scen_carrier_vars[s0].get(m)
            ):
                wm = model.new_bool_var(f"w_{m}")
                if use_hint:
                    base_m_load = int(
                        sum(
                            base_x_nom[r]
                            for r in u_var
                            if int(instance.route_carrier[r]) == m
                        )
                    )
                    model.add_hint(wm, 1 if base_m_load > 0 else 0)
                if force_open_carrier == m:
                    model.add(wm == 1)
                shared_w[m] = wm

    for sc in range(num_s):
        for m in range(num_m):
            v_terms = scen_carrier_vars[sc].get(m, [])
            c_term = scen_carrier_const[sc].get(m, 0)
            f_load = int(fixed_carrier_load[sc, m]) + c_term
            if m == spot_m:
                if v_terms:
                    rem = int(instance.carrier_trans[m]) - f_load
                    if rem < int(instance.flow_n.sum()):
                        model.add(cp_model.LinearExpr.sum(v_terms) <= rem)
                continue

            f_sites = int(np.sum(fixed_e_mt[sc, m]))
            fixed_contracts_cost[sc] += f_sites * int(instance.carrier_fixed_cost[m])

            m_e_vars: list[cp_model.IntVar] = []
            for t in range(num_t):
                r_mt = scen_mt_routes[sc].get((m, t))
                if not r_mt:
                    continue
                sig = tuple(sorted(set(r_mt)))
                key = (m, t, sig)
                ev = e_cache.get(key)
                if ev is None:
                    if len(sig) == 1:
                        ev = u_var[sig[0]]
                    else:
                        ev = model.new_bool_var(f"e_{m}_{t}_{len(e_cache)}")
                        model.add_max_equality(ev, [u_var[r] for r in sig])
                        if use_hint:
                            hint_e = 1 if any(base_x_nom[r] > 0 for r in sig) else 0
                            model.add_hint(ev, hint_e)
                    e_cache[key] = ev
                m_e_vars.append(ev)

            # Agrégation des sites en une variable unique pour compagnies entières.
            max_rem_sites = int(instance.carrier_max_sites[m]) - f_sites
            if meta.carrier_whole_scen[m] and meta.has_nominal_scen and m_e_vars:
                if m not in shared_sites_var:
                    sv = model.new_int_var(0, max(0, max_rem_sites), f"sites_{m}")
                    model.add(sv == cp_model.LinearExpr.sum(m_e_vars))
                    if use_hint:
                        s0 = meta.nominal_scen_id
                        used_t = {
                            t
                            for r in u_var
                            if base_x_nom[r] > 0 and int(instance.route_carrier[r]) == m
                            for t in (int(instance.route_t_dep[r]), int(instance.route_t_arr[r]))
                            if not fixed_e_mt[s0, m, t]
                        }
                        model.add_hint(sv, len(used_t))
                    if m in shared_w:
                        model.add(sv <= max_rem_sites * shared_w[m])
                    shared_sites_var[m] = sv
                scen_e_vars[sc].append((m, shared_sites_var[m]))
            elif m_e_vars:
                for ev in m_e_vars:
                    scen_e_vars[sc].append((m, ev))

            # Volume minimal alpha * trans(m), capacité max trans(m) et max_sites.
            if not v_terms and f_load == 0:
                continue
            max_tr = int(instance.carrier_trans[m])
            min_tr = int(instance.carrier_min_trans_int[m])
            load_expr = cp_model.LinearExpr.sum(v_terms) if v_terms else 0

            if f_load > 0:
                if f_load < min_tr:
                    model.add(load_expr >= min_tr - f_load)
                model.add(load_expr <= max_tr - f_load)
                if m_e_vars and m not in shared_sites_var:
                    ms_key = (m, f_sites, tuple(v.index for v in m_e_vars))
                    if ms_key not in seen_max_site_cons:
                        seen_max_site_cons.add(ms_key)
                        model.add(cp_model.LinearExpr.sum(m_e_vars) <= max_rem_sites)
            elif m in shared_w:
                wm = shared_w[m]
                if sc == meta.nominal_scen_id:
                    model.add(load_expr >= min_tr * wm)
                model.add(load_expr <= max_tr * wm)
            else:
                wms = model.new_bool_var(f"w_{sc}_{m}")
                if use_hint:
                    base_sc_m = int(
                        sum(
                            base_x_scen[sc, r]
                            for r in u_var
                            if int(instance.route_carrier[r]) == m
                        )
                    )
                    model.add_hint(wms, 1 if base_sc_m > 0 else 0)
                if force_open_carrier == m and sc == (
                    meta.nominal_scen_id if meta.has_nominal_scen else 0
                ):
                    model.add(wms == 1)
                model.add(load_expr >= min_tr * wms)
                model.add(load_expr <= max_tr * wms)
                # Une seule contrainte creuse au lieu de O(T) contraintes individuelles.
                if m_e_vars:
                    model.add(cp_model.LinearExpr.sum(m_e_vars) <= max_rem_sites * wms)

    # 4. Réutilisation y : uniquement sur les sites réutilisables touchés par free_flows !
    y_out_var: dict[int, cp_model.IntVar] = {}
    y_in_var: dict[int, cp_model.IntVar] = {}
    y_out_cap: dict[int, int] = {}
    y_in_cap: dict[int, int] = {}
    save_m_var: dict[int, cp_model.IntVar] = {}
    fixed_reuse_const = np.zeros(num_s, dtype=np.int64)

    y_out_hint: dict[int, int] = defaultdict(int)
    y_in_hint: dict[int, int] = defaultdict(int)
    active_reutil_sites: set[int] = set()
    if include_reuse and meta.has_nominal_scen and meta.reutil_sites:
        reutil_set = set(meta.reutil_sites)
        for fid in free_flow_list:
            td = int(instance.flow_t_dep[fid])
            ta = int(instance.flow_t_arr[fid])
            if td in reutil_set:
                active_reutil_sites.add(td)
            if ta in reutil_set:
                active_reutil_sites.add(ta)

        # Les sites réutilisables non touchés par free_flows gardent leur gain exact figé.
        for (r1, r2), qy in base_y.items():
            if qy <= 0:
                continue
            t_site = int(instance.route_t_arr[r1])
            if t_site in active_reutil_sites:
                y_out_hint[r1] += qy
                y_in_hint[r2] += qy
            else:
                gain = (
                    int(instance.route_truck_arr_cost[r1])
                    + int(instance.route_truck_dep_cost[r2])
                ) * qy
                alive = (~dis[:, r1]) & (~dis[:, r2])
                fixed_reuse_const[alive] += gain

        if active_reutil_sites:
            arr_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
            dep_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
            for r in u_var:
                m = int(instance.route_carrier[r])
                ta = int(instance.route_t_arr[r])
                td = int(instance.route_t_dep[r])
                if ta in active_reutil_sites:
                    arr_tm[(ta, m)].append(r)
                if td in active_reutil_sites:
                    dep_tm[(td, m)].append(r)
            for r in fixed_x:
                m = int(instance.route_carrier[r])
                ta = int(instance.route_t_arr[r])
                td = int(instance.route_t_dep[r])
                if ta in active_reutil_sites:
                    arr_tm[(ta, m)].append(r)
                if td in active_reutil_sites:
                    dep_tm[(td, m)].append(r)

            z_by_site: dict[int, list[cp_model.IntVar]] = defaultdict(list)
            for (t, m), a_list in arr_tm.items():
                d_list = dep_tm.get((t, m))
                if not d_list:
                    continue
                cap_t = int(instance.site_reutil[t])
                o_vars: list[cp_model.IntVar] = []
                sum_o_max = 0
                for r in a_list:
                    r_cap = (
                        min(cap_t, int(instance.flow_n[instance.route_flow[r]]))
                        if r in x_var
                        else min(cap_t, fixed_x[r])
                    )
                    v = model.new_int_var(0, r_cap, f"yo_{r}")
                    if r in x_var:
                        model.add(v <= x_var[r])
                    if use_hint:
                        model.add_hint(v, min(r_cap, y_out_hint.get(r, 0)))
                    y_out_var[r] = v
                    y_out_cap[r] = r_cap
                    o_vars.append(v)
                    sum_o_max += r_cap

                i_vars: list[cp_model.IntVar] = []
                sum_i_max = 0
                for r in d_list:
                    r_cap = (
                        min(cap_t, int(instance.flow_n[instance.route_flow[r]]))
                        if r in x_var
                        else min(cap_t, fixed_x[r])
                    )
                    v = model.new_int_var(0, r_cap, f"yi_{r}")
                    if r in x_var:
                        model.add(v <= x_var[r])
                    if use_hint:
                        model.add_hint(v, min(r_cap, y_in_hint.get(r, 0)))
                    y_in_var[r] = v
                    y_in_cap[r] = r_cap
                    i_vars.append(v)
                    sum_i_max += r_cap

                z_cap = min(cap_t, sum_o_max, sum_i_max)
                zv = model.new_int_var(0, z_cap, f"z_{t}_{m}")
                model.add(cp_model.LinearExpr.sum(o_vars) == zv)
                model.add(cp_model.LinearExpr.sum(i_vars) == zv)
                if use_hint:
                    z_hint = sum(y_out_hint.get(r, 0) for r in a_list)
                    model.add_hint(zv, min(z_cap, z_hint))
                z_by_site[t].append(zv)

            for t, z_list in z_by_site.items():
                model.add(cp_model.LinearExpr.sum(z_list) <= int(instance.site_reutil[t]))

            # Agrégation save_m (1 variable par compagnie) pour les compagnies entières !
            for m in range(num_m):
                if not meta.carrier_whole_scen[m]:
                    continue
                sv_vars: list[cp_model.IntVar] = []
                sv_coeffs: list[int] = []
                sv_max = 0
                sv_hint = 0
                for r, yv in y_out_var.items():
                    if int(instance.route_carrier[r]) == m:
                        ca = int(instance.route_truck_arr_cost[r])
                        if ca > 0:
                            sv_vars.append(yv)
                            sv_coeffs.append(ca)
                            sv_max += ca * y_out_cap[r]
                            sv_hint += ca * y_out_hint.get(r, 0)
                for r, yv in y_in_var.items():
                    if int(instance.route_carrier[r]) == m:
                        cd = int(instance.route_truck_dep_cost[r])
                        if cd > 0:
                            sv_vars.append(yv)
                            sv_coeffs.append(cd)
                            sv_max += cd * y_in_cap[r]
                            sv_hint += cd * y_in_hint.get(r, 0)
                if sv_vars:
                    sm = model.new_int_var(0, sv_max, f"save_{m}")
                    model.add(sm == cp_model.LinearExpr.weighted_sum(sv_vars, sv_coeffs))
                    if use_hint:
                        model.add_hint(sm, min(sv_max, sv_hint))
                    save_m_var[m] = sm
    elif base_y:
        for (r1, r2), qy in base_y.items():
            if qy > 0:
                gain = (
                    int(instance.route_truck_arr_cost[r1])
                    + int(instance.route_truck_dep_cost[r2])
                ) * qy
                alive = (~dis[:, r1]) & (~dis[:, r2])
                fixed_reuse_const[alive] += gain

    # 5. Variable auxiliaire de coût nominal des flux libres (pour forme différentielle creuse).
    use_diff_scens = [
        sc for sc in range(num_s) if num_free_flows > 0 and scen_aff_count[sc] * 2 < num_free_flows
    ]
    nom_var: cp_model.IntVar | None = None
    if use_diff_scens and x_var:
        nom_v_list = list(x_var.values())
        nom_c_list = [int(instance.route_unit_cost[r]) for r in x_var]
        nom_max = sum(
            int(instance.flow_n[fid])
            * max(int(instance.route_unit_cost[r]) for r in free_flow_routes[fid])
            for fid in free_flow_list
        )
        nom_var = model.new_int_var(0, nom_max, "nom_var")
        model.add(nom_var == cp_model.LinearExpr.weighted_sum(nom_v_list, nom_c_list))
        if use_hint:
            nom_hint = sum(int(instance.route_unit_cost[r]) * int(base_x_nom[r]) for r in x_var)
            model.add_hint(nom_var, nom_hint)

    # 6. Objectif min-max Z >= coût(s) pour tout scénario s.
    scen_hint_costs = np.zeros(num_s, dtype=np.int64)
    for sc in range(num_s):
        free_var_h = sum(
            int(instance.route_unit_cost[r]) * int(base_x_scen[sc, r])
            for r, _ in scen_free_xs[sc]
        )
        e_check = np.zeros((num_m, num_t), dtype=np.int8)
        for r in np.flatnonzero(base_x_scen[sc] > 0):
            m_r = int(instance.route_carrier[r])
            if m_r != spot_m:
                e_check[m_r, int(instance.route_t_dep[r])] = 1
                e_check[m_r, int(instance.route_t_arr[r])] = 1
        tot_fix_h = int(np.dot(e_check.sum(axis=1), instance.carrier_fixed_cost))

        reuse_h = int(fixed_reuse_const[sc])
        if y_out_var:
            for r in y_out_var:
                if not dis[sc, r]:
                    reuse_h += int(instance.route_truck_arr_cost[r]) * y_out_hint.get(r, 0)
            for r in y_in_var:
                if not dis[sc, r]:
                    reuse_h += int(instance.route_truck_dep_cost[r]) * y_in_hint.get(r, 0)
        scen_hint_costs[sc] = int(fixed_var_cost[sc]) + free_var_h + tot_fix_h - reuse_h

    z_hint = int(scen_hint_costs.max())
    # Pour les voisinages forcés (ouverture/fermeture), relâche la borne supérieure de Z afin que
    # CP-SAT trouve vite un premier point faisable (ex. bascule SPOT) avant de descendre sous z_hint.
    if not use_hint:
        _, _, base_sc_full, _, _ = _eval_x_scenarios(instance, base_x)
        z_ref = max(z_hint, _eval_y_worst_cost(instance, base_sc_full, base_y))
        z_ub = z_ref + 25_000_000
    else:
        z_ub = z_hint
    z_var = model.new_int_var(0, z_ub, "Z")
    if use_hint:
        model.add_hint(z_var, z_hint)

    diff_set = set(use_diff_scens)
    # Sépare les variables y non agrégées par save_m (compagnies à pannes partielles).
    part_yo = [
        (r, yv, int(instance.route_truck_arr_cost[r]))
        for r, yv in y_out_var.items()
        if int(instance.route_carrier[r]) not in save_m_var
        and int(instance.route_truck_arr_cost[r]) > 0
    ]
    part_yi = [
        (r, yv, int(instance.route_truck_dep_cost[r]))
        for r, yv in y_in_var.items()
        if int(instance.route_carrier[r]) not in save_m_var
        and int(instance.route_truck_dep_cost[r]) > 0
    ]

    for sc in range(num_s):
        const_sc = (
            int(fixed_var_cost[sc])
            + int(fixed_contracts_cost[sc])
            - int(fixed_reuse_const[sc])
        )
        o_vars_sc: list[cp_model.IntVar] = [z_var]
        o_coeffs_sc: list[int] = [-1]

        if sc in diff_set and nom_var is not None:
            o_vars_sc.append(nom_var)
            o_coeffs_sc.append(1)
            for r_list, cached in scen_aff_deltas[sc]:
                for r in r_list:
                    o_vars_sc.append(x_var[r])
                    o_coeffs_sc.append(-int(instance.route_unit_cost[r]))
                for r, var_or_c in cached:
                    uc = int(instance.route_unit_cost[r])
                    if isinstance(var_or_c, int):
                        const_sc += uc * var_or_c
                    else:
                        o_vars_sc.append(var_or_c)
                        o_coeffs_sc.append(uc)
        else:
            for r, var_or_c in scen_free_xs[sc]:
                uc = int(instance.route_unit_cost[r])
                if isinstance(var_or_c, int):
                    const_sc += uc * var_or_c
                else:
                    o_vars_sc.append(var_or_c)
                    o_coeffs_sc.append(uc)

        for m, ev in scen_e_vars[sc]:
            fc = int(instance.carrier_fixed_cost[m])
            if fc > 0:
                o_vars_sc.append(ev)
                o_coeffs_sc.append(fc)

        for m, sm in save_m_var.items():
            if meta.scen_carrier_alive[sc, m]:
                o_vars_sc.append(sm)
                o_coeffs_sc.append(-1)

        for r, yv, ca in part_yo:
            if not dis[sc, r]:
                o_vars_sc.append(yv)
                o_coeffs_sc.append(-ca)
        for r, yv, cd in part_yi:
            if not dis[sc, r]:
                o_vars_sc.append(yv)
                o_coeffs_sc.append(-cd)

        model.add(cp_model.LinearExpr.weighted_sum(o_vars_sc, o_coeffs_sc) <= -const_sc)

    model.minimize(z_var)

    # Prépare la partie figée de y (sites non touchés) pour reconstruction instantanée.
    fixed_y_untouched = {
        k: v
        for k, v in base_y.items()
        if v > 0 and int(instance.route_t_arr[k[0]]) not in active_reutil_sites
    }

    def extract_fn(
        value_fn: Any,
    ) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[tuple[int, int], int]]:
        """Extrait ``(x_map, y_out_map, y_in_map, fixed_y_untouched)``."""
        x_out = dict(fixed_x)
        for r, xv in x_var.items():
            val = int(value_fn(xv))
            if val > 0:
                x_out[r] = val
        yo_out: dict[int, int] = {}
        yi_out: dict[int, int] = {}
        if meta.whole_carrier_scens and y_out_var:
            for r, yv in y_out_var.items():
                val = int(value_fn(yv))
                if val > 0:
                    yo_out[r] = val
            for r, yv in y_in_var.items():
                val = int(value_fn(yv))
                if val > 0:
                    yi_out[r] = val
        return x_out, yo_out, yi_out, fixed_y_untouched

    return model, extract_fn, z_hint


def _run_cpsat_model(
    instance: Instance,
    meta: _InstanceMeta,
    manager: SolutionManager[Instance, Solution],
    model: cp_model.CpModel,
    extract_fn: Any,
    time_limit: float,
    workers: int,
    seed: int,
    best_true_cost: float,
    fast_presolve: bool = True,
) -> tuple[str, float, float, dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
    """Exécute CP-SAT avec callback live connecté à ``manager.submit``."""
    state: dict[str, Any] = {
        "best_true": best_true_cost,
        "best_x": None,
        "best_y": None,
    }

    def handle_extracted(
        raw_sol: tuple[dict[int, int], dict[int, int], dict[int, int], dict[tuple[int, int], int]],
        fast_mode: bool,
    ) -> None:
        x_map, yo_map, yi_map, fixed_y_part = raw_sol
        if meta.whole_carrier_scens and (yo_map or fixed_y_part):
            y_map = dict(fixed_y_part)
            y_map.update(_match_marginals_to_y(instance, yo_map, yi_map))
            _, _, base_sc, _, _ = _eval_x_scenarios(instance, x_map)
            true_cost = float(_eval_y_worst_cost(instance, base_sc, y_map))
        else:
            y_map, true_cost_int = compute_minmax_reuse(
                instance,
                x_map,
                meta,
                solve_mip=not fast_mode,
                mip_time_limit=0.15 if fast_mode else 0.3,
            )
            true_cost = float(true_cost_int)

        if true_cost < state["best_true"] - 1e-9 or state["best_x"] is None:
            sol = Solution(x=x_map, y=y_map)
            accepted, res = manager.submit(sol, solver_name="exact_cpsat")
            if res.feasible and res.cost < state["best_true"] - 1e-9:
                state["best_true"] = res.cost
                state["best_x"] = x_map
                state["best_y"] = y_map
            elif accepted or (res.feasible and state["best_x"] is None):
                state["best_true"] = min(state["best_true"], res.cost)
                state["best_x"] = x_map
                state["best_y"] = y_map

    class _LiveCallback(cp_model.CpSolverSolutionCallback):
        def __init__(self) -> None:
            super().__init__()
            self.last_cp_obj = float("inf")
            self.last_eval_t = 0.0

        def on_solution_callback(self) -> None:
            obj = float(self.objective_value)
            if obj < self.last_cp_obj - 1e-9:
                self.last_cp_obj = obj
                now = time.perf_counter()
                # Évite d'engorger le thread de callback CP-SAT sur les instances à pannes partielles.
                if not meta.whole_carrier_scens and (now - self.last_eval_t) < 0.35:
                    return
                self.last_eval_t = now
                raw = extract_fn(self.value)
                handle_extracted(raw, fast_mode=True)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.5, time_limit)
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = int(seed)
    solver.parameters.log_search_progress = False
    if fast_presolve:
        # Désactive le probing coûteux (~2.5s) et le graphe de symétrie pour démarrer la recherche vite.
        solver.parameters.cp_model_probing_level = 0
        solver.parameters.symmetry_level = 0

    cb = _LiveCallback()
    status = solver.solve(model, cb)
    status_name = solver.status_name(status)
    best_bound = float(solver.best_objective_bound)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        final_obj = float(solver.objective_value)
        final_raw = extract_fn(solver.value)
        handle_extracted(final_raw, fast_mode=False)
    else:
        final_obj = float("inf")

    return (
        status_name,
        final_obj,
        best_bound,
        state["best_x"],
        state["best_y"],
        state["best_true"],
    )


@dataclass
class _LnsMoveSpec:
    """Spécification complète d'un sous-problème CP-SAT LNS ciblé."""

    name: str
    free_flows: set[int]
    focus_carriers: set[int]
    force_open_carrier: int | None = None
    force_close_carriers: set[int] | None = None
    time_weight: float = 1.0
    max_per_carrier: int = 3


def _build_dormant_wakeup_move(
    instance: Instance,
    x_nom: np.ndarray,
    port_load: np.ndarray,
    carrier_load: np.ndarray,
    m_open: int,
    rng: np.random.Generator,
    force_open: bool,
    hub_slack: int = 0,
    target_flows: int = 52,
) -> _LnsMoveSpec:
    """Voisinage Réveil Compagnie Dormante : flux SPOT/coûteux sur <= max_sites hubs + déblocage ports."""
    num_f = instance.num_flows
    spot_m = instance.spot_carrier_id
    max_sites = int(instance.carrier_max_sites[m_open])
    min_tr_m = int(instance.carrier_min_trans_int[m_open])
    port_slack = instance.port_manut - np.max(port_load, axis=0)

    # Évalue chaque flux disposant d'au moins une route sur m_open (en tenant compte du slack portuaire).
    flow_info: list[tuple[float, int, int, bool, int, int, int, int]] = []
    cand_ports_weight: dict[int, int] = defaultdict(int)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        rm = rs[instance.route_carrier[rs] == m_open]
        if rm.size == 0:
            continue
        best_idx = int(np.argmin(instance.route_unit_cost[rm]))
        r_best = int(rm[best_idx])
        min_uc = int(instance.route_unit_cost[r_best])
        cur_c = int(np.dot(x_nom[rs], instance.route_unit_cost[rs]))
        n_f = int(instance.flow_n[fid])
        gain_est = cur_c - n_f * min_uc
        act_r = rs[x_nom[rs] > 0]
        is_spot = bool(np.any(instance.route_carrier[act_r] == spot_m))
        cur_ports = set(instance.route_p_dep[act_r].tolist() + instance.route_p_arr[act_r].tolist())
        # Bonus si le flux occupe déjà un port de m_open (bascule à delta portuaire nul !).
        pd_b, pa_b = int(instance.route_p_dep[r_best]), int(instance.route_p_arr[r_best])
        port_free = (pd_b in cur_ports or int(port_slack[pd_b]) >= n_f) and (
            pa_b in cur_ports or int(port_slack[pa_b]) >= n_f
        )
        score = float(gain_est) + (450.0 * n_f if is_spot else 0.0) + (300.0 * n_f if port_free else 0.0)
        if gain_est > -600 * n_f or is_spot:
            td = int(instance.flow_t_dep[fid])
            ta = int(instance.flow_t_arr[fid])
            flow_info.append((score, gain_est, n_f, is_spot, fid, td, ta, r_best))
            if gain_est > 0:
                cand_ports_weight[pd_b] += n_f
                cand_ports_weight[pa_b] += n_f

    # Sélection gloutonne du sous-graphe de hubs le plus rentable (<= max_sites + hub_slack).
    noise = rng.uniform(0.88, 1.12, size=instance.num_sites) if hub_slack > 0 else np.ones(instance.num_sites)
    hub_cap = min(instance.num_sites, max_sites + hub_slack)
    hubs: set[int] = set()
    inc_score = np.zeros(instance.num_sites, dtype=np.float64)
    for score, _g, _n, _sp, _fid, td, ta, _rb in flow_info:
        if score > 0:
            inc_score[td] += score
            inc_score[ta] += score

    while len(hubs) < hub_cap:
        best_t = -1
        best_val = -1.0
        for t in range(instance.num_sites):
            if t in hubs or inc_score[t] <= 0:
                continue
            covered_gain = 0.0
            for score, _g, _n, _sp, _fid, td, ta, _rb in flow_info:
                if score <= 0:
                    continue
                if (td == t and (ta in hubs or ta == t)) or (ta == t and td in hubs):
                    covered_gain += score
            val = (covered_gain + 0.08 * inc_score[t]) * float(noise[t])
            if val > best_val:
                best_val = val
                best_t = t
        if best_t < 0:
            break
        hubs.add(best_t)

    # 1) Flux internes aux hubs sélectionnés (mix équilibré SPOT + réguliers rentables).
    inside = [it for it in flow_info if it[5] in hubs and it[6] in hubs]
    inside.sort(key=lambda it: (it[1] > 0, it[0], it[2]), reverse=True)
    selected: set[int] = set()
    port_reserve = 14
    for it in inside[: max(24, target_flows - port_reserve)]:
        selected.add(it[4])

    # 2) Vérifie le volume survivant de m_open dans chaque scénario de grève et renforce si tendu.
    rm_all = np.flatnonzero(instance.route_carrier == m_open)
    for sc in range(instance.num_scenarios):
        alive_sel = {
            int(instance.route_flow[r])
            for r in rm_all
            if not instance.scenario_disabled[sc, r] and int(instance.route_flow[r]) in selected
        }
        surv_vol = sum(int(instance.flow_n[f]) for f in alive_sel)
        if 0 < surv_vol < int(1.4 * min_tr_m) and len(selected) < target_flows - 10:
            # Ajoute des flux internes aux hubs vivants sur m_open dans ce scénario sc.
            boosters = [
                it
                for it in inside
                if it[4] not in selected
                and np.any(
                    (instance.route_carrier[instance.flow_routes[it[4]]] == m_open)
                    & (~instance.scenario_disabled[sc, instance.flow_routes[it[4]]])
                )
            ]
            boosters.sort(key=lambda it: (it[2], it[0]), reverse=True)
            for it in boosters[:4]:
                selected.add(it[4])
                surv_vol += it[2]
                if surv_vol >= int(1.5 * min_tr_m) or len(selected) >= target_flows - 10:
                    break

    # 3) Déblocage portuaire CRUCIAl : libère des flux occupant les ports saturés par m_open
    # (notamment sur les compagnies à fort slack comme m=6/7/9) afin de libérer manut !
    needed_ports: dict[int, int] = defaultdict(int)
    for it in inside:
        if it[4] in selected:
            rb = it[7]
            needed_ports[int(instance.route_p_dep[rb])] += it[2]
            needed_ports[int(instance.route_p_arr[rb])] += it[2]
    tight_ports = {
        p
        for p, req in sorted(needed_ports.items(), key=lambda kv: kv[1], reverse=True)
        if int(port_slack[p]) < max(1500, req)
    }
    if tight_ports and len(selected) < target_flows:
        # Priorise les flux qui (a) utilisent un port saturé de m_open, (b) sont sur une compagnie avec slack,
        # et (c) idéalement touchent aussi les hubs de m_open (échange direct à coût portuaire nul !).
        min_c_slack = np.min(carrier_load, axis=0) - instance.carrier_min_trans_int
        relieve: list[tuple[int, int, int, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            hit = sum(
                1
                for r in act
                if int(instance.route_p_dep[r]) in tight_ports
                or int(instance.route_p_arr[r]) in tight_ports
            )
            if hit == 0:
                continue
            in_h = int(int(instance.flow_t_dep[fid]) in hubs) + int(int(instance.flow_t_arr[fid]) in hubs)
            has_m = int(np.any(instance.route_carrier[rs] == m_open))
            c_ok = int(
                all(
                    int(instance.route_carrier[r]) == spot_m
                    or int(min_c_slack[int(instance.route_carrier[r])]) >= int(instance.flow_n[fid])
                    for r in act
                )
            )
            relieve.append((in_h * 2 + has_m, c_ok, hit * int(instance.flow_n[fid]), fid))
        relieve.sort(reverse=True)
        for _a, _b, _c, fid in relieve[: max(0, target_flows - len(selected))]:
            selected.add(fid)

    # 4) Complète avec les meilleurs flux frontière de m_open si sous la cible.
    if len(selected) < target_flows:
        border = [
            it for it in flow_info
            if it[4] not in selected and (it[5] in hubs or it[6] in hubs)
        ]
        border.sort(key=lambda it: (it[1] > 0, it[0], it[2]), reverse=True)
        for it in border[: max(0, target_flows - len(selected))]:
            selected.add(it[4])

    tag = f"dormant_force_m{m_open}" if force_open else f"dormant_wake_m{m_open}"
    return _LnsMoveSpec(
        name=tag,
        free_flows=selected,
        focus_carriers={m_open},
        force_open_carrier=m_open if force_open else None,
        force_close_carriers=None,
        time_weight=1.4 if force_open else 1.4,
        max_per_carrier=2,
    )


def _build_consolidate_fixed_move(
    instance: Instance,
    x_nom: np.ndarray,
    carrier_load: np.ndarray,
    flow_carriers: list[set[int]],
    flow_spot_vol: np.ndarray,
    rng: np.random.Generator,
    rank_offset: int,
    force_close: bool,
    target_flows: int = 48,
) -> _LnsMoveSpec | None:
    """Voisinage Consolidation Contrats Fixes : libère les 1-2 compagnies au pire coût_fixe/volume."""
    num_f = instance.num_flows
    spot_m = instance.spot_carrier_id
    reg_carriers = [m for m in range(instance.num_carriers) if m != spot_m]

    # Calcule coût_fixe / volume et les sites actifs de chaque compagnie active.
    carrier_stats: list[tuple[float, int, int, int, set[int], list[int]]] = []
    for m in reg_carriers:
        rm = np.flatnonzero((instance.route_carrier == m) & (x_nom > 0))
        vol = int(x_nom[rm].sum())
        if vol <= 0:
            continue
        sites_m = set(instance.route_t_dep[rm].tolist() + instance.route_t_arr[rm].tolist())
        fc = len(sites_m) * int(instance.carrier_fixed_cost[m])
        ratio = float(fc) / float(max(1, vol))
        m_flows = [fid for fid in range(num_f) if m in flow_carriers[fid]]
        carrier_stats.append((ratio, fc, vol, m, sites_m, m_flows))

    if not carrier_stats:
        return None
    carrier_stats.sort(reverse=True)

    # Sélectionne 1 ou 2 compagnies les moins rentables (dont tous les flux tiennent dans la fenêtre).
    idx0 = rank_offset % min(4, len(carrier_stats))
    _, _, _, m0, sites0, flows0 = carrier_stats[idx0]
    chosen_m: list[int] = [m0]
    selected: set[int] = set(flows0)
    shared_sites: set[int] = set(sites0)

    # Si une 2e compagnie au pire ratio rentre sans exploser la fenêtre (<= 38 flux), on la joint !
    for k, (_rat, _fc, _vol, m_other, sites_other, flows_other) in enumerate(carrier_stats):
        if k == idx0:
            continue
        if len(selected | set(flows_other)) <= min(38, target_flows - 10):
            chosen_m.append(m_other)
            selected.update(flows_other)
            shared_sites.update(sites_other)
            break

    # Ajoute 1 compagnie voisine peu saturée (ou ses flux partageant des sites) + flux SPOT.
    neighbor_cands: list[tuple[float, int, list[int]]] = []
    for _rat, _fc, vol, m_nb, sites_nb, flows_nb in carrier_stats:
        if m_nb in chosen_m:
            continue
        overlap = len(sites_nb & shared_sites)
        slack = max(0.0, 1.0 - float(np.max(carrier_load[:, m_nb])) / max(1.0, float(instance.carrier_trans[m_nb])))
        site_slack = max(0, int(instance.carrier_max_sites[m_nb]) - len(sites_nb))
        score_nb = overlap * 3.0 + slack * 10.0 + site_slack * 4.0
        neighbor_cands.append((score_nb, m_nb, flows_nb))
    neighbor_cands.sort(reverse=True)

    focus_set = set(chosen_m)
    if neighbor_cands:
        nb_pick = neighbor_cands[int(rng.integers(0, min(2, len(neighbor_cands))))]
        m_nb, flows_nb = nb_pick[1], nb_pick[2]
        focus_set.add(m_nb)
        # Repère les sites "faibles" (1-2 flux seulement) de m_nb pour permettre l'éviction/échange de sites !
        site_deg_nb: dict[int, int] = defaultdict(int)
        for f in flows_nb:
            site_deg_nb[int(instance.flow_t_dep[f])] += 1
            site_deg_nb[int(instance.flow_t_arr[f])] += 1
        nb_ranked = sorted(
            [f for f in flows_nb if f not in selected],
            key=lambda f: (
                int(site_deg_nb[int(instance.flow_t_dep[f])] <= 2 or site_deg_nb[int(instance.flow_t_arr[f])] <= 2),
                int(int(instance.flow_t_dep[f]) in shared_sites)
                + int(int(instance.flow_t_arr[f]) in shared_sites),
                -int(instance.flow_n[f]),
            ),
            reverse=True,
        )
        rem_room = max(0, target_flows - len(selected))
        take_nb = min(len(nb_ranked), max(10, (rem_room * 2) // 3))
        selected.update(nb_ranked[:take_nb])

    # Complète avec les flux SPOT partageant ces sites (pour amortir les contrats fixes ou combler min_trans).
    if len(selected) < target_flows:
        spot_cands = [
            (
                int(int(instance.flow_t_dep[f]) in shared_sites)
                + int(int(instance.flow_t_arr[f]) in shared_sites),
                int(flow_spot_vol[f]),
                f,
            )
            for f in range(num_f)
            if f not in selected and flow_spot_vol[f] > 0
        ]
        spot_cands.sort(reverse=True)
        for _ov, _sv, fid in spot_cands[: max(0, target_flows - len(selected))]:
            selected.add(fid)

    # Ne force la fermeture que si tous les flux de m0 sont bien libérés et fenêtre raisonnable.
    do_force_close = force_close and set(flows0).issubset(selected) and len(flows0) <= 24
    close_set = {m0} if do_force_close else None
    tag = f"consolidate_close_m{m0}" if do_force_close else f"consolidate_free_m{m0}"
    return _LnsMoveSpec(
        name=tag,
        free_flows=selected,
        focus_carriers=focus_set,
        force_open_carrier=None,
        force_close_carriers=close_set,
        time_weight=1.3 if do_force_close else 1.4,
        max_per_carrier=2,
    )


def _rank_dormant_carriers(
    instance: Instance, x_nom: np.ndarray, inactive_m: list[int]
) -> list[tuple[int, int]]:
    """Classe les compagnies dormantes par potentiel net estimé sur leurs top max_sites hubs."""
    ranked: list[tuple[int, int]] = []
    flow_cur = np.zeros(instance.num_flows, dtype=np.int64)
    for fid in range(instance.num_flows):
        rs = instance.flow_routes[fid]
        flow_cur[fid] = int(np.dot(x_nom[rs], instance.route_unit_cost[rs]))

    for m in inactive_m:
        site_gain = np.zeros(instance.num_sites, dtype=np.int64)
        gains_list: list[tuple[int, int, int]] = []
        for fid in range(instance.num_flows):
            rs = instance.flow_routes[fid]
            rm = rs[instance.route_carrier[rs] == m]
            if rm.size == 0:
                continue
            g = int(flow_cur[fid]) - int(instance.flow_n[fid]) * int(instance.route_unit_cost[rm].min())
            if g > 0:
                td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
                site_gain[td] += g
                site_gain[ta] += g
                gains_list.append((g, td, ta))
        top_h = set(np.argsort(-site_gain)[: int(instance.carrier_max_sites[m])].tolist())
        gross = sum(g for g, td, ta in gains_list if td in top_h and ta in top_h)
        net_est = gross - int(instance.carrier_max_sites[m]) * int(instance.carrier_fixed_cost[m])
        ranked.append((net_est, m))
    ranked.sort(reverse=True)
    return ranked


def _pick_lns_neighborhood(
    instance: Instance,
    meta: _InstanceMeta,
    current_x: dict[int, int],
    iteration: int,
    rng: np.random.Generator,
    target_size: int,
) -> _LnsMoveSpec:
    """Sélectionne dynamiquement un voisinage structuré adapté au profil de la solution courante."""
    num_f = instance.num_flows
    spot_m = instance.spot_carrier_id
    x_nom, x_scen, base_sc, port_load, carrier_load = _eval_x_scenarios(instance, current_x)

    flow_carriers: list[set[int]] = []
    flow_spot_vol = np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        cs: set[int] = set()
        for r in rs:
            q = int(x_nom[r])
            if q > 0:
                m = int(instance.route_carrier[r])
                cs.add(m)
                if m == spot_m:
                    flow_spot_vol[fid] += q
        flow_carriers.append(cs)

    reg_carriers = [m for m in range(instance.num_carriers) if m != spot_m]
    active_m = [m for m in reg_carriers if np.any(carrier_load[:, m] > 0)]
    inactive_m = [m for m in reg_carriers if not np.any(carrier_load[:, m] > 0)]

    dormant_ranked = _rank_dormant_carriers(instance, x_nom, inactive_m) if inactive_m else []
    promising_dormant = [m for net, m in dormant_ranked if net > -500_000]

    # Calcule le pire ratio coût_fixe/volume parmi les compagnies actives.
    max_fc_ratio = 0.0
    for m in active_m:
        rm = np.flatnonzero((instance.route_carrier == m) & (x_nom > 0))
        vol = int(x_nom[rm].sum())
        if vol > 0:
            n_s = len(set(instance.route_t_dep[rm].tolist() + instance.route_t_arr[rm].tolist()))
            max_fc_ratio = max(max_fc_ratio, float(n_s * int(instance.carrier_fixed_cost[m])) / vol)

    # Planification adaptative au profil :
    # - Si compagnies dormantes prometteuses (ex. strikes) : priorité au Réveil Compagnie Dormante !
    # - Sinon / en alternance : priorité à Consolidation Contrats Fixes (ex. reliability / alliances).
    if promising_dormant:
        schedule = (
            "dormant_wake",
            "consolidate_free",
            "spot_big",
            "dormant_force",
            "dormant_wake",
            "worst_scen",
            "reutil_sites",
            "bottleneck_swap",
        )
    elif max_fc_ratio >= 550.0:
        schedule = (
            "consolidate_free",
            "spot_big",
            "worst_scen",
            "consolidate_close",
            "consolidate_free",
            "reutil_sites",
            "bottleneck_swap",
            "diversify",
        )
    else:
        schedule = (
            "consolidate_free",
            "worst_scen",
            "spot_big",
            "reutil_sites",
            "bottleneck_swap",
            "consolidate_close",
            "diversify",
        )

    action = schedule[iteration % len(schedule)]

    if action in ("dormant_force", "dormant_wake") and dormant_ranked:
        pool_d = promising_dormant if promising_dormant else [m for _, m in dormant_ranked]
        m_open = pool_d[(iteration // 2) % len(pool_d)]
        hub_slack = 0 if (iteration % 4) < 2 else 2
        t_flows = int(min(55, max(42, target_size + 16)))
        return _build_dormant_wakeup_move(
            instance=instance,
            x_nom=x_nom,
            port_load=port_load,
            carrier_load=carrier_load,
            m_open=m_open,
            rng=rng,
            force_open=(action == "dormant_force"),
            hub_slack=hub_slack,
            target_flows=t_flows,
        )

    if action in ("consolidate_free", "consolidate_close") and active_m:
        t_flows = int(min(54, max(38, target_size + 12)))
        move = _build_consolidate_fixed_move(
            instance=instance,
            x_nom=x_nom,
            carrier_load=carrier_load,
            flow_carriers=flow_carriers,
            flow_spot_vol=flow_spot_vol,
            rng=rng,
            rank_offset=iteration // 2,
            force_close=(action == "consolidate_close"),
            target_flows=t_flows,
        )
        if move is not None:
            return move

    selected: set[int] = set()
    if action == "spot_big":
        spot_flows = np.flatnonzero(flow_spot_vol > 0)
        order = sorted(spot_flows.tolist(), key=lambda f: int(flow_spot_vol[f]), reverse=True)
        selected.update(order[: max(14, target_size // 2)])
        for fid in np.argsort(-instance.flow_n).tolist():
            if len(selected) >= target_size:
                break
            if rng.random() < 0.7:
                selected.add(int(fid))

    elif action == "worst_scen":
        worst_scens = np.argsort(-base_sc)[:3]
        s0 = meta.nominal_scen_id if meta.has_nominal_scen else 0
        flow_delta = np.zeros(num_f, dtype=np.int64)
        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            uc = instance.route_unit_cost[rs]
            c0 = int(np.dot(x_scen[s0, rs], uc))
            cw = max(int(np.dot(x_scen[int(ws), rs], uc)) for ws in worst_scens)
            flow_delta[fid] = cw - c0
        for fid in np.argsort(-flow_delta).tolist()[:target_size]:
            if flow_delta[fid] > 0 or len(selected) < target_size // 2:
                selected.add(int(fid))
        ws0 = int(worst_scens[0])
        port_ratio = port_load[ws0] / np.maximum(1, instance.port_manut)
        hot_ports = set(int(p) for p in np.argsort(-port_ratio)[:5])
        for fid in rng.permutation(num_f):
            if len(selected) >= target_size:
                break
            rs = instance.flow_routes[int(fid)]
            act = rs[x_nom[rs] > 0]
            if any(
                int(instance.route_p_dep[r]) in hot_ports
                or int(instance.route_p_arr[r]) in hot_ports
                for r in act
            ):
                selected.add(int(fid))

    elif action == "reutil_sites":
        pool_sites = list(meta.reutil_sites) if meta.reutil_sites else list(range(instance.num_sites))
        chosen_sites = set(
            int(t) for t in rng.choice(pool_sites, size=min(3, len(pool_sites)), replace=False)
        )
        for fid in range(num_f):
            if (
                int(instance.flow_t_dep[fid]) in chosen_sites
                or int(instance.flow_t_arr[fid]) in chosen_sites
            ):
                selected.add(fid)
        if len(selected) > target_size + 12:
            ordered = sorted(selected, key=lambda f: int(instance.flow_n[f]), reverse=True)
            selected = set(ordered[: target_size + 12])

    elif action == "bottleneck_swap":
        ws = int(np.argmax(base_sc))
        failing_f: list[tuple[int, int]] = []
        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            if np.any(instance.scenario_disabled[ws, act]):
                failing_f.append((int(instance.flow_n[fid]), fid))
        failing_f.sort(reverse=True)
        for _, fid in failing_f[: max(10, target_size // 2)]:
            selected.add(fid)
        ratios = [
            (float(carrier_load[ws, m]) / max(1.0, float(instance.carrier_trans[m])), m)
            for m in active_m
        ]
        ratios.sort(reverse=True)
        hot_m = {m for _, m in ratios[:2]}
        hot_flows = [
            (int(instance.flow_n[f]), f)
            for f in range(num_f)
            if f not in selected and (flow_carriers[f] & hot_m)
        ]
        hot_flows.sort(reverse=True)
        for _, fid in hot_flows[: max(0, target_size - len(selected))]:
            selected.add(fid)

    else:
        top_big = np.argsort(-instance.flow_n)[: max(8, target_size // 3)]
        selected.update(int(f) for f in top_big)

    if len(selected) < target_size:
        rem = [f for f in range(num_f) if f not in selected]
        weights = np.array([float(instance.flow_n[f]) + 40.0 for f in rem], dtype=np.float64)
        weights /= weights.sum()
        need = min(len(rem), target_size - len(selected))
        picks = rng.choice(rem, size=need, replace=False, p=weights)
        selected.update(int(f) for f in picks)

    return _LnsMoveSpec(
        name=action,
        free_flows=selected,
        focus_carriers=set(),
        time_weight=1.0,
        max_per_carrier=2,
    )


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 60.0,
    seed: int = 42,
) -> None:
    """Optimise une instance KIRO 2026 via CP-SAT LNS ciblé multi-cœurs et polissage exact de y."""
    t_start = time.perf_counter()
    deadline = t_start + max(1.0, float(time_limit))
    rng = np.random.default_rng(seed)

    env_w = os.environ.get("KIRO_CPSAT_WORKERS")
    if env_w is not None and env_w.isdigit():
        num_workers = max(1, int(env_w))
    else:
        cpu = os.cpu_count() or 8
        # Exploite les 16 cœurs locaux disponibles pour le portefeuille parallèle CP-SAT.
        num_workers = min(16, cpu)

    meta = _analyze_instance(instance)

    # Phase 0 : warm-start depuis manager (ou baseline si absent) + réutilisation pire-cas exacte.
    best_sol, best_cost = manager.load_best_with_cost()
    had_warm_start = best_sol is not None
    if best_sol is None:
        baseline_solver.solve(
            instance, manager, time_limit=min(5.0, time_limit * 0.15), seed=seed
        )
        best_sol, best_cost = manager.load_best_with_cost()
    if best_sol is None:
        return

    cur_x = dict(best_sol.x)
    cur_y, y_cost = compute_minmax_reuse(
        instance, cur_x, meta, solve_mip=True, mip_time_limit=0.6
    )
    if float(y_cost) < best_cost - 1e-9:
        accepted, res = manager.submit(Solution(x=cur_x, y=cur_y), solver_name="exact_cpsat")
        if accepted and res.feasible:
            best_cost = res.cost
    else:
        cur_y = dict(best_sol.y)

    mode_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"iters": 0.0, "gains": 0.0, "delta": 0.0, "time": 0.0}
    )
    stats: dict[str, Any] = {
        "instance": instance.name,
        "initial_cost": best_cost,
        "phase1_status": "SKIPPED",
        "phase1_bound": float("nan"),
        "lns_iters": 0,
        "lns_gains": 0,
        "lns_opt": 0,
        "lns_total_time": 0.0,
        "lns_avg_time": 0.0,
        "mode_stats": mode_stats,
        "phase3_status": "SKIPPED",
        "global_lower_bound": float("nan"),
        "final_cost": best_cost,
        "elapsed": 0.0,
    }

    # Phase 1 : globale compacte uniquement sans warm-start ou si budget >= 90s.
    rem_total = deadline - time.perf_counter()
    if rem_total > 12.0 and (not had_warm_start or time_limit >= 90.0):
        p1_budget = max(5.0, min(rem_total * 0.18, 12.0))
        max_c = 4 if meta.whole_carrier_scens else 6
        cand_map = _select_compact_routes(instance, cur_x, meta, max_carriers_per_flow=max_c)
        all_flows = set(range(instance.num_flows))
        p1_model, p1_extract, _ = _build_cp_model(
            instance=instance,
            meta=meta,
            base_x=cur_x,
            base_y=cur_y,
            free_flows=all_flows,
            cand_routes_map=cand_map,
            include_reuse=meta.whole_carrier_scens,
        )
        p1_status, _p1_obj, p1_lb, p1_x, p1_y, p1_true = _run_cpsat_model(
            instance=instance,
            meta=meta,
            manager=manager,
            model=p1_model,
            extract_fn=p1_extract,
            time_limit=p1_budget,
            workers=num_workers,
            seed=seed,
            best_true_cost=best_cost,
            fast_presolve=True,
        )
        stats["phase1_status"] = p1_status
        stats["phase1_bound"] = p1_lb
        if p1_x is not None and p1_true < best_cost - 1e-9:
            cur_x = p1_x
            cur_y = p1_y if p1_y is not None else cur_y
            best_cost = p1_true

    # Synchronise au cas où un autre processus a mis à jour best_solutions.
    latest_sol, latest_cost = manager.load_best_with_cost()
    if latest_sol is not None and latest_cost < best_cost - 1e-9:
        cur_x = dict(latest_sol.x)
        cur_y = dict(latest_sol.y)
        best_cost = latest_cost

    # Phase 2 : CP-SAT LNS ciblé (Réveil Compagnie Dormante + Consolidation Contrats Fixes + classiques).
    all_routes_map = {
        fid: [int(r) for r in instance.flow_routes[fid]]
        for fid in range(instance.num_flows)
    }
    reserve_p3 = min(25.0, time_limit * 0.20) if time_limit >= 120.0 else 0.0
    lns_deadline = deadline - reserve_p3
    target_size = 24 if meta.whole_carrier_scens else 28
    lns_iter = 0
    sub_time_base = 4.5 if time_limit <= 35.0 else 5.5

    while time.perf_counter() < lns_deadline - 1.5:
        rem_lns = lns_deadline - time.perf_counter()
        if rem_lns < 1.5:
            break

        # Synchronisation périodique avec d'éventuels autres solveurs coopératifs.
        if lns_iter > 0 and lns_iter % 2 == 0:
            latest_sol, latest_cost = manager.load_best_with_cost()
            if latest_sol is not None and latest_cost < best_cost - 1e-9:
                cur_x = dict(latest_sol.x)
                cur_y = dict(latest_sol.y)
                best_cost = latest_cost

        move = _pick_lns_neighborhood(
            instance, meta, cur_x, lns_iter, rng, target_size
        )
        sub_budget = min(sub_time_base * move.time_weight, rem_lns)
        t_sub = time.perf_counter()

        is_structural = (
            move.force_open_carrier is not None
            or bool(move.force_close_carriers)
            or len(move.free_flows) >= 36
        )
        # Sur les pannes partielles (strikes/reliability), omettre les variables y marginales denses
        # lors des gros voisinages structurels accélère CP-SAT de 3-5x ; y est résolu exactement en sortie.
        use_reuse_in_cp = meta.whole_carrier_scens or not is_structural
        max_other_c = 4 if is_structural else 5

        cand_routes = _select_lns_routes(
            instance=instance,
            meta=meta,
            base_x=cur_x,
            free_flows=move.free_flows,
            focus_carriers=move.focus_carriers,
            exclude_carriers=move.force_close_carriers,
            max_per_carrier=move.max_per_carrier,
            max_other_carriers=max_other_c,
        )
        sub_model, sub_extract, _ = _build_cp_model(
            instance=instance,
            meta=meta,
            base_x=cur_x,
            base_y=cur_y,
            free_flows=move.free_flows,
            cand_routes_map=cand_routes,
            include_reuse=use_reuse_in_cp,
            force_open_carrier=move.force_open_carrier,
            force_close_carriers=move.force_close_carriers,
        )
        build_dt = time.perf_counter() - t_sub
        solve_budget = max(1.0, sub_budget - build_dt)

        prev_cost = best_cost
        sub_status, _sub_obj, _sub_lb, sub_x, sub_y, sub_true = _run_cpsat_model(
            instance=instance,
            meta=meta,
            manager=manager,
            model=sub_model,
            extract_fn=sub_extract,
            time_limit=solve_budget,
            workers=num_workers,
            seed=seed + 101 * (lns_iter + 1),
            best_true_cost=best_cost,
            fast_presolve=True,
        )
        elapsed_sub = time.perf_counter() - t_sub
        lns_iter += 1
        stats["lns_iters"] = lns_iter
        stats["lns_total_time"] += elapsed_sub
        ms = mode_stats[move.name]
        ms["iters"] += 1.0
        ms["time"] += elapsed_sub
        if sub_status == "OPTIMAL":
            stats["lns_opt"] += 1

        if sub_x is not None and sub_true < best_cost - 1e-9:
            gain = prev_cost - sub_true
            cur_x = sub_x
            cur_y = sub_y if sub_y is not None else cur_y
            best_cost = sub_true
            stats["lns_gains"] += 1
            ms["gains"] += 1.0
            ms["delta"] += gain
            print(
                f"  [LNS #{lns_iter:02d} {move.name}] |F|={len(move.free_flows)} "
                f"{sub_status} ({elapsed_sub:.1f}s, build={build_dt:.2f}s) "
                f"GAIN -{gain:,.0f} -> {best_cost:,.0f}"
            )

        if move.force_open_carrier is None and not move.force_close_carriers:
            if sub_status == "OPTIMAL" and elapsed_sub < sub_budget * 0.75:
                target_size = min(52 if not meta.whole_carrier_scens else 40, target_size + 4)
            elif sub_status == "UNKNOWN":
                target_size = max(18, target_size - 5)

    if lns_iter > 0:
        stats["lns_avg_time"] = stats["lns_total_time"] / lns_iter

    # Phase 3 : CP-SAT global sur 100 % des routes pour polissage et borne inférieure valide.
    rem_p3 = deadline - time.perf_counter()
    if rem_p3 >= 15.0:
        all_flows = set(range(instance.num_flows))
        p3_model, p3_extract, _ = _build_cp_model(
            instance=instance,
            meta=meta,
            base_x=cur_x,
            base_y=cur_y,
            free_flows=all_flows,
            cand_routes_map=all_routes_map,
            include_reuse=True,
        )
        p3_status, _p3_obj, p3_lb, p3_x, p3_y, p3_true = _run_cpsat_model(
            instance=instance,
            meta=meta,
            manager=manager,
            model=p3_model,
            extract_fn=p3_extract,
            time_limit=max(1.5, deadline - time.perf_counter()),
            workers=num_workers,
            seed=seed + 9999,
            best_true_cost=best_cost,
            fast_presolve=True,
        )
        stats["phase3_status"] = p3_status
        stats["global_lower_bound"] = p3_lb
        if p3_x is not None and p3_true < best_cost - 1e-9:
            cur_x = p3_x
            cur_y = p3_y if p3_y is not None else cur_y
            best_cost = p3_true

    # Polissage final exact de y sur la meilleure solution.
    final_y, final_y_cost = compute_minmax_reuse(
        instance, cur_x, meta, solve_mip=True, mip_time_limit=0.5
    )
    if float(final_y_cost) < best_cost - 1e-9:
        accepted, res = manager.submit(
            Solution(x=cur_x, y=final_y), solver_name="exact_cpsat"
        )
        if accepted and res.feasible:
            best_cost = res.cost

    stats["final_cost"] = best_cost
    stats["elapsed"] = time.perf_counter() - t_start
    LAST_STATS[instance.name] = stats
    p1_lb_str = (
        f"{stats['phase1_bound']:,.0f}"
        if not math.isnan(stats["phase1_bound"]) and stats["phase1_bound"] > 0
        else "N/A"
    )
    lb_str = (
        f"{stats['global_lower_bound']:,.0f}"
        if not math.isnan(stats["global_lower_bound"]) and stats["global_lower_bound"] > 0
        else "N/A"
    )
    print(
        f"[exact_cpsat] {instance.name}: "
        f"{stats['initial_cost']:,.0f} -> {best_cost:,.0f} | "
        f"P1={stats['phase1_status']}(LB={p1_lb_str}) | "
        f"LNS={stats['lns_iters']} iters (avg={stats['lns_avg_time']:.2f}s, {stats['lns_opt']} opt, {stats['lns_gains']} gains) | "
        f"P3={stats['phase3_status']}(LB={lb_str}) | {stats['elapsed']:.1f}s"
    )
    for m_name, ms in sorted(mode_stats.items(), key=lambda kv: -kv[1]["delta"]):
        if ms["iters"] > 0:
            print(
                f"    mode={m_name:22s}: {int(ms['iters']):2d} iters, "
                f"{int(ms['gains']):2d} gains, -{ms['delta']:10,.0f} USD, "
                f"avg={ms['time']/ms['iters']:.2f}s"
            )
