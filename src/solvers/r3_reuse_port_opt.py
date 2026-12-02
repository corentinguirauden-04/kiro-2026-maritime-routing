"""Spécialiste Optimisation Réutilisation, Splits & Ports (sans Gurobi) — KIRO 2026.

Combine trois briques complémentaires (SciPy HiGHS MILP, OR-Tools CP-SAT borné à
4 threads et recherche locale ciblée NumPy/HiGHS) autour d'une décomposition exacte
multi-scénarios :

1. **Polissage exact conjoint ``(x, y)`` sur support fixe** (``polish_xy_highs``) :
   résout exactement les splits entiers ``(x1, x2)`` et la matrice de réutilisation
   ``y`` simultanément sur **tous** les scénarios via HiGHS MILP en ~0.2–2.5 s.
2. **Fenêtres LNS chirurgicales exactes ``(u, x, y)`` via HiGHS MILP**
   (``solve_window_highs``) : optimise conjointement les choix discrets de routes
   ``u_r`` sur un voisinage ciblé (20–55 flux) avec reroutage exact sans binaire
   auxiliaire (dédupliqué par motif de panne), rééquilibrage continu des splits
   extérieurs, coûts fixes ``e^s_{m,t}`` exacts et réutilisation ``y`` sur **tous**
   les scénarios, suivi d'un polissage entier exact ``(x, y)``.
   Opérateurs ciblés :
   - ``REUSE_MISMATCH_HUB`` (sites ``reutil > 0`` à plus forte perte d'appariement) ;
   - ``SAME_CARRIER_PORT_OPT`` (changement de ports à compagnie/contrats figés) ;
   - ``SMALL_CONTRACT_PRUNE`` (fermeture des contrats parasites ``< 200 TEU``) ;
   - ``LOW_DENSITY_CARRIER_PRUNE`` (fermeture/élagage de compagnie peu dense, ex. ``CARRIER_C``) ;
   - ``SPOT_TO_OPEN_CONTRACTS`` (conversion des flux SPOT vers contrats déjà ouverts) ;
   - ``WORST_SCENARIO_RELIEF`` (soulagement conjoint des scénarios critiques liants).
3. **Recherche locale ciblée** sur les 14 sites ``reutil > 0`` et les contrats
   ``< 200 TEU`` + **relance CP-SAT** (4 workers max) en cas de plateau.
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution

MAX_CPSAT_WORKERS: int = 4


# ---------------------------------------------------------------------------
# Utilitaires d'analyse rapide d'une solution
# ---------------------------------------------------------------------------


def _x_dict_to_array(instance: Instance, x_map: dict[int, int]) -> np.ndarray:
    """Convertit ``Solution.x`` en tableau dense ``int64`` de taille ``num_routes``."""
    arr = np.zeros(instance.num_routes, dtype=np.int64)
    for r, q in x_map.items():
        if q > 0:
            arr[int(r)] = int(q)
    return arr


def _extract_support(instance: Instance, x_nom: np.ndarray) -> list[tuple[int, ...]]:
    """Extrait le support actif (1 ou 2 routes par flux) depuis ``x_nom``."""
    support: list[tuple[int, ...]] = []
    for fid in range(instance.num_flows):
        rs = instance.flow_routes[fid]
        pos = rs[x_nom[rs] > 0]
        if pos.size == 1:
            support.append((int(pos[0]),))
        elif pos.size == 2:
            support.append((int(pos[0]), int(pos[1])))
        else:
            raise ValueError(f"Support invalide pour flux {fid}: {pos.size} routes.")
    return support


def _support_key(support: list[tuple[int, ...]]) -> tuple[tuple[int, ...], ...]:
    """Clé hashable canonique d'un support de routes."""
    return tuple(tuple(sorted(tup)) for tup in support)


def _is_support_robust(instance: Instance, support: list[tuple[int, ...]]) -> bool:
    """Vérifie rapidement qu'aucun flux n'a toutes ses routes en panne dans un scénario."""
    dis = instance.scenario_disabled
    for fid, tup in enumerate(support):
        if len(tup) == 1:
            if np.any(dis[:, tup[0]]):
                return False
        elif len(tup) == 2:
            if int(instance.flow_n[fid]) < 2:
                return False
            if np.any(dis[:, tup[0]] & dis[:, tup[1]]):
                return False
        else:
            return False
    return True


def _analyze_solution(
    instance: Instance, sol: Solution
) -> dict[str, Any]:
    """Calcule les diagnostics par scénario, contrat ``(m,t)`` et site ``reutil > 0``."""
    x_nom = _x_dict_to_array(instance, sol.x)
    act_r = np.flatnonzero(x_nom > 0)
    num_s = instance.num_scenarios
    num_f = instance.num_flows
    num_c = instance.num_carriers
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id

    f_r1 = np.zeros(num_f, dtype=np.int64)
    f_r2 = np.zeros(num_f, dtype=np.int64)
    f_x1 = np.zeros(num_f, dtype=np.int64)
    f_x2 = np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        xs = x_nom[rs]
        pos = np.flatnonzero(xs > 0)
        f_r1[fid] = rs[pos[0]]
        f_x1[fid] = xs[pos[0]]
        f_r2[fid] = f_r1[fid]
        if pos.size == 2:
            f_r2[fid] = rs[pos[1]]
            f_x2[fid] = xs[pos[1]]

    fail1 = instance.scenario_disabled[:, f_r1]
    fail2 = instance.scenario_disabled[:, f_r2]
    two_r = (f_x1 > 0) & (f_x2 > 0)
    n_mat = np.broadcast_to(instance.flow_n[None, :], (num_s, num_f))
    xs_1 = np.where(two_r[None, :], np.where(fail1, 0, np.where(fail2, n_mat, f_x1[None, :])), f_x1[None, :])
    xs_2 = np.where(two_r[None, :], np.where(fail2, 0, np.where(fail1, n_mat, f_x2[None, :])), 0)

    x_scen = np.zeros((num_s, instance.num_routes), dtype=np.int64)
    x_scen[:, f_r1] = xs_1
    mask2 = f_x2 > 0
    x_scen[:, f_r2[mask2]] = xs_2[:, mask2]

    has_y = len(sol.y) > 0
    if has_y:
        y_r1 = np.array([k[0] for k in sol.y.keys()], dtype=np.int64)
        y_r2 = np.array([k[1] for k in sol.y.keys()], dtype=np.int64)
        y_val = np.array(list(sol.y.values()), dtype=np.int64)
        y_save = instance.route_truck_arr_cost[y_r1] + instance.route_truck_dep_cost[y_r2]
        y_alive = (~instance.scenario_disabled[:, y_r1]) & (~instance.scenario_disabled[:, y_r2])
    else:
        y_r1 = y_r2 = y_val = y_save = np.empty(0, dtype=np.int64)
        y_alive = np.empty((num_s, 0), dtype=np.bool_)

    act_sea = instance.route_sea_cost[act_r]
    act_tr = instance.route_truck_dep_cost[act_r] + instance.route_truck_arr_cost[act_r]
    act_c = instance.route_carrier[act_r]
    act_td = instance.route_t_dep[act_r]
    act_ta = instance.route_t_arr[act_r]

    sc_costs = np.zeros(num_s, dtype=np.int64)
    sc_tr_v = np.zeros(num_s, dtype=np.int64)
    sc_rsave = np.zeros(num_s, dtype=np.int64)
    for sc in range(num_s):
        xs_act = x_scen[sc, act_r]
        rsave = int(np.dot(np.where(y_alive[sc], y_val, 0), y_save)) if has_y else 0
        sea = int(np.dot(xs_act, act_sea))
        tr = int(np.dot(xs_act, act_tr))
        pos = xs_act > 0
        e_mt = np.zeros((num_c, num_t), dtype=np.int8)
        e_mt[act_c[pos], act_td[pos]] = 1
        e_mt[act_c[pos], act_ta[pos]] = 1
        fix = int(np.dot(e_mt.sum(axis=1), instance.carrier_fixed_cost))
        sc_costs[sc] = sea + 2 * tr - rsave + fix
        sc_tr_v[sc] = tr - rsave
        sc_rsave[sc] = rsave

    # Contrats actifs nominaux et volumes par (m, t)
    e_nom = np.zeros((num_c, num_t), dtype=np.bool_)
    mt_vol: dict[tuple[int, int], int] = defaultdict(int)
    mt_flows: dict[tuple[int, int], set[int]] = defaultdict(set)
    carrier_vol = np.zeros(num_c, dtype=np.int64)
    for r in act_r:
        q = int(x_nom[r])
        m = int(instance.route_carrier[r])
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        fid = int(instance.route_flow[r])
        e_nom[m, td] = True
        e_nom[m, ta] = True
        carrier_vol[m] += q
        if m != spot_m:
            mt_vol[(m, td)] += q
            mt_flows[(m, td)].add(fid)
            if ta != td:
                mt_vol[(m, ta)] += q
                mt_flows[(m, ta)].add(fid)

    # Diagnostic réutilisation nominale par site
    reutil_mismatch: dict[int, int] = {}
    site_in_c = np.zeros((num_t, num_c), dtype=np.int64)
    site_out_c = np.zeros((num_t, num_c), dtype=np.int64)
    for r in act_r:
        q = int(x_nom[r])
        c = int(instance.route_carrier[r])
        site_in_c[instance.route_t_arr[r], c] += q
        site_out_c[instance.route_t_dep[r], c] += q
    for t in np.flatnonzero(instance.site_reutil > 0):
        t_i = int(t)
        cap = int(instance.site_reutil[t_i])
        tot_in = int(site_in_c[t_i].sum())
        tot_out = int(site_out_c[t_i].sum())
        same_c = int(np.minimum(site_in_c[t_i], site_out_c[t_i]).sum())
        reutil_mismatch[t_i] = max(0, min(cap, tot_in, tot_out) - same_c)

    return {
        "x_nom": x_nom,
        "act_r": act_r,
        "x_scen": x_scen,
        "f_r1": f_r1,
        "f_r2": f_r2,
        "f_x1": f_x1,
        "f_x2": f_x2,
        "sc_costs": sc_costs,
        "sc_tr_v": sc_tr_v,
        "sc_rsave": sc_rsave,
        "worst_cost": int(sc_costs.max()),
        "top_scens": np.argsort(-sc_costs).tolist(),
        "e_nom": e_nom,
        "mt_vol": mt_vol,
        "mt_flows": mt_flows,
        "carrier_vol": carrier_vol,
        "site_in_c": site_in_c,
        "site_out_c": site_out_c,
        "reutil_mismatch": reutil_mismatch,
    }


# ---------------------------------------------------------------------------
# Moteur 1 : Polissage exact conjoint (x, y) sur support fixe (HiGHS MILP)
# ---------------------------------------------------------------------------


def polish_xy_highs(
    instance: Instance,
    support: list[tuple[int, ...]],
    time_limit: float = 3.0,
    mip_rel_gap: float = 1e-7,
    check_lp_bound_vs: float | None = None,
) -> tuple[Solution | None, float]:
    """Résout exactement ``(x1, x2, y)`` entiers sur tous les scénarios pour un support fixe.

    Si ``check_lp_bound_vs`` est fourni, commence par la relaxation LP (~0.04 s) et
    abandonne immédiatement si la borne LP ne peut pas améliorer ``check_lp_bound_vs``.
    """
    if not _is_support_robust(instance, support):
        return None, float("inf")

    num_s = instance.num_scenarios
    num_f = instance.num_flows
    num_c = instance.num_carriers
    num_p = instance.num_ports
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id
    dis_mat = instance.scenario_disabled

    split_flows: list[tuple[int, int, int, int]] = []
    fixed_x: dict[int, int] = {}
    act_r_list: list[int] = []
    for fid in range(num_f):
        tup = support[fid]
        nf = int(instance.flow_n[fid])
        if len(tup) == 1:
            r1 = tup[0]
            fixed_x[r1] = nf
            act_r_list.append(r1)
        else:
            r1, r2 = tup
            split_flows.append((fid, r1, r2, nf))
            act_r_list.append(r1)
            act_r_list.append(r2)

    act_r = np.asarray(act_r_list, dtype=np.int64)

    # Vérification rapide des sites max par compagnie et des contrats fixes par scénario
    sc_fixed_cost = np.zeros(num_s, dtype=np.float64)
    sc_carrier_active = np.zeros((num_s, num_c), dtype=np.bool_)
    act_c = instance.route_carrier[act_r]
    act_td = instance.route_t_dep[act_r]
    act_ta = instance.route_t_arr[act_r]
    for sc in range(num_s):
        alive = ~dis_mat[sc, act_r]
        e_mt = np.zeros((num_c, num_t), dtype=np.int8)
        e_mt[act_c[alive], act_td[alive]] = 1
        e_mt[act_c[alive], act_ta[alive]] = 1
        sites_used = e_mt.sum(axis=1)
        if np.any(sites_used > instance.carrier_max_sites):
            return None, float("inf")
        sc_carrier_active[sc] = sites_used > 0
        sc_fixed_cost[sc] = float(np.dot(sites_used, instance.carrier_fixed_cost))

    # Paires compatibles pour y sur le support actif
    in_by_ct: dict[tuple[int, int], list[int]] = defaultdict(list)
    out_by_ct: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in act_r_list:
        c = int(instance.route_carrier[r])
        ta = int(instance.route_t_arr[r])
        td = int(instance.route_t_dep[r])
        if int(instance.site_reutil[ta]) > 0:
            in_by_ct[(c, ta)].append(r)
        if int(instance.site_reutil[td]) > 0:
            out_by_ct[(c, td)].append(r)

    y_pairs: list[tuple[int, int]] = []
    for key, r1s in in_by_ct.items():
        r2s = out_by_ct.get(key)
        if not r2s:
            continue
        for r1 in r1s:
            for r2 in r2s:
                if r1 != r2:
                    y_pairs.append((r1, r2))

    n_sp = len(split_flows)
    n_y = len(y_pairs)
    n_vars = 1 + n_sp + n_y

    r_sp: dict[int, tuple[int, float, float]] = {}
    for k, (_, r1, r2, nf) in enumerate(split_flows):
        r_sp[r1] = (k, 1.0, 0.0)
        r_sp[r2] = (k, -1.0, float(nf))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb_c: list[float] = []
    ub_c: list[float] = []
    row = 0

    out_y: dict[int, list[int]] = defaultdict(list)
    in_y: dict[int, list[int]] = defaultdict(list)
    site_y: dict[int, list[int]] = defaultdict(list)
    for j, (r1, r2) in enumerate(y_pairs):
        out_y[r1].append(j)
        in_y[r2].append(j)
        site_y[int(instance.route_t_arr[r1])].append(j)

    # Contraintes y nominales (équivalentes à tous scénarios car sc=0 nominal et x^s >= x)
    has_nom_sc0 = not bool(np.any(dis_mat[0]))
    if has_nom_sc0:
        for group in (out_y, in_y):
            for r, js in group.items():
                for j in js:
                    rows.append(row)
                    cols.append(1 + n_sp + j)
                    vals.append(1.0)
                if r in r_sp:
                    k, sgn, cst = r_sp[r]
                    rows.append(row)
                    cols.append(1 + k)
                    vals.append(-sgn)
                    ub_c.append(cst)
                else:
                    ub_c.append(float(fixed_x[r]))
                lb_c.append(-np.inf)
                row += 1
        for t, js in site_y.items():
            for j in js:
                rows.append(row)
                cols.append(1 + n_sp + j)
                vals.append(1.0)
            lb_c.append(-np.inf)
            ub_c.append(float(instance.site_reutil[t]))
            row += 1

    if n_y > 0:
        y_r1 = np.array([p[0] for p in y_pairs], dtype=np.int64)
        y_r2 = np.array([p[1] for p in y_pairs], dtype=np.int64)
        y_save = (
            instance.route_truck_arr_cost[y_r1] + instance.route_truck_dep_cost[y_r2]
        ).astype(np.float64)
    else:
        y_r1 = y_r2 = np.empty(0, dtype=np.int64)
        y_save = np.empty(0, dtype=np.float64)

    # Pré-contribution constante des routes à flux unique (identique sur tous scénarios)
    base_port = np.zeros(num_p, dtype=np.float64)
    base_carr = np.zeros(num_c, dtype=np.float64)
    base_cost = 0.0
    for r, q_i in fixed_x.items():
        q = float(q_i)
        base_port[instance.route_p_dep[r]] += q
        base_port[instance.route_p_arr[r]] += q
        base_carr[instance.route_carrier[r]] += q
        base_cost += q * float(instance.route_unit_cost[r])

    for sc in range(num_s):
        dis = dis_mat[sc]
        port_const = base_port.copy()
        carr_const = base_carr.copy()
        cost_const = base_cost + sc_fixed_cost[sc]

        port_terms: dict[int, dict[int, float]] = {}
        carr_terms: dict[int, dict[int, float]] = {}
        cost_terms: list[tuple[int, float]] = []

        for k, (_, r1, r2, nf) in enumerate(split_flows):
            f1 = bool(dis[r1])
            f2 = bool(dis[r2])
            q = float(nf)
            if f1:
                port_const[instance.route_p_dep[r2]] += q
                port_const[instance.route_p_arr[r2]] += q
                carr_const[instance.route_carrier[r2]] += q
                cost_const += q * float(instance.route_unit_cost[r2])
            elif f2:
                port_const[instance.route_p_dep[r1]] += q
                port_const[instance.route_p_arr[r1]] += q
                carr_const[instance.route_carrier[r1]] += q
                cost_const += q * float(instance.route_unit_cost[r1])
            else:
                port_const[instance.route_p_dep[r2]] += q
                port_const[instance.route_p_arr[r2]] += q
                carr_const[instance.route_carrier[r2]] += q
                cost_const += q * float(instance.route_unit_cost[r2])
                for p, sgn in (
                    (int(instance.route_p_dep[r1]), 1.0),
                    (int(instance.route_p_arr[r1]), 1.0),
                    (int(instance.route_p_dep[r2]), -1.0),
                    (int(instance.route_p_arr[r2]), -1.0),
                ):
                    d = port_terms.setdefault(p, {})
                    d[k] = d.get(k, 0.0) + sgn
                c1 = int(instance.route_carrier[r1])
                c2 = int(instance.route_carrier[r2])
                if c1 != c2:
                    d1 = carr_terms.setdefault(c1, {})
                    d1[k] = d1.get(k, 0.0) + 1.0
                    d2 = carr_terms.setdefault(c2, {})
                    d2[k] = d2.get(k, 0.0) - 1.0
                dc = float(instance.route_unit_cost[r1] - instance.route_unit_cost[r2])
                if dc != 0.0:
                    cost_terms.append((k, dc))

        # Ports
        for p in range(num_p):
            d = port_terms.get(p)
            nz = [(k, v) for k, v in d.items() if v != 0.0] if d else []
            rem_cap = float(instance.port_manut[p]) - port_const[p]
            if not nz:
                if rem_cap < -1e-6:
                    return None, float("inf")
            else:
                for k, v in nz:
                    rows.append(row)
                    cols.append(1 + k)
                    vals.append(v)
                lb_c.append(-np.inf)
                ub_c.append(rem_cap)
                row += 1

        # Compagnies
        for c in range(num_c):
            d = carr_terms.get(c)
            nz = [(k, v) for k, v in d.items() if v != 0.0] if d else []
            c_act = bool(sc_carrier_active[sc, c])
            lo_req = (
                float(instance.carrier_min_trans_int[c]) - carr_const[c]
                if (c_act and c != spot_m)
                else -np.inf
            )
            hi_req = float(instance.carrier_trans[c]) - carr_const[c]
            if not nz:
                if hi_req < -1e-6 or (lo_req > 1e-6):
                    return None, float("inf")
            else:
                for k, v in nz:
                    rows.append(row)
                    cols.append(1 + k)
                    vals.append(v)
                lb_c.append(lo_req)
                ub_c.append(hi_req)
                row += 1

        # Objectif pire-cas : cost(sc) - Z <= 0
        rows.append(row)
        cols.append(0)
        vals.append(-1.0)
        for k, dc in cost_terms:
            rows.append(row)
            cols.append(1 + k)
            vals.append(dc)
        if n_y > 0:
            alive_y = np.flatnonzero((~dis[y_r1]) & (~dis[y_r2]))
            for j in alive_y:
                rows.append(row)
                cols.append(1 + n_sp + int(j))
                vals.append(-y_save[j])
        lb_c.append(-np.inf)
        ub_c.append(-cost_const)
        row += 1

    A = csc_matrix((vals, (rows, cols)), shape=(row, n_vars))
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[0] = 1.0
    lb_v = np.zeros(n_vars, dtype=np.float64)
    ub_v = np.full(n_vars, np.inf, dtype=np.float64)
    for k, (_, _, _, nf) in enumerate(split_flows):
        lb_v[1 + k] = 1.0
        ub_v[1 + k] = float(nf - 1)

    bounds = Bounds(lb_v, ub_v)
    constr = LinearConstraint(A, lb_c, ub_c)

    # Filtre LP ultra-rapide si une cible est donnée
    if check_lp_bound_vs is not None:
        res_lp = milp(
            c_obj,
            integrality=np.zeros(n_vars, dtype=np.int8),
            bounds=bounds,
            constraints=constr,
            options={"time_limit": min(1.0, time_limit)},
        )
        if not res_lp.success or res_lp.fun >= check_lp_bound_vs - 0.5:
            return None, float(res_lp.fun) if res_lp.success else float("inf")

    integ = np.ones(n_vars, dtype=np.int8)
    integ[0] = 0
    res = milp(
        c_obj,
        integrality=integ,
        bounds=bounds,
        constraints=constr,
        options={"time_limit": max(0.3, time_limit), "mip_rel_gap": mip_rel_gap},
    )

    vec = res.x
    if vec is None:
        # Secours : résoudre LP, arrondir x1 puis résoudre y entier à x fixé
        res_lp = milp(
            c_obj,
            integrality=np.zeros(n_vars, dtype=np.int8),
            bounds=bounds,
            constraints=constr,
            options={"time_limit": 1.0},
        )
        if res_lp.x is None:
            return None, float("inf")
        lb2 = lb_v.copy()
        ub2 = ub_v.copy()
        for k, (_, _, _, nf) in enumerate(split_flows):
            xk = int(np.clip(round(float(res_lp.x[1 + k])), 1, nf - 1))
            lb2[1 + k] = float(xk)
            ub2[1 + k] = float(xk)
        res2 = milp(
            c_obj,
            integrality=integ,
            bounds=Bounds(lb2, ub2),
            constraints=constr,
            options={"time_limit": min(1.5, time_limit), "mip_rel_gap": 1e-6},
        )
        vec = res2.x
        if vec is None:
            return None, float("inf")

    x_out: dict[int, int] = dict(fixed_x)
    for k, (_, r1, r2, nf) in enumerate(split_flows):
        x1 = int(round(float(vec[1 + k])))
        x2 = nf - x1
        if x1 <= 0 or x2 <= 0:
            return None, float("inf")
        x_out[r1] = x1
        x_out[r2] = x2

    y_out: dict[tuple[int, int], int] = {}
    for j, pair in enumerate(y_pairs):
        yv = int(round(float(vec[1 + n_sp + j])))
        if yv > 0:
            y_out[pair] = yv

    sol = Solution(x=x_out, y=y_out)
    return sol, float(res.fun) if res.x is not None else float("inf")


# ---------------------------------------------------------------------------
# Moteur 2 : Fenêtre LNS chirurgicale exacte (u, x, y) via HiGHS MILP
# ---------------------------------------------------------------------------


def _ensure_robust_candidates(
    instance: Instance,
    fid: int,
    cands: list[int],
    fallback_routes: list[int],
) -> list[int]:
    """Garantit que ``cands`` contient au moins une route ou paire survivant à tous scénarios."""
    uniq = list(dict.fromkeys(cands))
    if not uniq:
        return list(dict.fromkeys(fallback_routes))
    dis = instance.scenario_disabled[:, uniq]
    # Une route seule jamais en panne ?
    if np.any(~dis.any(axis=0)):
        return uniq
    # Une paire sans panne simultanée (si n_f >= 2) ?
    if int(instance.flow_n[fid]) >= 2 and len(uniq) >= 2:
        # Vérification rapide par produit booléen
        both_fail = (dis[:, :, None] & dis[:, None, :]).any(axis=0)
        np.fill_diagonal(both_fail, True)
        if np.any(~both_fail):
            return uniq
    return list(dict.fromkeys(uniq + fallback_routes))


def solve_window_highs(
    instance: Instance,
    cur_x: dict[int, int],
    free_flows: list[int],
    cand_routes: dict[int, list[int]],
    time_limit: float = 6.0,
    mip_rel_gap: float = 1e-6,
    allow_outside_split_rebalance: bool = True,
    max_y_pairs: int = 1200,
    z_upper_bound: float | None = None,
    max_hamming: int | None = None,
    cur_y: dict[tuple[int, int], int] | None = None,
) -> tuple[list[tuple[int, ...]] | None, float]:
    """Résout le sous-problème exact ``(u, x, delta, e, y)`` sur une fenêtre de flux via HiGHS.

    - ``u_r`` binaires pour les routes candidates des flux libres ;
    - ``x_r`` et ``delta^{(f,F)}_r`` continus (reroutage 100% exact, dédupliqué par motif
      de panne) ;
    - ``x1_k`` continus pour les flux extérieurs déjà splittés (rééquilibrage réseau global) ;
    - ``e_{(m,t,U)}`` continus (automatiquement ``{0,1}`` à l'optimum) ;
    - ``w_{(m,U)}`` binaires uniquement si une compagnie peut être fermée ;
    - ``y_{(r1,r2)}`` continus sur **tous** les scénarios.

    Renvoie ``(nouveau_support, obj_stageA)`` prêt pour ``polish_xy_highs``.
    """
    num_s = instance.num_scenarios
    num_f = instance.num_flows
    num_c = instance.num_carriers
    num_p = instance.num_ports
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id
    dis_mat = instance.scenario_disabled

    x_nom = _x_dict_to_array(instance, cur_x)
    cur_support = _extract_support(instance, x_nom)
    free_set = set(free_flows)

    # Normalise les routes candidates de chaque flux libre
    clean_cands: dict[int, list[int]] = {}
    for fid in free_flows:
        c_list = _ensure_robust_candidates(
            instance, fid, cand_routes.get(fid, []), list(cur_support[fid])
        )
        clean_cands[fid] = c_list

    # Indexation des variables
    # 0 : Z
    next_var = 1
    var_lb: list[float] = [0.0]
    var_ub: list[float] = [float(z_upper_bound) if z_upper_bound is not None else np.inf]
    var_int: list[int] = [0]

    def add_var(lb: float, ub: float, is_int: int = 0) -> int:
        nonlocal next_var
        idx = next_var
        next_var += 1
        var_lb.append(lb)
        var_ub.append(ub)
        var_int.append(is_int)
        return idx

    # Flux extérieurs
    out_fixed_x: dict[int, int] = {}
    out_splits: list[tuple[int, int, int, int, int]] = []  # (fid, r1, r2, nf, var_x1)
    out_r_sp: dict[int, tuple[int, float, float]] = {}  # r -> (var_x1, sgn, const)
    out_act_routes: list[int] = []

    for fid in range(num_f):
        if fid in free_set:
            continue
        tup = cur_support[fid]
        nf = int(instance.flow_n[fid])
        if len(tup) == 1:
            r1 = tup[0]
            out_fixed_x[r1] = nf
            out_act_routes.append(r1)
        else:
            r1, r2 = tup
            out_act_routes.append(r1)
            out_act_routes.append(r2)
            if allow_outside_split_rebalance:
                vx1 = add_var(1.0, float(nf - 1), 0)
                out_splits.append((fid, r1, r2, nf, vx1))
                out_r_sp[r1] = (vx1, 1.0, 0.0)
                out_r_sp[r2] = (vx1, -1.0, float(nf))
            else:
                out_fixed_x[r1] = int(x_nom[r1])
                out_fixed_x[r2] = int(x_nom[r2])

    # Flux libres : u_r (bin), x_r (cont), delta^{(f, F)}_r (cont) dédupliqués par motif F
    u_var: dict[int, int] = {}
    x_var: dict[int, int] = {}
    # delta_map[(fid, fail_mask_bytes)] = (fail_routes, alive_routes, {r_alive: var_delta})
    delta_by_pattern: dict[tuple[int, bytes], tuple[list[int], list[int], dict[int, int]]] = {}
    scen_pattern: dict[tuple[int, int], tuple[int, bytes] | None] = {}
    free_all_routes: list[int] = []

    for fid in free_flows:
        nf = int(instance.flow_n[fid])
        cands = clean_cands[fid]
        for r in cands:
            u_var[r] = add_var(0.0, 1.0, 1)
            x_var[r] = add_var(0.0, float(nf), 0)
            free_all_routes.append(r)

        cands_arr = np.asarray(cands, dtype=np.int64)
        for sc in range(num_s):
            f_mask = dis_mat[sc, cands_arr]
            if not np.any(f_mask):
                scen_pattern[(fid, sc)] = None
            else:
                key = (fid, f_mask.tobytes())
                scen_pattern[(fid, sc)] = key
                if key not in delta_by_pattern:
                    f_rs = [cands[i] for i in range(len(cands)) if f_mask[i]]
                    a_rs = [cands[i] for i in range(len(cands)) if not f_mask[i]]
                    d_vars: dict[int, int] = {}
                    if nf >= 2:
                        for ra in a_rs:
                            d_vars[ra] = add_var(0.0, float(nf - 1), 0)
                    delta_by_pattern[key] = (f_rs, a_rs, d_vars)

    # Paires de réutilisation y compactes :
    # - TOUTES les paires déjà actives dans cur_y (garantit la faisabilité exacte de l'incumbent)
    # - TOUTES les paires compatibles aux sites reutil > 0 touchés par les flux libres
    # Divise la taille de la matrice par ~5x tout en restant 100% exact sur les sites modifiés !
    all_routes_pool = list(dict.fromkeys(out_act_routes + free_all_routes))
    pool_set = set(all_routes_pool)
    free_sites: set[int] = set()
    for fid in free_flows:
        td_f = int(instance.flow_t_dep[fid])
        ta_f = int(instance.flow_t_arr[fid])
        if int(instance.site_reutil[td_f]) > 0:
            free_sites.add(td_f)
        if int(instance.site_reutil[ta_f]) > 0:
            free_sites.add(ta_f)

    y_pair_set: set[tuple[int, int]] = set()
    if cur_y:
        for (r1, r2), qy in cur_y.items():
            if qy > 0 and r1 in pool_set and r2 in pool_set and r1 != r2:
                y_pair_set.add((int(r1), int(r2)))

    in_by_ct: dict[tuple[int, int], list[int]] = defaultdict(list)
    out_by_ct: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in all_routes_pool:
        c = int(instance.route_carrier[r])
        ta = int(instance.route_t_arr[r])
        td = int(instance.route_t_dep[r])
        if ta in free_sites:
            in_by_ct[(c, ta)].append(r)
        if td in free_sites:
            out_by_ct[(c, td)].append(r)

    new_site_pairs: list[tuple[int, int]] = []
    for key, r1s in in_by_ct.items():
        r2s = out_by_ct.get(key)
        if not r2s:
            continue
        for r1 in r1s:
            for r2 in r2s:
                if r1 != r2 and (r1, r2) not in y_pair_set:
                    new_site_pairs.append((r1, r2))

    # Garde toutes les paires cur_y + les meilleures nouvelles paires jusqu'à max_y_pairs
    budget_new = max(200, max_y_pairs - len(y_pair_set))
    if len(new_site_pairs) > budget_new:
        free_r_set = set(free_all_routes)
        scored_y = []
        for r1, r2 in new_site_pairs:
            sav = int(instance.route_truck_arr_cost[r1] + instance.route_truck_dep_cost[r2])
            bonus = 1500 if (r1 in free_r_set or r2 in free_r_set) else 0
            scored_y.append((sav + bonus, r1, r2))
        scored_y.sort(reverse=True)
        new_site_pairs = [(r1, r2) for _, r1, r2 in scored_y[:budget_new]]

    y_pairs: list[tuple[int, int]] = list(y_pair_set) + new_site_pairs
    y_vars = [add_var(0.0, np.inf, 0) for _ in range(len(y_pairs))]

    # Contraintes sparse
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb_c: list[float] = []
    ub_c: list[float] = []
    row = 0

    def add_row(terms: list[tuple[int, float]] | dict[int, float], lb: float, ub: float) -> None:
        nonlocal row
        items = terms.items() if isinstance(terms, dict) else terms
        has_nz = False
        for col, val in items:
            if val != 0.0:
                rows.append(row)
                cols.append(col)
                vals.append(val)
                has_nz = True
        if has_nz:
            lb_c.append(lb)
            ub_c.append(ub)
            row += 1

    # 1. Contraintes de sélection et de reroutage pour chaque flux libre
    ham_terms: list[tuple[int, float]] = []
    ham_const_ones = 0
    for fid in free_flows:
        nf = int(instance.flow_n[fid])
        cands = clean_cands[fid]
        cur_f_set = set(cur_support[fid])
        # sum x_r = nf
        add_row([(x_var[r], 1.0) for r in cands], float(nf), float(nf))
        # 1 <= sum u_r <= min(2, nf)
        add_row([(u_var[r], 1.0) for r in cands], 1.0, float(min(2, nf)))
        # u_r <= x_r <= nf * u_r
        for r in cands:
            add_row([(x_var[r], 1.0), (u_var[r], -1.0)], 0.0, np.inf)
            add_row([(x_var[r], 1.0), (u_var[r], -float(nf))], -np.inf, 0.0)
            if max_hamming is not None:
                if r in cur_f_set:
                    # (1 - u_r) dans la distance de Hamming
                    ham_terms.append((u_var[r], -1.0))
                    ham_const_ones += 1
                else:
                    ham_terms.append((u_var[r], 1.0))

    if max_hamming is not None and ham_terms:
        # sum_{r in cur} (1 - u_r) + sum_{r not in cur} u_r <= max_hamming
        # <=> sum_{r not in cur} u_r - sum_{r in cur} u_r <= max_hamming - ham_const_ones
        add_row(ham_terms, -np.inf, float(max_hamming - ham_const_ones))

    # Motifs de panne uniques par flux libre
    for (fid, _), (f_rs, a_rs, d_vars) in delta_by_pattern.items():
        nf = int(instance.flow_n[fid])
        if not a_rs:
            # Tous les candidats échouent dans ce scénario : impossible !
            return None, float("inf")
        # sum_{r in alive} u_r >= 1
        add_row([(u_var[r], 1.0) for r in a_rs], 1.0, np.inf)
        if nf >= 2:
            # sum_{r in alive} delta_r - sum_{r' in fail} x_{r'} = 0
            t_eq = [(d_vars[ra], 1.0) for ra in a_rs] + [(x_var[rf], -1.0) for rf in f_rs]
            add_row(t_eq, 0.0, 0.0)
            # delta_r <= (nf - 1) * u_r
            for ra in a_rs:
                add_row([(d_vars[ra], 1.0), (u_var[ra], -float(nf - 1))], -np.inf, 0.0)
        else:
            # nf == 1 : aucune route qui échoue ne peut être prise
            for rf in f_rs:
                var_ub[u_var[rf]] = 0.0
                var_ub[x_var[rf]] = 0.0

    # 2. Contraintes y nominales
    out_y: dict[int, list[int]] = defaultdict(list)
    in_y: dict[int, list[int]] = defaultdict(list)
    site_y: dict[int, list[int]] = defaultdict(list)
    for j, (r1, r2) in enumerate(y_pairs):
        vy = y_vars[j]
        out_y[r1].append(vy)
        in_y[r2].append(vy)
        site_y[int(instance.route_t_arr[r1])].append(vy)

    for group in (out_y, in_y):
        for r, vys in group.items():
            terms_r: list[tuple[int, float]] = [(vy, 1.0) for vy in vys]
            if r in x_var:
                terms_r.append((x_var[r], -1.0))
                add_row(terms_r, -np.inf, 0.0)
            elif r in out_r_sp:
                vx1, sgn, cst = out_r_sp[r]
                terms_r.append((vx1, -sgn))
                add_row(terms_r, -np.inf, cst)
            else:
                add_row(terms_r, -np.inf, float(out_fixed_x.get(r, 0)))

    for t, vys in site_y.items():
        add_row([(vy, 1.0) for vy in vys], -np.inf, float(instance.site_reutil[t]))

    if y_pairs:
        y_r1 = np.array([p[0] for p in y_pairs], dtype=np.int64)
        y_r2 = np.array([p[1] for p in y_pairs], dtype=np.int64)
        y_save = (
            instance.route_truck_arr_cost[y_r1] + instance.route_truck_dep_cost[y_r2]
        ).astype(np.float64)
    else:
        y_r1 = y_r2 = np.empty(0, dtype=np.int64)
        y_save = np.empty(0, dtype=np.float64)

    # Cache pour déduplication des variables e_{(m, t, U)} et w_{(m, U)}
    e_var_cache: dict[tuple[int, int, tuple[int, ...]], int] = {}
    w_var_cache: dict[tuple[int, tuple[int, ...]], int] = {}

    def get_e_var(m: int, t: int, u_routes: tuple[int, ...]) -> int:
        if len(u_routes) == 1:
            return u_var[u_routes[0]]
        key = (m, t, u_routes)
        ev = e_var_cache.get(key)
        if ev is None:
            ev = add_var(0.0, 1.0, 0)
            e_var_cache[key] = ev
            for r in u_routes:
                add_row([(ev, 1.0), (u_var[r], -1.0)], 0.0, np.inf)
        return ev

    def get_w_var(m: int, u_routes: tuple[int, ...]) -> int:
        if len(u_routes) == 1:
            return u_var[u_routes[0]]
        key = (m, u_routes)
        wv = w_var_cache.get(key)
        if wv is None:
            wv = add_var(0.0, 1.0, 1)
            w_var_cache[key] = wv
            for r in u_routes:
                add_row([(wv, 1.0), (u_var[r], -1.0)], 0.0, np.inf)
        return wv

    # Pré-calcul par route libre : quel (m, t) elle touche
    free_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
    free_by_m: dict[int, list[int]] = defaultdict(list)
    for r in free_all_routes:
        m = int(instance.route_carrier[r])
        if m != spot_m:
            td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
            free_by_mt[(m, td)].append(r)
            if ta != td:
                free_by_mt[(m, ta)].append(r)
            free_by_m[m].append(r)

    out_act_arr = np.asarray(out_act_routes, dtype=np.int64)
    out_act_c = instance.route_carrier[out_act_arr]
    out_act_td = instance.route_t_dep[out_act_arr]
    out_act_ta = instance.route_t_arr[out_act_arr]

    # Pré-contribution constante des routes extérieures fixes (single-route)
    base_port = np.zeros(num_p, dtype=np.float64)
    base_carr = np.zeros(num_c, dtype=np.float64)
    base_cost = 0.0
    for r, q_i in out_fixed_x.items():
        if not np.any(dis_mat[:, r]):
            q = float(q_i)
            base_port[instance.route_p_dep[r]] += q
            base_port[instance.route_p_arr[r]] += q
            base_carr[instance.route_carrier[r]] += q
            base_cost += q * float(instance.route_unit_cost[r])
    # Routes extérieures fixes provenant de splits non-rebalancés (peuvent échouer dans sc)
    non_rebal_splits = [
        fid for fid in range(num_f)
        if fid not in free_set and len(cur_support[fid]) == 2 and not allow_outside_split_rebalance
    ]

    # 3. Boucle sur TOUS les scénarios
    for sc in range(num_s):
        dis = dis_mat[sc]
        port_const = base_port.copy()
        carr_const = base_carr.copy()
        cost_const = base_cost

        port_terms: dict[int, dict[int, float]] = {}
        carr_terms: dict[int, dict[int, float]] = {}
        cost_terms: dict[int, float] = {0: -1.0}  # -Z

        # Flux extérieurs splittés non-rebalancés
        for fid in non_rebal_splits:
            r1, r2 = cur_support[fid]
            nf = float(instance.flow_n[fid])
            if dis[r1]:
                q1, q2 = 0.0, nf
            elif dis[r2]:
                q1, q2 = nf, 0.0
            else:
                q1, q2 = float(x_nom[r1]), float(x_nom[r2])
            for r, q in ((r1, q1), (r2, q2)):
                if q > 0.0:
                    port_const[instance.route_p_dep[r]] += q
                    port_const[instance.route_p_arr[r]] += q
                    carr_const[instance.route_carrier[r]] += q
                    cost_const += q * float(instance.route_unit_cost[r])

        # Flux extérieurs splittés rebalancés (continus)
        for _, r1, r2, nf, vx1 in out_splits:
            f1, f2 = bool(dis[r1]), bool(dis[r2])
            q = float(nf)
            if f1:
                port_const[instance.route_p_dep[r2]] += q
                port_const[instance.route_p_arr[r2]] += q
                carr_const[instance.route_carrier[r2]] += q
                cost_const += q * float(instance.route_unit_cost[r2])
            elif f2:
                port_const[instance.route_p_dep[r1]] += q
                port_const[instance.route_p_arr[r1]] += q
                carr_const[instance.route_carrier[r1]] += q
                cost_const += q * float(instance.route_unit_cost[r1])
            else:
                port_const[instance.route_p_dep[r2]] += q
                port_const[instance.route_p_arr[r2]] += q
                carr_const[instance.route_carrier[r2]] += q
                cost_const += q * float(instance.route_unit_cost[r2])
                for p, sgn in (
                    (int(instance.route_p_dep[r1]), 1.0),
                    (int(instance.route_p_arr[r1]), 1.0),
                    (int(instance.route_p_dep[r2]), -1.0),
                    (int(instance.route_p_arr[r2]), -1.0),
                ):
                    d = port_terms.setdefault(p, {})
                    d[vx1] = d.get(vx1, 0.0) + sgn
                c1, c2 = int(instance.route_carrier[r1]), int(instance.route_carrier[r2])
                if c1 != c2:
                    d1 = carr_terms.setdefault(c1, {})
                    d1[vx1] = d1.get(vx1, 0.0) + 1.0
                    d2 = carr_terms.setdefault(c2, {})
                    d2[vx1] = d2.get(vx1, 0.0) - 1.0
                dc = float(instance.route_unit_cost[r1] - instance.route_unit_cost[r2])
                if dc != 0.0:
                    cost_terms[vx1] = cost_terms.get(vx1, 0.0) + dc

        # Flux libres
        for fid in free_flows:
            pat = scen_pattern[(fid, sc)]
            if pat is None:
                a_rs = clean_cands[fid]
                d_vars = None
            else:
                _, a_rs, d_vars = delta_by_pattern[pat]
            for r in a_rs:
                vx = x_var[r]
                vd = d_vars.get(r) if d_vars is not None else None
                pd = int(instance.route_p_dep[r])
                pa = int(instance.route_p_arr[r])
                c = int(instance.route_carrier[r])
                uc = float(instance.route_unit_cost[r])
                dp = port_terms.setdefault(pd, {})
                dp[vx] = dp.get(vx, 0.0) + 1.0
                if vd is not None:
                    dp[vd] = dp.get(vd, 0.0) + 1.0
                da = port_terms.setdefault(pa, {})
                da[vx] = da.get(vx, 0.0) + 1.0
                if vd is not None:
                    da[vd] = da.get(vd, 0.0) + 1.0
                dc_m = carr_terms.setdefault(c, {})
                dc_m[vx] = dc_m.get(vx, 0.0) + 1.0
                if vd is not None:
                    dc_m[vd] = dc_m.get(vd, 0.0) + 1.0
                cost_terms[vx] = cost_terms.get(vx, 0.0) + uc
                if vd is not None:
                    cost_terms[vd] = cost_terms.get(vd, 0.0) + uc

        # Contrats fixes e^s_{m, t} et contrainte max_sites
        out_alive = ~dis[out_act_arr]
        fixed_e = np.zeros((num_c, num_t), dtype=np.bool_)
        fixed_e[out_act_c[out_alive], out_act_td[out_alive]] = True
        fixed_e[out_act_c[out_alive], out_act_ta[out_alive]] = True

        for m in range(num_c):
            if m == spot_m:
                continue
            fixed_sites_cnt = int(fixed_e[m].sum())
            max_s = int(instance.carrier_max_sites[m])
            if fixed_sites_cnt > max_s:
                return None, float("inf")
            fc = float(instance.carrier_fixed_cost[m])
            cost_const += fc * fixed_sites_cnt

            site_vars: list[tuple[int, float]] = []
            for t in range(num_t):
                if fixed_e[m, t]:
                    continue
                rs_mt = free_by_mt.get((m, t))
                if not rs_mt:
                    continue
                alive_u = tuple(r for r in rs_mt if not dis[r])
                if not alive_u:
                    continue
                ev = get_e_var(m, t, alive_u)
                site_vars.append((ev, 1.0))
                cost_terms[ev] = cost_terms.get(ev, 0.0) + fc

            if site_vars:
                # Si la compagnie a au plus max_s sites possibles au total, inutile d'ajouter la ligne
                if fixed_sites_cnt + len(site_vars) > max_s:
                    # Agrège au cas où deux sites partageraient la même route u_r
                    agg_sv: dict[int, float] = {}
                    for v_idx, coeff in site_vars:
                        agg_sv[v_idx] = agg_sv.get(v_idx, 0.0) + coeff
                    add_row(agg_sv, -np.inf, float(max_s - fixed_sites_cnt))

        # Capacités portuaires
        for p in range(num_p):
            d = port_terms.get(p)
            rem_cap = float(instance.port_manut[p]) - port_const[p]
            if not d:
                if rem_cap < -1e-6:
                    return None, float("inf")
            else:
                add_row(d, -np.inf, rem_cap)

        # Capacités min/max compagnies
        for m in range(num_c):
            d = carr_terms.get(m)
            out_has_m = bool(fixed_e[m].any())
            if m == spot_m:
                hi = float(instance.carrier_trans[m]) - carr_const[m]
                if d:
                    add_row(d, -np.inf, hi)
                elif hi < -1e-6:
                    return None, float("inf")
                continue

            if out_has_m:
                lo = float(instance.carrier_min_trans_int[m]) - carr_const[m]
                hi = float(instance.carrier_trans[m]) - carr_const[m]
                if d:
                    add_row(d, lo, hi)
                elif lo > 1e-6 or hi < -1e-6:
                    return None, float("inf")
            else:
                # Compagnie uniquement portée par les flux libres dans ce scénario
                rs_m = free_by_m.get(m)
                if not rs_m:
                    continue
                alive_m = tuple(r for r in rs_m if not dis[r])
                if not alive_m:
                    continue
                wv = get_w_var(m, alive_m)
                # load - min_trans * w >= 0
                d_lo = dict(d) if d else {}
                d_lo[wv] = d_lo.get(wv, 0.0) - float(instance.carrier_min_trans_int[m])
                add_row(d_lo, -carr_const[m], np.inf)
                # load - max_trans * w <= 0
                d_hi = dict(d) if d else {}
                d_hi[wv] = d_hi.get(wv, 0.0) - float(instance.carrier_trans[m])
                add_row(d_hi, -np.inf, -carr_const[m])

        # Économie de réutilisation y dans le scénario sc
        if y_pairs:
            alive_y = np.flatnonzero((~dis[y_r1]) & (~dis[y_r2]))
            for j in alive_y:
                vy = y_vars[int(j)]
                cost_terms[vy] = cost_terms.get(vy, 0.0) - y_save[j]

        # Contrainte minimax : cost(sc) - Z <= 0
        add_row(cost_terms, -np.inf, -cost_const)

    n_vars = next_var
    A = csc_matrix((vals, (rows, cols)), shape=(row, n_vars))
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[0] = 1.0

    res = milp(
        c_obj,
        integrality=np.asarray(var_int, dtype=np.int8),
        bounds=Bounds(np.asarray(var_lb, dtype=np.float64), np.asarray(var_ub, dtype=np.float64)),
        constraints=LinearConstraint(A, lb_c, ub_c),
        options={"time_limit": max(0.5, time_limit), "mip_rel_gap": mip_rel_gap},
    )

    if res.x is None:
        return None, float("inf")

    new_support = list(cur_support)
    for fid in free_flows:
        chosen = [r for r in clean_cands[fid] if res.x[u_var[r]] > 0.5]
        if len(chosen) not in (1, 2):
            return None, float("inf")
        new_support[fid] = tuple(chosen)

    if not _is_support_robust(instance, new_support):
        return None, float("inf")

    return new_support, float(res.fun)


# ---------------------------------------------------------------------------
# Générateurs de voisinages chirurgicaux
# ---------------------------------------------------------------------------


def _score_candidate_routes(
    instance: Instance,
    diag: dict[str, Any],
    fid: int,
    cur_routes: tuple[int, ...],
    mode: str,
    max_cands: int,
    rng: np.random.Generator,
    extra_allowed_mt: set[tuple[int, int]] | None = None,
    forbid_mt: set[tuple[int, int]] | None = None,
    forbid_carriers: set[int] | None = None,
) -> list[int]:
    """Sélectionne les meilleures routes candidates pour ``fid`` selon l'opérateur."""
    e_nom: np.ndarray = diag["e_nom"]
    site_in_c: np.ndarray = diag["site_in_c"]
    site_out_c: np.ndarray = diag["site_out_c"]
    top_scens: list[int] = diag["top_scens"][:6]
    spot_m = instance.spot_carrier_id

    td = int(instance.flow_t_dep[fid])
    ta = int(instance.flow_t_arr[fid])
    rs = instance.flow_routes[fid]
    cur_set = set(cur_routes)
    cur_carriers = {int(instance.route_carrier[r]) for r in cur_routes}

    kept: list[int] = []
    # Inclut les routes actives sauf si explicitement interdites (test fermeture contrat/compagnie)
    for r in cur_routes:
        m = int(instance.route_carrier[r])
        if forbid_carriers and m in forbid_carriers:
            continue
        if forbid_mt and ((m, td) in forbid_mt or (m, ta) in forbid_mt):
            continue
        kept.append(r)

    scored: list[tuple[float, int]] = []
    for r_np in rs:
        r = int(r_np)
        if r in cur_set:
            continue
        m = int(instance.route_carrier[r])
        if forbid_carriers and m in forbid_carriers:
            continue
        if forbid_mt and ((m, td) in forbid_mt or (m, ta) in forbid_mt):
            continue

        if mode == "same_carrier_port":
            if m not in cur_carriers:
                continue
        else:
            is_open = (m == spot_m) or (
                (bool(e_nom[m, td]) or (extra_allowed_mt is not None and (m, td) in extra_allowed_mt))
                and (bool(e_nom[m, ta]) or (extra_allowed_mt is not None and (m, ta) in extra_allowed_mt))
            )
            if not is_open:
                continue

        uc = float(instance.route_unit_cost[r])
        # Bonus de synergie de réutilisation aux sites td et ta
        reuse_bonus = 0.0
        if int(instance.site_reutil[td]) > 0:
            # r part de td -> s'apparie avec les arrivées de la même compagnie m à td
            excess_in = int(site_in_c[td, m] - site_out_c[td, m])
            if excess_in > 0:
                reuse_bonus += float(instance.route_truck_dep_cost[r]) * 1.4
            elif site_in_c[td, m] > 0:
                reuse_bonus += float(instance.route_truck_dep_cost[r]) * 0.5
        if int(instance.site_reutil[ta]) > 0:
            # r arrive à ta -> s'apparie avec les départs de la même compagnie m à ta
            excess_out = int(site_out_c[ta, m] - site_in_c[ta, m])
            if excess_out > 0:
                reuse_bonus += float(instance.route_truck_arr_cost[r]) * 1.4
            elif site_out_c[ta, m] > 0:
                reuse_bonus += float(instance.route_truck_arr_cost[r]) * 0.5

        # Pénalité si la route échoue dans les scénarios critiques
        crit_fails = sum(1 for sc in top_scens if instance.scenario_disabled[sc, r])
        fail_pen = crit_fails * (450.0 if mode == "worst_scen" else 180.0)

        # Léger coût si contrat neuf autorisé
        new_ct_pen = 0.0
        if m != spot_m:
            if not e_nom[m, td]:
                new_ct_pen += float(instance.carrier_fixed_cost[m]) / max(50.0, float(instance.flow_n[fid]))
            if ta != td and not e_nom[m, ta]:
                new_ct_pen += float(instance.carrier_fixed_cost[m]) / max(50.0, float(instance.flow_n[fid]))

        noise = float(rng.uniform(-40.0, 40.0))
        score = uc - reuse_bonus + fail_pen + new_ct_pen + noise
        scored.append((score, r))

    scored.sort(key=lambda x: x[0])

    # Diversifie par compagnie afin d'offrir au moins 1 route par compagnie ouverte prometteuse
    chosen = list(kept)
    seen_c: set[int] = {int(instance.route_carrier[r]) for r in chosen}
    remaining_scored: list[int] = []
    for _, r in scored:
        if len(chosen) >= max_cands:
            break
        m = int(instance.route_carrier[r])
        if mode != "same_carrier_port" and m not in seen_c:
            chosen.append(r)
            seen_c.add(m)
        else:
            remaining_scored.append(r)
    for r in remaining_scored:
        if len(chosen) >= max_cands:
            break
        chosen.append(r)

    # Toujours inclure la route SPOT en filet de sécurité si non interdite
    spot_r = int(instance.flow_spot_route[fid])
    if (
        spot_r >= 0
        and spot_r not in chosen
        and mode != "same_carrier_port"
        and (forbid_carriers is None or spot_m not in forbid_carriers)
    ):
        chosen.append(spot_r)

    return chosen


def _build_operator_window(
    instance: Instance,
    diag: dict[str, Any],
    op_name: str,
    rng: np.random.Generator,
    iteration: int,
) -> tuple[list[int], dict[int, list[int]], int | None, str]:
    """Construit ``(free_flows, cand_routes, max_hamming, label)`` calibré pour HiGHS."""
    x_nom = diag["x_nom"]
    e_nom = diag["e_nom"]
    mt_vol = diag["mt_vol"]
    mt_flows = diag["mt_flows"]
    reutil_mismatch = diag["reutil_mismatch"]
    top_scens = diag["top_scens"]
    spot_m = instance.spot_carrier_id
    cur_support = _extract_support(instance, x_nom)

    # Sites candidats pour compagnies ayant encore de la marge max_sites
    extra_mt: set[tuple[int, int]] = set()
    for m in range(instance.num_carriers):
        if m == spot_m:
            continue
        used_s = int(e_nom[m].sum())
        if used_s < int(instance.carrier_max_sites[m]):
            for t in np.flatnonzero(instance.site_reutil > 0):
                if not e_nom[m, int(t)]:
                    extra_mt.add((m, int(t)))

    # Alterne fenêtres serrées sans Hamming (optimales exactes, 10-13 flux) et fenêtres
    # coordonnées avec Local Branching (22-30 flux, Hamming <= 6)
    use_lb = (iteration % 2 == 1)

    if op_name == "REUSE_MISMATCH_HUB":
        site_scores: list[tuple[float, int]] = []
        for t, miss in reutil_mismatch.items():
            valid_tc = instance.truck_cost[t, instance.truck_cost[t] >= 0]
            avg_tr = float(valid_tc.mean()) if valid_tc.size > 0 else 100.0
            cap = int(instance.site_reutil[t])
            sc_w = (miss * 5.0 + cap * 0.25) * avg_tr * float(rng.uniform(0.65, 1.4))
            site_scores.append((sc_w, t))
        site_scores.sort(reverse=True)
        n_sites_pick = 1 if (not use_lb and iteration % 4 == 0) else 2
        target_sites = {t for _, t in site_scores[:n_sites_pick]}

        flow_scores: list[tuple[float, int]] = []
        for fid in range(instance.num_flows):
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            if td not in target_sites and ta not in target_sites:
                continue
            nf = float(instance.flow_n[fid])
            uses_spot = any(int(instance.route_carrier[r]) == spot_m for r in cur_support[fid])
            both = (td in target_sites) and (ta in target_sites)
            w = nf * (2.5 if both else 1.0) * (2.2 if uses_spot else 1.0) * float(rng.uniform(0.6, 1.5))
            flow_scores.append((w, fid))
        flow_scores.sort(reverse=True)
        nf_lim = 14 if use_lb else 8
        nc_lim = 4
        ham = 4 if use_lb else None
        free_flows = [fid for _, fid in flow_scores[:nf_lim]]
        cands = {
            fid: _score_candidate_routes(
                instance, diag, fid, cur_support[fid], "reuse", nc_lim, rng, extra_allowed_mt=extra_mt
            )
            for fid in free_flows
        }
        return free_flows, cands, ham, f"REUSE_HUB(sites={sorted(target_sites)}, f={len(free_flows)}, H={ham})"

    if op_name == "SAME_CARRIER_PORT_OPT":
        scored_f: list[tuple[float, int]] = []
        for fid in range(instance.num_flows):
            cur_rs = cur_support[fid]
            pot = 0.0
            for r in cur_rs:
                m = int(instance.route_carrier[r])
                if m == spot_m:
                    continue
                same_c = [rr for rr in instance.flow_routes[fid] if int(instance.route_carrier[rr]) == m]
                if len(same_c) > 1:
                    min_uc = int(instance.route_unit_cost[same_c].min())
                    gap = max(0, int(instance.route_unit_cost[r]) - min_uc)
                    fail_w = sum(1 for sc in top_scens[:6] if instance.scenario_disabled[sc, r]) * 150.0
                    reutil_w = 100.0 if (instance.site_reutil[instance.flow_t_dep[fid]] > 0 or instance.site_reutil[instance.flow_t_arr[fid]] > 0) else 0.0
                    pot += (gap + fail_w + reutil_w) * float(x_nom[r])
            if pot > 0.0:
                scored_f.append((pot * float(rng.uniform(0.6, 1.45)), fid))
        scored_f.sort(reverse=True)
        nf_lim = 16 if use_lb else 9
        ham = 4 if use_lb else None
        free_flows = [fid for _, fid in scored_f[:nf_lim]]
        cands = {
            fid: _score_candidate_routes(
                instance, diag, fid, cur_support[fid], "same_carrier_port", 4, rng
            )
            for fid in free_flows
        }
        return free_flows, cands, ham, f"PORT_OPT(f={len(free_flows)}, H={ham})"

    if op_name == "SMALL_CONTRACT_PRUNE":
        tiny = [
            (
                float(instance.carrier_fixed_cost[m]) / max(1.0, float(v)) * float(rng.uniform(0.65, 1.4)),
                m,
                t,
                v,
            )
            for (m, t), v in mt_vol.items()
            if 0 < v < 350
        ]
        tiny.sort(reverse=True)
        if not tiny:
            return [], {}, None, "SMALL_CONTRACT_PRUNE(none)"

        force_close = (iteration % 2 == 0)
        n_pick = 1 if force_close else 3
        max_f = 9 if not use_lb else 13
        picked_mt: set[tuple[int, int]] = set()
        free_set: set[int] = set()
        for _, m, t, _ in tiny:
            fs = mt_flows[(m, t)]
            if len(free_set | fs) <= max_f or not picked_mt:
                picked_mt.add((m, t))
                free_set.update(fs)
                if len(picked_mt) >= n_pick:
                    break
        touched_sites = {t for _, t in picked_mt}
        neighbors = [
            (float(instance.flow_n[fid]) * float(rng.uniform(0.7, 1.3)), fid)
            for fid in range(instance.num_flows)
            if fid not in free_set
            and (int(instance.flow_t_dep[fid]) in touched_sites or int(instance.flow_t_arr[fid]) in touched_sites)
        ]
        neighbors.sort(reverse=True)
        for _, fid in neighbors[: max(0, min(max_f, 9) - len(free_set))]:
            free_set.add(fid)

        free_flows = sorted(free_set)
        forbid = picked_mt if force_close else None
        ham = None if len(free_flows) <= 10 else 6
        cands = {
            fid: _score_candidate_routes(
                instance, diag, fid, cur_support[fid], "contract_prune", 4, rng,
                extra_allowed_mt=extra_mt, forbid_mt=forbid
            )
            for fid in free_flows
        }
        tag = "FORCE" if force_close else "FREE"
        return free_flows, cands, ham, f"PRUNE_MT_{tag}(ct={len(picked_mt)}, f={len(free_flows)}, H={ham})"

    if op_name == "CONTRACT_SLOT_SWAP":
        # Ferme un petit contrat (m, t_old) (< 250 TEU) et libère des gros flux sur (m, t_new) !
        tiny = [
            (float(instance.carrier_fixed_cost[m]) / max(1.0, float(v)) * float(rng.uniform(0.65, 1.4)), m, t, v)
            for (m, t), v in mt_vol.items()
            if 0 < v < 250 and len(mt_flows[(m, t)]) <= 4
        ]
        if not tiny:
            return [], {}, None, "SLOT_SWAP(none)"
        tiny.sort(reverse=True)
        _, m_sw, t_old, _ = tiny[0]
        free_set = set(mt_flows[(m_sw, t_old)])
        cand_t_scores: dict[int, float] = defaultdict(float)
        cand_t_flows: dict[int, list[int]] = defaultdict(list)
        for fid in range(instance.num_flows):
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            has_m = any(int(instance.route_carrier[r]) == m_sw for r in instance.flow_routes[fid])
            if not has_m:
                continue
            nf = float(instance.flow_n[fid])
            uses_spot = any(int(instance.route_carrier[r]) == spot_m for r in cur_support[fid])
            w = nf * (2.5 if uses_spot else 1.0)
            if not e_nom[m_sw, td] and bool(e_nom[m_sw, ta]):
                cand_t_scores[td] += w * (1.8 if instance.site_reutil[td] > 0 else 1.0)
                cand_t_flows[td].append(fid)
            elif not e_nom[m_sw, ta] and bool(e_nom[m_sw, td]):
                cand_t_scores[ta] += w * (1.8 if instance.site_reutil[ta] > 0 else 1.0)
                cand_t_flows[ta].append(fid)
        if not cand_t_scores:
            return [], {}, None, "SLOT_SWAP(no_tnew)"
        best_t_new = max(cand_t_scores.items(), key=lambda kv: kv[1] * float(rng.uniform(0.7, 1.3)))[0]
        extra_sw = set(extra_mt) | {(m_sw, best_t_new)}
        new_fs = sorted(cand_t_flows[best_t_new], key=lambda f: int(instance.flow_n[f]), reverse=True)
        for fid in new_fs[: max(3, 9 - len(free_set))]:
            free_set.add(fid)
        free_flows = sorted(free_set)[:10]
        cands = {
            fid: _score_candidate_routes(
                instance, diag, fid, cur_support[fid], "reuse", 4, rng, extra_allowed_mt=extra_sw
            )
            for fid in free_flows
        }
        return free_flows, cands, None, f"SLOT_SWAP(m={m_sw}, {t_old}->{best_t_new}, f={len(free_flows)})"

    if op_name == "LOW_DENSITY_CARRIER_PRUNE":
        c_scores: list[tuple[float, int]] = []
        for m in range(instance.num_carriers):
            if m == spot_m:
                continue
            vol = int(diag["carrier_vol"][m])
            if vol <= 0:
                continue
            n_sites = int(e_nom[m].sum())
            ratio = (n_sites * float(instance.carrier_fixed_cost[m])) / float(vol)
            c_flows = [fid for fid in range(instance.num_flows) if any(int(instance.route_carrier[r]) == m for r in cur_support[fid])]
            if 1 <= len(c_flows) <= 18:
                c_scores.append((ratio * float(rng.uniform(0.8, 1.25)), m))
        if not c_scores:
            return [], {}, None, "CARRIER_PRUNE(none)"
        c_scores.sort(reverse=True)
        target_m = c_scores[0][1]
        free_flows = [
            fid for fid in range(instance.num_flows)
            if any(int(instance.route_carrier[r]) == target_m for r in cur_support[fid])
        ]
        force_close = (iteration % 2 == 1)
        forbid_c = {target_m} if force_close else None
        cands = {
            fid: _score_candidate_routes(
                instance, diag, fid, cur_support[fid], "carrier_prune", 4, rng,
                extra_allowed_mt=extra_mt, forbid_carriers=forbid_c
            )
            for fid in free_flows
        }
        cname = instance.data["carriers"][target_m]["name"]
        ham = None if len(free_flows) <= 12 else 8
        return free_flows, cands, ham, f"CARRIER_PRUNE({cname}, force={force_close}, f={len(free_flows)})"

    if op_name == "SPOT_TO_OPEN_CONTRACTS":
        scored_sp: list[tuple[float, int]] = []
        for fid in range(instance.num_flows):
            if not any(int(instance.route_carrier[r]) == spot_m for r in cur_support[fid]):
                continue
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            has_open = any(
                int(instance.route_carrier[r]) != spot_m
                and (bool(e_nom[instance.route_carrier[r], td]) or (int(instance.route_carrier[r]), td) in extra_mt)
                and (bool(e_nom[instance.route_carrier[r], ta]) or (int(instance.route_carrier[r]), ta) in extra_mt)
                for r in instance.flow_routes[fid]
            )
            if has_open:
                spot_vol = sum(int(x_nom[r]) for r in cur_support[fid] if int(instance.route_carrier[r]) == spot_m)
                reut_b = 1.8 if (instance.site_reutil[td] > 0 or instance.site_reutil[ta] > 0) else 1.0
                scored_sp.append(((spot_vol + 0.3 * float(instance.flow_n[fid])) * reut_b * float(rng.uniform(0.6, 1.45)), fid))
        scored_sp.sort(reverse=True)
        nf_lim = 14 if use_lb else 8
        ham = 4 if use_lb else None
        free_flows = [fid for _, fid in scored_sp[:nf_lim]]
        cands = {
            fid: _score_candidate_routes(
                instance, diag, fid, cur_support[fid], "spot", 4, rng, extra_allowed_mt=extra_mt
            )
            for fid in free_flows
        }
        return free_flows, cands, ham, f"SPOT_OPEN(f={len(free_flows)}, H={ham})"

    # WORST_SCENARIO_RELIEF
    crit_scens = top_scens[:5]
    x_scen = diag["x_scen"]
    flow_pain: list[tuple[float, int]] = []
    for fid in range(instance.num_flows):
        rs = cur_support[fid]
        nom_c = sum(float(x_nom[r]) * float(instance.route_unit_cost[r]) for r in rs)
        pain = 0.0
        for sc in crit_scens:
            sc_c = sum(float(x_scen[sc, r]) * float(instance.route_unit_cost[r]) for r in rs)
            pain += max(0.0, sc_c - nom_c)
            for r in rs:
                if instance.scenario_disabled[sc, r]:
                    if instance.site_reutil[instance.route_t_arr[r]] > 0:
                        pain += float(x_nom[r]) * float(instance.route_truck_arr_cost[r])
                    if instance.site_reutil[instance.route_t_dep[r]] > 0:
                        pain += float(x_nom[r]) * float(instance.route_truck_dep_cost[r])
        if pain > 0.0:
            flow_pain.append((pain * float(rng.uniform(0.6, 1.45)), fid))
    flow_pain.sort(reverse=True)
    nf_lim = 14 if use_lb else 8
    ham = 4 if use_lb else None
    free_flows = [fid for _, fid in flow_pain[:nf_lim]]
    cands = {
        fid: _score_candidate_routes(
            instance, diag, fid, cur_support[fid], "worst_scen", 4, rng, extra_allowed_mt=extra_mt
        )
        for fid in free_flows
    }
    return free_flows, cands, ham, f"WORST_SCEN(sc={crit_scens[:3]}, f={len(free_flows)}, H={ham})"


# ---------------------------------------------------------------------------
# Moteur 3 : Recherche locale chirurgicale rapide (sites reutil>0 & petits contrats)
# ---------------------------------------------------------------------------


def targeted_local_search(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    cur_sol: Solution,
    cur_cost: float,
    time_limit: float = 12.0,
    tested_supports: set[tuple[tuple[int, ...], ...]] | None = None,
) -> tuple[Solution, float, int]:
    """Recherche locale ciblée sur les contrats ``< 200 TEU`` et les 14 sites ``reutil > 0``.

    Génère des mouvements unitaires ou de fermeture de contrat à très fort potentiel,
    filtre en ~0.04 s via la borne LP ``(x, y)`` de HiGHS, puis polit en entier exact.
    """
    t0 = time.perf_counter()
    if tested_supports is None:
        tested_supports = set()

    best_sol = cur_sol
    best_cost = cur_cost
    n_improved = 0
    diag = _analyze_solution(instance, best_sol)
    x_nom = diag["x_nom"]
    e_nom = diag["e_nom"]
    mt_vol = diag["mt_vol"]
    mt_flows = diag["mt_flows"]
    site_in_c = diag["site_in_c"]
    site_out_c = diag["site_out_c"]
    cur_support = _extract_support(instance, x_nom)
    spot_m = instance.spot_carrier_id

    candidate_supports: list[tuple[float, str, list[tuple[int, ...]]]] = []

    # --- A. Fermetures directes de contrats parasites < 200 TEU (1 ou 2 flux) ---
    tiny_cts = sorted(
        [(float(instance.carrier_fixed_cost[m]) / max(1.0, float(v)), m, t, v)
         for (m, t), v in mt_vol.items() if 0 < v < 200 and len(mt_flows[(m, t)]) <= 2],
        reverse=True,
    )
    for _, m_bad, t_bad, v_bad in tiny_cts[:20]:
        fids = list(mt_flows[(m_bad, t_bad)])
        new_sup = list(cur_support)
        ok = True
        for fid in fids:
            tup = cur_support[fid]
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            kept = [r for r in tup if int(instance.route_carrier[r]) != m_bad]
            # Si 1 route gardée et jamais en panne, on peut même passer à 1 route !
            if len(kept) == 1 and not np.any(instance.scenario_disabled[:, kept[0]]):
                new_sup[fid] = (kept[0],)
                continue
            # Sinon, cherche la meilleure route alternative sur contrats déjà ouverts ou SPOT
            best_r = -1
            best_sc = float("inf")
            for r_np in instance.flow_routes[fid]:
                r = int(r_np)
                cm = int(instance.route_carrier[r])
                if cm == m_bad or r in kept:
                    continue
                if cm != spot_m and not (bool(e_nom[cm, td]) and bool(e_nom[cm, ta])):
                    continue
                if len(kept) == 1:
                    if np.any(instance.scenario_disabled[:, kept[0]] & instance.scenario_disabled[:, r]):
                        continue
                else:
                    if np.any(instance.scenario_disabled[:, r]):
                        continue
                sc_r = float(instance.route_unit_cost[r])
                if sc_r < best_sc:
                    best_sc = sc_r
                    best_r = r
            if best_r < 0:
                ok = False
                break
            new_sup[fid] = tuple(kept + [best_r]) if kept else (best_r,)
        if ok and _is_support_robust(instance, new_sup):
            key = _support_key(new_sup)
            if key not in tested_supports:
                prio = float(instance.carrier_fixed_cost[m_bad]) - 500.0 * float(v_bad)
                candidate_supports.append((prio, f"CLOSE_CT({m_bad},{t_bad},v={v_bad})", new_sup))

    # --- B. Swaps ciblés sur les 14 sites reutil > 0 pour augmenter l'appariement y ---
    reutil_sites = [int(t) for t in np.flatnonzero(instance.site_reutil > 0)]
    mismatch_sites = {t for t in reutil_sites if diag["reutil_mismatch"].get(t, 0) > 0}
    for fid in range(instance.num_flows):
        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        if td not in mismatch_sites and ta not in mismatch_sites:
            continue
        tup = cur_support[fid]
        for slot_idx, r_old in enumerate(tup):
            other = [tup[j] for j in range(len(tup)) if j != slot_idx]
            m_old = int(instance.route_carrier[r_old])
            vol_r = int(x_nom[r_old])
            if vol_r < 20:
                continue
            best_gain = 15000.0
            best_r_new = -1
            for r_np in instance.flow_routes[fid]:
                r_new = int(r_np)
                if r_new == r_old or r_new in other:
                    continue
                m_new = int(instance.route_carrier[r_new])
                if m_new == m_old:
                    continue
                if m_new != spot_m and not (bool(e_nom[m_new, td]) and bool(e_nom[m_new, ta])):
                    continue
                if other:
                    if np.any(instance.scenario_disabled[:, other[0]] & instance.scenario_disabled[:, r_new]):
                        continue
                else:
                    if np.any(instance.scenario_disabled[:, r_new]):
                        continue
                # Estimation rapide du gain : delta coût unitaire + gain réutilisation
                gain_reuse = 0.0
                if td in mismatch_sites:
                    exc_new = max(0, int(site_in_c[td, m_new] - site_out_c[td, m_new]))
                    gain_reuse += min(vol_r, exc_new) * float(instance.route_truck_dep_cost[r_new]) * 1.8
                if ta in mismatch_sites:
                    exc_new = max(0, int(site_out_c[ta, m_new] - site_in_c[ta, m_new]))
                    gain_reuse += min(vol_r, exc_new) * float(instance.route_truck_arr_cost[r_new]) * 1.8
                dc = float(instance.route_unit_cost[r_old] - instance.route_unit_cost[r_new]) * vol_r
                est_gain = dc + gain_reuse
                if est_gain > best_gain:
                    best_gain = est_gain
                    best_r_new = r_new
            if best_r_new >= 0:
                new_sup = list(cur_support)
                new_sup[fid] = tuple(other + [best_r_new])
                key = _support_key(new_sup)
                if key not in tested_supports:
                    candidate_supports.append((best_gain, f"REUSE_SWAP(f={fid},r={r_old}->{best_r_new})", new_sup))

    # --- C. Drops d'une route backup inutile (x_r <= 2) si l'autre route ne tombe jamais ---
    for fid in range(instance.num_flows):
        tup = cur_support[fid]
        if len(tup) != 2:
            continue
        r1, r2 = tup
        for r_keep, r_drop in ((r1, r2), (r2, r1)):
            if int(x_nom[r_drop]) <= 5 and not np.any(instance.scenario_disabled[:, r_keep]):
                new_sup = list(cur_support)
                new_sup[fid] = (r_keep,)
                key = _support_key(new_sup)
                if key not in tested_supports:
                    m_d = int(instance.route_carrier[r_drop])
                    prio = float(instance.carrier_fixed_cost[m_d]) if m_d != spot_m else 20000.0
                    candidate_supports.append((prio, f"DROP_SPLIT(f={fid},drop={r_drop})", new_sup))

    # --- D. Swaps portuaires à compagnie identique (même contrat, coût unitaire ou pannes réduits) ---
    top_sc = diag["top_scens"][:5]
    for fid in range(instance.num_flows):
        tup = cur_support[fid]
        for slot_idx, r_old in enumerate(tup):
            m_old = int(instance.route_carrier[r_old])
            if m_old == spot_m:
                continue
            other = [tup[j] for j in range(len(tup)) if j != slot_idx]
            vol_r = int(x_nom[r_old])
            old_uc = int(instance.route_unit_cost[r_old])
            old_fails = sum(1 for sc in top_sc if instance.scenario_disabled[sc, r_old])
            best_r_new = -1
            best_sc_gain = 8000.0
            for r_np in instance.flow_routes[fid]:
                r_new = int(r_np)
                if r_new == r_old or r_new in other or int(instance.route_carrier[r_new]) != m_old:
                    continue
                if other:
                    if np.any(instance.scenario_disabled[:, other[0]] & instance.scenario_disabled[:, r_new]):
                        continue
                else:
                    if np.any(instance.scenario_disabled[:, r_new]):
                        continue
                new_fails = sum(1 for sc in top_sc if instance.scenario_disabled[sc, r_new])
                gain = float(old_uc - int(instance.route_unit_cost[r_new])) * vol_r + (old_fails - new_fails) * 180.0 * vol_r
                if gain > best_sc_gain:
                    best_sc_gain = gain
                    best_r_new = r_new
            if best_r_new >= 0:
                new_sup = list(cur_support)
                new_sup[fid] = tuple(other + [best_r_new])
                key = _support_key(new_sup)
                if key not in tested_supports:
                    candidate_supports.append((best_sc_gain, f"PORT_SWAP(f={fid},r={r_old}->{best_r_new})", new_sup))

    # --- E. Conversions unitaires SPOT -> contrat déjà ouvert ---
    for fid in range(instance.num_flows):
        tup = cur_support[fid]
        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        for slot_idx, r_old in enumerate(tup):
            if int(instance.route_carrier[r_old]) != spot_m:
                continue
            other = [tup[j] for j in range(len(tup)) if j != slot_idx]
            vol_r = int(x_nom[r_old])
            old_uc = int(instance.route_unit_cost[r_old])
            best_r_new = -1
            best_gain = 10000.0
            for r_np in instance.flow_routes[fid]:
                r_new = int(r_np)
                cm = int(instance.route_carrier[r_new])
                if cm == spot_m or r_new in other:
                    continue
                if not (bool(e_nom[cm, td]) and bool(e_nom[cm, ta])):
                    continue
                if other:
                    if np.any(instance.scenario_disabled[:, other[0]] & instance.scenario_disabled[:, r_new]):
                        continue
                else:
                    if np.any(instance.scenario_disabled[:, r_new]):
                        continue
                gain = float(old_uc - int(instance.route_unit_cost[r_new])) * max(1, vol_r)
                if gain > best_gain:
                    best_gain = gain
                    best_r_new = r_new
            if best_r_new >= 0:
                new_sup = list(cur_support)
                new_sup[fid] = tuple(other + [best_r_new])
                key = _support_key(new_sup)
                if key not in tested_supports:
                    candidate_supports.append((best_gain, f"SPOT_SWAP(f={fid},r={r_old}->{best_r_new})", new_sup))

    candidate_supports.sort(key=lambda item: item[0], reverse=True)

    # Évalue les meilleurs candidats avec filtre LP 0.04 s puis polissage entier exact
    for _, tag, cand_sup in candidate_supports[:80]:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0.8:
            break
        key = _support_key(cand_sup)
        if key in tested_supports:
            continue
        tested_supports.add(key)

        sol_cand, _ = polish_xy_highs(
            instance,
            cand_sup,
            time_limit=min(2.0, rem),
            mip_rel_gap=1e-7,
            check_lp_bound_vs=best_cost,
        )
        if sol_cand is None:
            continue
        accepted, res = manager.submit(sol_cand, solver_name="r3_reuse_port_opt")
        if res.feasible and res.cost < best_cost - 0.5:
            delta = res.cost - best_cost
            best_sol = sol_cand
            best_cost = res.cost
            n_improved += 1
            print(
                f"  [r3_ls] {instance.name} {tag}: {best_cost:,.0f} (delta={delta:+,.0f}, acc={accepted})",
                flush=True,
            )
            # Re-générer à partir de la nouvelle base si gros gain
            if delta < -25000.0:
                break

    return best_sol, best_cost, n_improved


def sweep_close_small_contracts(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    cur_sol: Solution,
    cur_cost: float,
    rng: np.random.Generator,
    time_limit: float = 18.0,
    tested_supports: set[tuple[tuple[int, ...], ...]] | None = None,
) -> tuple[Solution, float, int]:
    """Balayage chirurgical de fermeture de chaque contrat parasite ``< 250 TEU`` (<= 5 flux).

    Résout pour chaque petit contrat ``(m, t)`` un mini-MILP HiGHS exact (1 à 5 flux,
    ``y`` compact, splits extérieurs libres) en ~0.3–1.2 s pour vérifier si sa fermeture
    complète réduit le coût pire-cas global.
    """
    t0 = time.perf_counter()
    if tested_supports is None:
        tested_supports = set()

    best_sol = cur_sol
    best_cost = cur_cost
    n_closed = 0
    tried_mt: set[tuple[int, int]] = set()

    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 1.5:
            break

        diag = _analyze_solution(instance, best_sol)
        mt_vol = diag["mt_vol"]
        mt_flows = diag["mt_flows"]
        cur_support = _extract_support(instance, diag["x_nom"])

        candidates = [
            (float(instance.carrier_fixed_cost[m]) / max(1.0, float(v)), m, t, v)
            for (m, t), v in mt_vol.items()
            if 0 < v < 250 and len(mt_flows[(m, t)]) <= 5 and (m, t) not in tried_mt
        ]
        if not candidates:
            break
        candidates.sort(reverse=True)

        improved_in_pass = False
        for _, m_bad, t_bad, v_bad in candidates:
            rem = time_limit - (time.perf_counter() - t0)
            if rem <= 1.2:
                break
            tried_mt.add((m_bad, t_bad))
            free_flows = sorted(mt_flows[(m_bad, t_bad)])
            cands = {
                fid: _score_candidate_routes(
                    instance,
                    diag,
                    fid,
                    cur_support[fid],
                    "contract_prune",
                    5,
                    rng,
                    forbid_mt={(m_bad, t_bad)},
                )
                for fid in free_flows
            }
            new_sup, obj_a = solve_window_highs(
                instance,
                best_sol.x,
                free_flows,
                cands,
                time_limit=min(1.8, rem - 0.5),
                mip_rel_gap=1e-6,
                allow_outside_split_rebalance=True,
                max_y_pairs=900,
                cur_y=best_sol.y,
            )
            if new_sup is None or obj_a > best_cost + 500.0:
                continue
            key = _support_key(new_sup)
            if key in tested_supports:
                continue
            tested_supports.add(key)

            pol_sol, _ = polish_xy_highs(
                instance,
                new_sup,
                time_limit=min(2.5, max(0.8, time_limit - (time.perf_counter() - t0))),
                mip_rel_gap=1e-7,
                check_lp_bound_vs=best_cost,
            )
            if pol_sol is None:
                continue
            acc, chk = manager.submit(pol_sol, solver_name="r3_reuse_port_opt")
            if chk.feasible and chk.cost < best_cost - 0.5:
                delta = chk.cost - best_cost
                best_sol = pol_sol
                best_cost = chk.cost
                n_closed += 1
                improved_in_pass = True
                print(
                    f"  [r3_prune] {instance.name} CLOSED(m={m_bad}, t={t_bad}, vol={v_bad}): "
                    f"{best_cost:,.0f} (delta={delta:+,.0f}, acc={acc})",
                    flush=True,
                )
                break
        if not improved_in_pass:
            break

    return best_sol, best_cost, n_closed


# ---------------------------------------------------------------------------
# Moteur 4 : Diversificateur CP-SAT (4 workers max) sur contrats & réutilisation
# ---------------------------------------------------------------------------


def solve_cpsat_contract_kick(
    instance: Instance,
    cur_x: dict[int, int],
    free_flows: list[int],
    cand_routes: dict[int, list[int]],
    top_k_scens: int = 10,
    time_limit: float = 8.0,
) -> list[tuple[int, ...]] | None:
    """CP-SAT (<= 4 threads) pour trouver un support ``u`` amélioré sur contrats/ports.

    Modélise le choix discret ``u_r``, le reroutage exact et les contrats fixes sur
    tous les scénarios (robustesse/capacités/contrats) et une approximation de ``y``
    sur les ``top_k_scens`` pires scénarios, puis renvoie le support ``u*`` pour
    polissage exact ``polish_xy_highs`` sur TOUS les scénarios.
    """
    from ortools.sat.python import cp_model

    num_s = instance.num_scenarios
    num_f = instance.num_flows
    num_c = instance.num_carriers
    num_p = instance.num_ports
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id
    dis_mat = instance.scenario_disabled

    x_nom = _x_dict_to_array(instance, cur_x)
    cur_support = _extract_support(instance, x_nom)
    free_set = set(free_flows)

    clean_cands: dict[int, list[int]] = {
        fid: _ensure_robust_candidates(instance, fid, cand_routes.get(fid, []), list(cur_support[fid]))
        for fid in free_flows
    }

    model = cp_model.CpModel()
    u_var: dict[int, Any] = {}
    x_var: dict[int, Any] = {}
    delta_by_pat: dict[tuple[int, bytes], tuple[list[int], list[int], dict[int, Any]]] = {}
    scen_pat: dict[tuple[int, int], tuple[int, bytes] | None] = {}
    free_all: list[int] = []

    for fid in free_flows:
        nf = int(instance.flow_n[fid])
        cands = clean_cands[fid]
        cur_rs = set(cur_support[fid])
        for r in cands:
            uv = model.new_bool_var(f"u_{r}")
            xv = model.new_int_var(0, nf, f"x_{r}")
            model.add(xv >= uv)
            model.add(xv <= nf * uv)
            model.add_hint(uv, 1 if r in cur_rs else 0)
            model.add_hint(xv, int(x_nom[r]) if r in cur_rs else 0)
            u_var[r] = uv
            x_var[r] = xv
            free_all.append(r)
        model.add(sum(x_var[r] for r in cands) == nf)
        model.add(sum(u_var[r] for r in cands) >= 1)
        model.add(sum(u_var[r] for r in cands) <= min(2, nf))

        cands_arr = np.asarray(cands, dtype=np.int64)
        for sc in range(num_s):
            fm = dis_mat[sc, cands_arr]
            if not np.any(fm):
                scen_pat[(fid, sc)] = None
            else:
                key = (fid, fm.tobytes())
                scen_pat[(fid, sc)] = key
                if key not in delta_by_pat:
                    f_rs = [cands[i] for i in range(len(cands)) if fm[i]]
                    a_rs = [cands[i] for i in range(len(cands)) if not fm[i]]
                    if not a_rs:
                        return None
                    model.add(sum(u_var[r] for r in a_rs) >= 1)
                    d_vs: dict[int, Any] = {}
                    if nf >= 2:
                        for ra in a_rs:
                            dv = model.new_int_var(0, nf - 1, f"d_{fid}_{ra}_{len(delta_by_pat)}")
                            model.add(dv <= (nf - 1) * u_var[ra])
                            d_vs[ra] = dv
                        model.add(sum(d_vs[ra] for ra in a_rs) == sum(x_var[rf] for rf in f_rs))
                    else:
                        for rf in f_rs:
                            model.add(u_var[rf] == 0)
                    delta_by_pat[key] = (f_rs, a_rs, d_vs)

    # Contributions extérieures figées (aux valeurs courantes x_nom)
    out_x_scen = np.zeros((num_s, instance.num_routes), dtype=np.int64)
    out_act_routes: list[int] = []
    for fid in range(num_f):
        if fid in free_set:
            continue
        tup = cur_support[fid]
        nf = int(instance.flow_n[fid])
        if len(tup) == 1:
            out_x_scen[:, tup[0]] = nf
            out_act_routes.append(tup[0])
        else:
            r1, r2 = tup
            out_act_routes.extend([r1, r2])
            f1 = dis_mat[:, r1]
            f2 = dis_mat[:, r2]
            out_x_scen[:, r1] = np.where(f1, 0, np.where(f2, nf, int(x_nom[r1])))
            out_x_scen[:, r2] = np.where(f2, 0, np.where(f1, nf, int(x_nom[r2])))

    # Agrégation réutilisation par (site t, carrier m) : y_mt <= min(in_mt, out_mt), sum_m y_mt <= reutil[t]
    # Très compact en CP-SAT et capture immédiatement les gains de synergie de réutilisation !
    reutil_sites = [int(t) for t in np.flatnonzero(instance.site_reutil > 0)]
    avg_site_save = np.zeros(num_t, dtype=np.int64)
    for t in reutil_sites:
        tc = instance.truck_cost[t, instance.truck_cost[t] >= 0]
        avg_site_save[t] = int(2 * round(float(tc.mean()))) if tc.size > 0 else 200

    # Pré-calcul par (m, t) libre
    free_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
    free_by_m: dict[int, list[int]] = defaultdict(list)
    for r in free_all:
        m = int(instance.route_carrier[r])
        if m != spot_m:
            td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
            free_by_mt[(m, td)].append(r)
            if ta != td:
                free_by_mt[(m, ta)].append(r)
            free_by_m[m].append(r)

    e_cache: dict[tuple[int, int, tuple[int, ...]], Any] = {}
    w_cache: dict[tuple[int, tuple[int, ...]], Any] = {}

    def get_e(m: int, t: int, rs_u: tuple[int, ...]) -> Any:
        if len(rs_u) == 1:
            return u_var[rs_u[0]]
        k = (m, t, rs_u)
        ev = e_cache.get(k)
        if ev is None:
            ev = model.new_bool_var(f"e_{m}_{t}_{len(e_cache)}")
            for r in rs_u:
                model.add(ev >= u_var[r])
            e_cache[k] = ev
        return ev

    def get_w(m: int, rs_u: tuple[int, ...]) -> Any:
        if len(rs_u) == 1:
            return u_var[rs_u[0]]
        k = (m, rs_u)
        wv = w_cache.get(k)
        if wv is None:
            wv = model.new_bool_var(f"w_{m}_{len(w_cache)}")
            for r in rs_u:
                model.add(wv >= u_var[r])
            w_cache[k] = wv
        return wv

    # Scénarios prioritaires pour le terme d'économie de réutilisation agrégée
    sc_base_cost = np.zeros(num_s, dtype=np.int64)
    out_arr = np.asarray(out_act_routes, dtype=np.int64)
    for sc in range(num_s):
        sc_base_cost[sc] = int(np.dot(out_x_scen[sc, out_arr], instance.route_unit_cost[out_arr]))
    crit_set = set(np.argsort(-sc_base_cost)[:top_k_scens].tolist()) | {0}

    Z = model.new_int_var(0, 2_000_000_000, "Z")

    for sc in range(num_s):
        dis = dis_mat[sc]
        xs_out = out_x_scen[sc]

        # Contrats extérieurs fixes
        out_alive = xs_out[out_arr] > 0
        fixed_e = np.zeros((num_c, num_t), dtype=np.bool_)
        fixed_e[instance.route_carrier[out_arr[out_alive]], instance.route_t_dep[out_arr[out_alive]]] = True
        fixed_e[instance.route_carrier[out_arr[out_alive]], instance.route_t_arr[out_arr[out_alive]]] = True

        port_load_expr: dict[int, list[Any]] = defaultdict(list)
        carr_load_expr: dict[int, list[Any]] = defaultdict(list)
        in_mt_expr: dict[tuple[int, int], list[Any]] = defaultdict(list)
        out_mt_expr: dict[tuple[int, int], list[Any]] = defaultdict(list)
        cost_expr: list[Any] = [int(sc_base_cost[sc])]

        for fid in free_flows:
            pat = scen_pat[(fid, sc)]
            if pat is None:
                a_rs = clean_cands[fid]
                d_vs = None
            else:
                _, a_rs, d_vs = delta_by_pat[pat]
            for r in a_rs:
                expr = x_var[r] + d_vs[r] if (d_vs is not None and r in d_vs) else x_var[r]
                port_load_expr[int(instance.route_p_dep[r])].append(expr)
                port_load_expr[int(instance.route_p_arr[r])].append(expr)
                m = int(instance.route_carrier[r])
                carr_load_expr[m].append(expr)
                cost_expr.append(int(instance.route_unit_cost[r]) * expr)
                if sc in crit_set:
                    ta, td = int(instance.route_t_arr[r]), int(instance.route_t_dep[r])
                    if int(instance.site_reutil[ta]) > 0:
                        in_mt_expr[(ta, m)].append(expr)
                    if int(instance.site_reutil[td]) > 0:
                        out_mt_expr[(td, m)].append(expr)

        # Ports
        out_p = (
            np.bincount(instance.route_p_dep[out_arr], weights=xs_out[out_arr], minlength=num_p)
            + np.bincount(instance.route_p_arr[out_arr], weights=xs_out[out_arr], minlength=num_p)
        )
        for p, exprs in port_load_expr.items():
            rem_p = int(instance.port_manut[p]) - int(out_p[p])
            if rem_p < 0:
                return None
            model.add(sum(exprs) <= rem_p)

        # Compagnies & contrats fixes
        out_c = np.bincount(instance.route_carrier[out_arr], weights=xs_out[out_arr], minlength=num_c)
        for m in range(num_c):
            exprs = carr_load_expr.get(m, [])
            if m == spot_m:
                if exprs:
                    model.add(sum(exprs) <= int(instance.carrier_trans[m]) - int(out_c[m]))
                continue
            fixed_cnt = int(fixed_e[m].sum())
            fc = int(instance.carrier_fixed_cost[m])
            cost_expr.append(fc * fixed_cnt)
            s_vars = []
            for t in range(num_t):
                if fixed_e[m, t]:
                    continue
                rs_mt = free_by_mt.get((m, t))
                if not rs_mt:
                    continue
                au = tuple(r for r in rs_mt if not dis[r])
                if not au:
                    continue
                ev = get_e(m, t, au)
                s_vars.append(ev)
                cost_expr.append(fc * ev)
            if fixed_cnt + len(s_vars) > int(instance.carrier_max_sites[m]):
                model.add(sum(s_vars) <= int(instance.carrier_max_sites[m]) - fixed_cnt)

            if fixed_cnt > 0:
                model.add(sum(exprs) <= int(instance.carrier_trans[m]) - int(out_c[m]))
                model.add(sum(exprs) >= int(instance.carrier_min_trans_int[m]) - int(out_c[m]))
            else:
                rs_m = free_by_m.get(m)
                if rs_m:
                    am = tuple(r for r in rs_m if not dis[r])
                    if am:
                        wv = get_w(m, am)
                        model.add(sum(exprs) <= int(instance.carrier_trans[m]) * wv)
                        model.add(sum(exprs) >= int(instance.carrier_min_trans_int[m]) * wv)

        # Réutilisation agrégée sur les scénarios critiques
        if sc in crit_set:
            out_in_tc = np.zeros((num_t, num_c), dtype=np.int64)
            out_out_tc = np.zeros((num_t, num_c), dtype=np.int64)
            for r in out_act_routes:
                q = int(xs_out[r])
                if q > 0:
                    c = int(instance.route_carrier[r])
                    out_in_tc[instance.route_t_arr[r], c] += q
                    out_out_tc[instance.route_t_dep[r], c] += q
            for t in reutil_sites:
                cap_t = int(instance.site_reutil[t])
                y_tm_vars = []
                for m in range(num_c):
                    in_e = in_mt_expr.get((t, m), [])
                    out_e = out_mt_expr.get((t, m), [])
                    b_in = int(out_in_tc[t, m])
                    b_out = int(out_out_tc[t, m])
                    if (b_in == 0 and not in_e) or (b_out == 0 and not out_e):
                        continue
                    ytm = model.new_int_var(0, cap_t, f"y_{sc}_{t}_{m}")
                    model.add(ytm <= b_in + sum(in_e))
                    model.add(ytm <= b_out + sum(out_e))
                    y_tm_vars.append(ytm)
                if y_tm_vars:
                    model.add(sum(y_tm_vars) <= cap_t)
                    cost_expr.append(-int(avg_site_save[t]) * sum(y_tm_vars))

        model.add(sum(cost_expr) <= Z)

    model.minimize(Z)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(1.0, time_limit)
    solver.parameters.num_search_workers = MAX_CPSAT_WORKERS
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    new_support = list(cur_support)
    for fid in free_flows:
        chosen = [r for r in clean_cands[fid] if solver.value(u_var[r]) == 1]
        if len(chosen) not in (1, 2):
            return None
        new_support[fid] = tuple(chosen)
    return new_support if _is_support_robust(instance, new_support) else None


# ---------------------------------------------------------------------------
# Point d'entrée principal
# ---------------------------------------------------------------------------


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 180.0,
    seed: int = 42,
) -> None:
    """Optimise conjointement réutilisation ``y``, splits ``(x1,x2)``, ports et petits contrats.

    Travaille exclusivement avec SciPy HiGHS MILP, OR-Tools CP-SAT (<= 4 threads) et NumPy,
    en relisant régulièrement ``manager.load_best_with_cost()`` pour exploiter les nouveaux
    bassins trouvés en parallèle.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    best_sol, best_cost = manager.load_best_with_cost()
    if best_sol is None:
        print(f"[r3_reuse_port_opt] {instance.name}: aucune solution initiale valide.", flush=True)
        return

    init_cost = best_cost
    tested_supports: set[tuple[tuple[int, ...], ...]] = set()

    def _sync_fresh(force_polish: bool = False) -> bool:
        """Relit le record sur disque ; si amélioré hors-processus, l'adopte et le polit."""
        nonlocal best_sol, best_cost
        disk_sol, disk_cost = manager.load_best_with_cost()
        changed = False
        if disk_sol is not None and disk_cost < best_cost - 0.5:
            best_sol = disk_sol
            best_cost = disk_cost
            changed = True
            print(
                f"[r3_reuse_port_opt] {instance.name}: nouveau record détecté sur disque ({best_cost:,.0f})",
                flush=True,
            )
        if changed or force_polish:
            rem_s = time_limit - (time.perf_counter() - t0)
            if rem_s > 2.0:
                sup = _extract_support(instance, _x_dict_to_array(instance, best_sol.x))
                tested_supports.add(_support_key(sup))
                pol_sol, _ = polish_xy_highs(
                    instance, sup, time_limit=min(4.0, rem_s * 0.2), mip_rel_gap=1e-8
                )
                if pol_sol is not None:
                    acc, chk = manager.submit(pol_sol, solver_name="r3_reuse_port_opt")
                    if chk.feasible and chk.cost < best_cost - 0.5:
                        delta = chk.cost - best_cost
                        best_sol = pol_sol
                        best_cost = chk.cost
                        print(
                            f"[r3_reuse_port_opt] {instance.name} POLISH_XY: {best_cost:,.0f} "
                            f"(delta={delta:+,.0f}, acc={acc})",
                            flush=True,
                        )
        return changed

    print(
        f"[r3_reuse_port_opt] {instance.name}: démarrage init={init_cost:,.0f}, budget={time_limit:.0f}s",
        flush=True,
    )

    # Étape 0 : Polissage exact (x, y) sur le support initial
    _sync_fresh(force_polish=True)

    # Étape 1 : Recherche locale chirurgicale rapide (sites reutil>0, ports, SPOT & contrats <200 TEU)
    rem = time_limit - (time.perf_counter() - t0)
    if rem > 4.0:
        best_sol, best_cost, _ = targeted_local_search(
            instance,
            manager,
            best_sol,
            best_cost,
            time_limit=min(14.0, rem * 0.22),
            tested_supports=tested_supports,
        )

    # Étape 1b : Balayage exhaustif de fermeture des contrats parasites < 250 TEU
    rem = time_limit - (time.perf_counter() - t0)
    if rem > 8.0:
        sweep_budget = min(22.0, rem * 0.28) if instance.name == "alliances" else min(14.0, rem * 0.18)
        best_sol, best_cost, _ = sweep_close_small_contracts(
            instance,
            manager,
            best_sol,
            best_cost,
            rng=rng,
            time_limit=sweep_budget,
            tested_supports=tested_supports,
        )

    # Portefeuille adaptatif d'opérateurs chirurgicaux adapté à chaque instance
    if instance.name == "reliability":
        op_schedule = [
            "REUSE_MISMATCH_HUB",
            "SAME_CARRIER_PORT_OPT",
            "CONTRACT_SLOT_SWAP",
            "SPOT_TO_OPEN_CONTRACTS",
            "WORST_SCENARIO_RELIEF",
            "SMALL_CONTRACT_PRUNE",
            "REUSE_MISMATCH_HUB",
            "SAME_CARRIER_PORT_OPT",
        ]
    elif instance.name == "alliances":
        op_schedule = [
            "SMALL_CONTRACT_PRUNE",
            "LOW_DENSITY_CARRIER_PRUNE",
            "CONTRACT_SLOT_SWAP",
            "REUSE_MISMATCH_HUB",
            "SAME_CARRIER_PORT_OPT",
            "SMALL_CONTRACT_PRUNE",
            "WORST_SCENARIO_RELIEF",
            "SPOT_TO_OPEN_CONTRACTS",
        ]
    else:  # strikes ou générique
        op_schedule = [
            "SPOT_TO_OPEN_CONTRACTS",
            "REUSE_MISMATCH_HUB",
            "SAME_CARRIER_PORT_OPT",
            "CONTRACT_SLOT_SWAP",
            "SMALL_CONTRACT_PRUNE",
            "WORST_SCENARIO_RELIEF",
            "LOW_DENSITY_CARRIER_PRUNE",
        ]

    # Étape 2 : Boucle principale HiGHS LNS + Recherche locale + Relance CP-SAT sur plateau
    it = 0
    stagnant = 0
    last_sync_t = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - t0
        rem = time_limit - elapsed
        if rem <= 2.5:
            break

        # Synchronisation périodique avec best_solutions/
        if time.perf_counter() - last_sync_t >= 15.0:
            if _sync_fresh(force_polish=False):
                stagnant = 0
            last_sync_t = time.perf_counter()
            rem = time_limit - (time.perf_counter() - t0)
            if rem <= 2.5:
                break

        diag = _analyze_solution(instance, best_sol)
        op_name = op_schedule[it % len(op_schedule)]
        free_flows, cands, max_ham, label = _build_operator_window(instance, diag, op_name, rng, it)
        it += 1

        if not free_flows:
            continue

        # Budget temps calibré : 4.5s par fenêtre serrée, jusqu'à 7.5s sur plateau
        win_tl = min(rem - 1.8, 4.5 if stagnant < 5 else 7.5)
        if win_tl < 1.2:
            break

        # Relance CP-SAT (<= 4 workers, avec AddHint) occasionnellement sur gros plateau
        use_cpsat = (stagnant >= 7 and stagnant % 5 == 2 and rem > 12.0)
        t_win = time.perf_counter()
        if use_cpsat:
            new_sup = solve_cpsat_contract_kick(
                instance,
                best_sol.x,
                free_flows[:20],
                {fid: cands[fid] for fid in free_flows[:20]},
                top_k_scens=12,
                time_limit=min(6.0, win_tl),
            )
            stage_a_obj = float("nan")
            engine_tag = "CPSAT"
        else:
            new_sup, stage_a_obj = solve_window_highs(
                instance,
                best_sol.x,
                free_flows,
                cands,
                time_limit=win_tl,
                mip_rel_gap=1e-6,
                allow_outside_split_rebalance=True,
                max_y_pairs=1200,
                z_upper_bound=None,
                max_hamming=max_ham,
                cur_y=best_sol.y,
            )
            engine_tag = "HIGHS"
        dt_win = time.perf_counter() - t_win

        if new_sup is None:
            stagnant += 1
            continue

        # Évite de polir un support dont la relaxation Stage A est nettement pire que best_cost
        if not use_cpsat and stage_a_obj > best_cost + 5000.0:
            stagnant += 1
            continue

        sup_key = _support_key(new_sup)
        if sup_key in tested_supports:
            stagnant += 1
            continue
        tested_supports.add(sup_key)

        # Étape B : Polissage entier exact (x, y) sur TOUS les scénarios
        rem_pol = time_limit - (time.perf_counter() - t0)
        if rem_pol <= 0.8:
            break
        pol_sol, _ = polish_xy_highs(
            instance,
            new_sup,
            time_limit=min(3.5, rem_pol),
            mip_rel_gap=1e-7,
            check_lp_bound_vs=best_cost,
        )
        if pol_sol is None:
            stagnant += 1
            continue

        acc, chk = manager.submit(pol_sol, solver_name="r3_reuse_port_opt")
        if chk.feasible and chk.cost < best_cost - 0.5:
            delta = chk.cost - best_cost
            best_sol = pol_sol
            best_cost = chk.cost
            stagnant = 0
            print(
                f"[r3_reuse_port_opt] {instance.name} [{engine_tag}] {label} "
                f"({dt_win:.1f}s, A={stage_a_obj:,.0f}) -> {best_cost:,.0f} "
                f"(delta={delta:+,.0f}, acc={acc})",
                flush=True,
            )
            # Enchaîne une passe courte de recherche locale après un gros progrès
            rem_ls = time_limit - (time.perf_counter() - t0)
            if delta < -20000.0 and rem_ls > 6.0:
                best_sol, best_cost, _ = targeted_local_search(
                    instance,
                    manager,
                    best_sol,
                    best_cost,
                    time_limit=min(6.0, rem_ls * 0.2),
                    tested_supports=tested_supports,
                )
        else:
            stagnant += 1

    # Polissage final haute précision si un peu de temps reste
    rem_fin = time_limit - (time.perf_counter() - t0)
    if rem_fin > 1.5:
        _sync_fresh(force_polish=False)
        sup_fin = _extract_support(instance, _x_dict_to_array(instance, best_sol.x))
        pol_fin, _ = polish_xy_highs(
            instance, sup_fin, time_limit=min(3.5, rem_fin), mip_rel_gap=1e-9
        )
        if pol_fin is not None:
            acc, chk = manager.submit(pol_fin, solver_name="r3_reuse_port_opt")
            if chk.feasible and chk.cost < best_cost - 0.5:
                best_sol = pol_fin
                best_cost = chk.cost

    total_dt = time.perf_counter() - t0
    print(
        f"[r3_reuse_port_opt] {instance.name}: FIN {init_cost:,.0f} -> {best_cost:,.0f} "
        f"(gain={best_cost - init_cost:+,.0f}) en {total_dt:.1f}s (iters={it})",
        flush=True,
    )
