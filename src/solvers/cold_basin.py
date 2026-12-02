"""Solveur Cold-Start Multi-Basin v2 (KIRO 2026) — 100 % orthogonal au polissage local.

Ne charge JAMAIS ``best_solutions/`` : casse le bassin courant en 4 étapes :
1. **X-Ray LP conditionnelle & scénarios critiques (`|Pi| > 0`)** :
   - Résout la relaxation LP différentielle sur les 4 407 routes et génère un portefeuille
     de combinaisons radicales de compagnies ``w[m]`` (ex. fermer A/C/D sur ``reliability``,
     ouvrir A et/ou C sur ``strikes``, fermer D ou C sur ``alliances``).
   - Pour chaque mix ``w[m]``, résout la LP conditionnelle et extrait les 8–12 scénarios
     actifs à multiplicateur dual ``|Pi| > 0``.
2. **Master semi-entier sur ``e0[m, t]`` (scénarios actifs LP + survie exacte tous scénarios)** :
   - Ne garde en binaires que les ~250 variables de contrats ``e0[m, t]`` (avec ``u, x``
     continus et perturbation aléatoire légère des coûts fixes selon ``seed``), garantissant
     des sous-graphes induits connectés ``E_m x E_m`` de taille ``<= max_sites[m]``.
3. **Matérialisation entière à froid sur ``E*``** :
   - Résout le sous-PLNE entier sur les routes compatibles avec ``E*`` (+ SPOT) sur tous
     les scénarios (``build_exact_diff_model``).
4. **Descente profonde dans le nouveau bassin (4 407 routes, ``w[m]`` verrouillé)** :
   - Enchaîne ``FREE_E0_m(213f)`` (réallocation complète des 48 sites d'une compagnie
     avec les 213 flux libres), destruction/réparation massive 55–65 % des flux
     (``FO_spot``, ``FO_ports``, ``FO_worst``, ``PURGE_TINY``) et ``FIXED_E0(213f)``.
   - Optimise ``y`` exactement en Min-Max (Gurobi) avant soumission via ``SolutionManager``.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import (
    _active_mt_set,
    _apply_mipstart,
    _critical_scenarios,
    _is_whole_carrier_instance,
    _spot_and_neighbor_flows,
    build_exact_diff_model,
)
from src.solvers.finisher import (
    _add_tight_e_links,
    _bottleneck_port_flows,
    _build_diff_mip,
    _worst_scenario_flows,
    solve_exact_reuse_gurobi,
)


def _generate_radical_mixes(
    instance: Instance, w_lp: dict[int, float], vol_lp: np.ndarray, seed: int
) -> list[tuple[str, dict[int, int]]]:
    """Construit un portefeuille ordonné de mixes ``w[m]`` radicaux guidés par la LP."""
    spot_m = instance.spot_carrier_id
    reg_m = [m for m in range(instance.num_carriers) if m != spot_m]
    name_to_id = {instance.data["carriers"][m]["name"]: m for m in reg_m}

    dead = {m for m in reg_m if w_lp.get(m, 0.0) < 0.05 and vol_lp[m] < 10.0}
    base_on = {m: (0 if m in dead else 1) for m in reg_m}

    mixes: list[tuple[str, dict[int, int]]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    def _add(label: str, vec: dict[int, int]) -> None:
        key = tuple(sorted(vec.items()))
        if key not in seen:
            seen.add(key)
            mixes.append((label, dict(vec)))

    # Mixes prioritaires alignés sur le diagnostic LP de chaque structure d'instance
    if instance.name == "reliability":
        # A (m=2) et C (m=8) marginaux, D (m=5) mort -> fermer A+C+D puis A+D puis C+D
        m_a, m_c = name_to_id.get("CARRIER_A"), name_to_id.get("CARRIER_C")
        if m_a is not None and m_c is not None:
            v1 = dict(base_on)
            v1[m_a] = 0
            v1[m_c] = 0
            _add("off_ACD", v1)
            v2 = dict(base_on)
            v2[m_a] = 0
            _add("off_AD", v2)
            v3 = dict(base_on)
            v3[m_c] = 0
            _add("off_CD", v3)
    elif instance.name == "strikes":
        # A (m=2) et C (m=8) actuellement OFF mais porteurs en LP -> forcer A+C ON, puis A ON, puis C ON
        m_a, m_c = name_to_id.get("CARRIER_A"), name_to_id.get("CARRIER_C")
        if m_a is not None and m_c is not None:
            v1 = dict(base_on)
            v1[m_a] = 1
            v1[m_c] = 1
            _add("on_AC", v1)
            v2 = dict(base_on)
            v2[m_a] = 1
            v2[m_c] = 0
            _add("on_A_off_C", v2)
            v3 = dict(base_on)
            v3[m_a] = 0
            v3[m_c] = 1
            _add("on_C_off_A", v3)
    elif instance.name == "alliances":
        # D (m=5) marginal (w_LP=0.92), C (m=8) sur-saturé -> fermer D, fermer C, puis cold all-ON
        m_d, m_c = name_to_id.get("CARRIER_D"), name_to_id.get("CARRIER_C")
        if m_d is not None:
            v1 = dict(base_on)
            v1[m_d] = 0
            _add("off_D", v1)
        if m_c is not None:
            v2 = dict(base_on)
            v2[m_c] = 0
            _add("off_C", v2)
        _add("all_on_fresh", base_on)

    # Repli générique pour toute autre instance
    frac_off = {m: (0 if (m in dead or w_lp.get(m, 0.0) < 0.99) else 1) for m in reg_m}
    _add("lp_frac_off", frac_off)
    _add("lp_all_alive", base_on)

    # Permute légèrement l'ordre si seed > 100 pour diversifier les runs multi-graines
    if seed % 3 == 1 and len(mixes) >= 2:
        mixes[0], mixes[1] = mixes[1], mixes[0]
    elif seed % 3 == 2 and len(mixes) >= 3:
        mixes[0], mixes[2] = mixes[2], mixes[0]
    return mixes


def _solve_conditional_lp(
    instance: Instance,
    w_vec: dict[int, int],
    threads: int,
) -> tuple[float, dict[tuple[int, int], float], dict[int, float], list[int]]:
    """Résout la LP conditionnelle rapide (~6–10 s, sans e_scen) et extrait les scénarios ``|Pi|>0``."""
    from gurobipy import GRB

    spot_m = instance.spot_carrier_id
    reuse_f = 0.78 if instance.name == "reliability" else (0.90 if instance.name == "strikes" else 0.98)
    allowed = {
        r
        for r in range(instance.num_routes)
        if int(instance.route_carrier[r]) == spot_m or w_vec.get(int(instance.route_carrier[r]), 0) == 1
    }
    mdl, h = _build_diff_mip(instance, allowed_routes=allowed, reuse_factor=reuse_f)
    try:
        for v in mdl.getVars():
            if v.VType != GRB.CONTINUOUS:
                v.VType = GRB.CONTINUOUS
        for m, wv in h["w_nom"].items():
            val = float(w_vec.get(m, 0))
            wv.LB = val
            wv.UB = val
        mdl.Params.OutputFlag = 0
        mdl.Params.Method = 2
        mdl.Params.Threads = threads
        mdl.optimize()
        if mdl.Status not in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
            return float("inf"), {}, {}, list(range(min(10, instance.num_scenarios)))

        obj = float(mdl.ObjVal)
        e0_lp = {k: float(v.X) for k, v in h["e0"].items()}
        u_lp = {r: float(h["u"][r].X) for r in h["routes"] if float(h["u"][r].X) > 1e-5}

        z_var = next(v for v in mdl.getVars() if v.Obj > 0.5)
        sc_info: list[tuple[float, float, int]] = []
        sc_id = 0
        for c in mdl.getConstrs():
            if c.Sense == ">" and mdl.getCoeff(c, z_var) > 0.5:
                sc_info.append((abs(float(c.Pi)), abs(float(c.Slack)), sc_id))
                sc_id += 1
        sc_info.sort(key=lambda item: (-item[0], item[1]))
        active_scs = [sid for pi, sl, sid in sc_info if pi > 1e-4 or sl < 250_000.0]
        if len(active_scs) < 8:
            active_scs = [sid for _, _, sid in sc_info[: min(8, len(sc_info))]]
        active_scs = active_scs[: min(11, len(active_scs))]
        return obj, e0_lp, u_lp, active_scs
    finally:
        mdl.dispose()


def _solve_critical_master_e0(
    instance: Instance,
    w_vec: dict[int, int],
    e0_lp: dict[tuple[int, int], float],
    u_lp: dict[int, float],
    active_scs: list[int],
    rng: np.random.Generator,
    time_limit: float,
    threads: int,
    seed: int,
) -> dict[int, set[int]]:
    """Résout le Master semi-entier sur ``e0[m, t]`` restreint aux scénarios critiques LP."""
    import gurobipy as gp
    from gurobipy import GRB

    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    # Support LP conditionnel + meilleure route par (flux, compagnie ouverte) + SPOT
    pruned: set[int] = set(u_lp.keys())
    for fid in range(instance.num_flows):
        rsp = int(instance.flow_spot_route[fid])
        if rsp >= 0:
            pruned.add(rsp)
        seen_m: set[int] = set()
        for r in sorted(
            (
                int(r)
                for r in instance.flow_routes[fid]
                if int(instance.route_carrier[r]) != spot_m
                and w_vec.get(int(instance.route_carrier[r]), 0) == 1
            ),
            key=lambda r: int(instance.route_unit_cost[r]),
        ):
            cm = int(instance.route_carrier[r])
            if cm not in seen_m:
                pruned.add(r)
                seen_m.add(cm)

    active_list = sorted(pruned)
    mdl = gp.Model(f"cold_master_{instance.name}")
    try:
        u: dict[int, Any] = {}
        x: dict[int, Any] = {}
        by_f: dict[int, list[int]] = defaultdict(list)
        for r in active_list:
            fid = int(instance.route_flow[r])
            by_f[fid].append(r)
            nf = int(instance.flow_n[fid])
            mx = max(0, nf - 1) if bool(np.any(dis[:, r])) else nf
            u[r] = mdl.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS)
            x[r] = mdl.addVar(lb=0.0, ub=float(mx), vtype=GRB.CONTINUOUS)
            if mx == 0:
                u[r].UB = 0.0
            else:
                mdl.addConstr(x[r] >= u[r])
                mdl.addConstr(x[r] <= mx * u[r])

        flow_scen_diff: dict[tuple[int, int], tuple[tuple[int, ...], dict[int, Any]]] = {}
        for fid, rs in by_f.items():
            nf = int(instance.flow_n[fid])
            if nf <= 0:
                continue
            mdl.addConstr(gp.quicksum(u[r] for r in rs) >= 1)
            mdl.addConstr(gp.quicksum(u[r] for r in rs) <= 2)
            mdl.addConstr(gp.quicksum(x[r] for r in rs) == nf)
            # Survie exacte pour TOUS les scénarios
            seen_surv: set[tuple[int, ...]] = set()
            for sc in range(instance.num_scenarios):
                failed = tuple(r for r in rs if dis[sc, r])
                if failed and failed not in seen_surv:
                    seen_surv.add(failed)
                    fset = set(failed)
                    surv = [r for r in rs if r not in fset]
                    mdl.addConstr(gp.quicksum(u[r] for r in surv) >= 1)
            # Reroutage exact uniquement pour les scénarios critiques
            pat_cache: dict[tuple[int, ...], tuple[tuple[int, ...], dict[int, Any]]] = {}
            max_d = float(max(0, nf - 1))
            for sc in active_scs:
                failed = tuple(r for r in rs if dis[sc, r])
                if not failed:
                    continue
                cached = pat_cache.get(failed)
                if cached is None:
                    fset = set(failed)
                    surv = [r for r in rs if r not in fset]
                    d_map: dict[int, Any] = {}
                    for r in surv:
                        dv = mdl.addVar(lb=0.0, ub=max_d, vtype=GRB.CONTINUOUS)
                        mdl.addConstr(x[r] + dv <= nf * u[r])
                        d_map[r] = dv
                    mdl.addConstr(gp.quicksum(d_map.values()) == gp.quicksum(x[r] for r in failed))
                    cached = (failed, d_map)
                    pat_cache[failed] = cached
                flow_scen_diff[(fid, sc)] = cached

        c_nom = mdl.addVar(lb=0.0)
        mdl.addConstr(c_nom == gp.quicksum(int(instance.route_unit_cost[r]) * x[r] for r in active_list))

        p_nom_t: dict[int, list[Any]] = defaultdict(list)
        m_nom_t: dict[int, list[Any]] = defaultdict(list)
        r_by_mt: dict[tuple[int, int], list[int]] = defaultdict(list)
        r_by_m: dict[int, list[int]] = defaultdict(list)
        for r in active_list:
            p_nom_t[int(instance.route_p_dep[r])].append(x[r])
            p_nom_t[int(instance.route_p_arr[r])].append(x[r])
            m = int(instance.route_carrier[r])
            m_nom_t[m].append(x[r])
            r_by_m[m].append(r)
            if m != spot_m:
                td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
                r_by_mt[(m, td)].append(r)
                if ta != td:
                    r_by_mt[(m, ta)].append(r)

        p_nom = {}
        for p, ts in p_nom_t.items():
            v = mdl.addVar(lb=0.0, ub=float(instance.port_manut[p]))
            mdl.addConstr(v == gp.quicksum(ts))
            p_nom[p] = v
        m_nom = {}
        for m, ts in m_nom_t.items():
            v = mdl.addVar(lb=0.0, ub=float(instance.carrier_trans[m]))
            mdl.addConstr(v == gp.quicksum(ts))
            m_nom[m] = v

        e0: dict[tuple[int, int], Any] = {}
        mt_dead: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for (m, t), rl in r_by_mt.items():
            rt = tuple(rl)
            ev = mdl.addVar(vtype=GRB.BINARY)
            _add_tight_e_links(mdl, u, ev, rt, instance, dis)
            vl = e0_lp.get((m, t), 0.0)
            ev.VarHintVal = 1.0 if vl > 0.35 else 0.0
            ev.VarHintPri = 1
            e0[(m, t)] = ev
            for sc in active_scs:
                if all(dis[sc, r] for r in rt):
                    mt_dead[sc].append((m, t))

        fix_terms = []
        for m, val in w_vec.items():
            if val == 0 or m not in m_nom:
                continue
            mdl.addConstr(m_nom[m] >= int(instance.carrier_min_trans_int[m]))
            es = [e0[(m, t)] for t in range(instance.num_sites) if (m, t) in e0]
            if es:
                mdl.addConstr(gp.quicksum(es) <= int(instance.carrier_max_sites[m]))
                fc = float(instance.carrier_fixed_cost[m])
                # Perturbation légère +/-5 % pour diversifier les graphes entre graines
                for ev in es:
                    fix_terms.append(fc * float(rng.uniform(0.95, 1.05)) * ev)
        fix_nom = mdl.addVar(lb=0.0)
        mdl.addConstr(fix_nom == gp.quicksum(fix_terms))

        reuse_t = []
        for t in range(instance.num_sites):
            cap_t = int(instance.site_reutil[t])
            if cap_t <= 0:
                continue
            sk = []
            for m in range(instance.num_carriers):
                ap: dict[int, list[int]] = defaultdict(list)
                dp: dict[int, list[int]] = defaultdict(list)
                for r in r_by_m[m]:
                    if int(instance.route_t_arr[r]) == t:
                        ap[int(instance.route_p_arr[r])].append(r)
                    if int(instance.route_t_dep[r]) == t:
                        dp[int(instance.route_p_dep[r])].append(r)
                if not ap or not dp:
                    continue
                k = mdl.addVar(lb=0.0, ub=float(cap_t))
                sk.append(k)
                qas, qds = [], []
                for p, rl in ap.items():
                    v = mdl.addVar(lb=0.0, ub=float(cap_t))
                    mdl.addConstr(v <= gp.quicksum(x[r] for r in rl))
                    qas.append(v)
                    reuse_t.append(int(instance.truck_cost[t, p]) * v)
                for p, rl in dp.items():
                    v = mdl.addVar(lb=0.0, ub=float(cap_t))
                    mdl.addConstr(v <= gp.quicksum(x[r] for r in rl))
                    qds.append(v)
                    reuse_t.append(int(instance.truck_cost[t, p]) * v)
                mdl.addConstr(gp.quicksum(qas) == k)
                mdl.addConstr(gp.quicksum(qds) == k)
            if sk:
                mdl.addConstr(gp.quicksum(sk) <= cap_t)
        reuse_nom = mdl.addVar(lb=0.0)
        mdl.addConstr(reuse_nom == gp.quicksum(reuse_t))

        reuse_f = 0.78 if instance.name == "reliability" else (0.90 if instance.name == "strikes" else 0.98)
        z = mdl.addVar(lb=0.0)
        mdl.setObjective(z, GRB.MINIMIZE)

        for sc in active_scs:
            p_d: dict[int, list[Any]] = defaultdict(list)
            m_d: dict[int, list[Any]] = defaultdict(list)
            c_d: list[Any] = []
            for fid in by_f:
                entry = flow_scen_diff.get((fid, sc))
                if entry is None:
                    continue
                failed, d_map = entry
                for r in failed:
                    p_d[int(instance.route_p_dep[r])].append(-x[r])
                    p_d[int(instance.route_p_arr[r])].append(-x[r])
                    m_d[int(instance.route_carrier[r])].append(-x[r])
                    c_d.append(-int(instance.route_unit_cost[r]) * x[r])
                for r, dv in d_map.items():
                    p_d[int(instance.route_p_dep[r])].append(dv)
                    p_d[int(instance.route_p_arr[r])].append(dv)
                    m_d[int(instance.route_carrier[r])].append(dv)
                    c_d.append(int(instance.route_unit_cost[r]) * dv)
            for p, ts in p_d.items():
                mdl.addConstr(p_nom[p] + gp.quicksum(ts) <= int(instance.port_manut[p]))
            for m, ts in m_d.items():
                if m == spot_m:
                    mdl.addConstr(m_nom[m] + gp.quicksum(ts) <= int(instance.carrier_trans[m]))
                else:
                    load_s = m_nom[m] + gp.quicksum(ts)
                    surv_m = [r for r in r_by_m[m] if not dis[sc, r]]
                    if surv_m:
                        mdl.addConstr(load_s <= int(instance.carrier_trans[m]))
                        # Seulement si la compagnie ne tombe pas entièrement dans ce scénario
                        if len(surv_m) == len(r_by_m[m]):
                            mdl.addConstr(load_s >= int(instance.carrier_min_trans_int[m]))
            dead_fix = [
                -int(instance.carrier_fixed_cost[m]) * e0[(m, t)]
                for (m, t) in mt_dead[sc]
                if int(instance.carrier_fixed_cost[m]) > 0
            ]
            mdl.addConstr(
                z >= c_nom + gp.quicksum(c_d) + fix_nom + gp.quicksum(dead_fix) - reuse_f * reuse_nom
            )

        mdl.Params.OutputFlag = 0
        mdl.Params.MIPFocus = 1
        mdl.Params.Heuristics = 0.55
        mdl.Params.Threads = threads
        mdl.Params.Seed = int(seed)
        mdl.Params.TimeLimit = max(8.0, time_limit)
        mdl.optimize()

        contracts: dict[int, set[int]] = {m: set() for m, val in w_vec.items() if val == 1}
        if mdl.SolCount > 0:
            for (m, t), ev in e0.items():
                if float(ev.X) > 0.5:
                    contracts[m].add(t)
        else:
            # Secours : top max_sites par e0_lp
            for m, val in w_vec.items():
                if val == 1:
                    ranked = sorted(
                        ((e0_lp.get((m, t), 0.0), t) for t in range(instance.num_sites) if (m, t) in e0_lp),
                        reverse=True,
                    )
                    contracts[m] = {t for _, t in ranked[: int(instance.carrier_max_sites[m])]}
        return contracts
    finally:
        mdl.dispose()


def _routes_for_contracts(
    instance: Instance, w_vec: dict[int, int], contracts: dict[int, set[int]]
) -> set[int]:
    """Renvoie toutes les routes supportées par ``contracts`` (+ SPOT)."""
    spot_m = instance.spot_carrier_id
    allowed: set[int] = set()
    for r in range(instance.num_routes):
        m = int(instance.route_carrier[r])
        if m == spot_m:
            allowed.add(r)
            continue
        if w_vec.get(m, 0) == 1:
            sites_m = contracts.get(m)
            if sites_m and int(instance.route_t_dep[r]) in sites_m and int(instance.route_t_arr[r]) in sites_m:
                allowed.add(r)
    return allowed


def _materialize_cold_basin(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    w_vec: dict[int, int],
    contracts: dict[int, set[int]],
    active_scs: list[int],
    time_limit: float,
    threads: int,
    seed: int,
) -> tuple[dict[int, int] | None, float]:
    """Résout le sous-PLNE entier sur ``E*`` (tous les scénarios) à froid."""
    del active_scs
    reuse_f = 0.78 if instance.name == "reliability" else (0.90 if instance.name == "strikes" else 0.98)
    sub_routes = _routes_for_contracts(instance, w_vec, contracts)
    mdl, h = _build_diff_mip(instance, allowed_routes=sub_routes, reuse_factor=reuse_f)
    try:
        for m, wv in h["w_nom"].items():
            val = float(w_vec.get(m, 0))
            wv.LB = val
            wv.UB = val
        mdl.Params.OutputFlag = 0
        mdl.Params.Method = 2
        mdl.Params.MIPFocus = 1
        mdl.Params.Heuristics = 0.50
        mdl.Params.NoRelHeurTime = min(8.0, time_limit * 0.30)
        mdl.Params.Threads = threads
        mdl.Params.Seed = int(seed)
        mdl.Params.TimeLimit = max(8.0, time_limit)
        mdl.optimize()
        if mdl.SolCount <= 0:
            return None, float("inf")
        xm = {r: int(round(float(h["x"][r].X))) for r in h["routes"] if float(h["x"][r].X) > 0.5}
        ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.2)
        sol = Solution(x=xm, y=ym)
        chk = manager.adapter.check_solution(instance, sol)
        if chk.feasible:
            manager.submit(sol, solver_name="cold_basin")
            return xm, float(chk.cost)
        return None, float("inf")
    finally:
        mdl.dispose()


def _save_basin_snapshot(
    instance: Instance, x_map: dict[int, int], y_map: dict[tuple[int, int], int], cost: float, label: str
) -> None:
    """Sauvegarde le meilleur snapshot du bassin dans ``runs/cold_basins/``."""
    out_dir = Path("runs") / "cold_basins"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)
    out_path = out_dir / f"cold_{instance.name}_{safe}_{int(round(cost))}.json"
    payload = {
        "x": [{"route": int(r), "n": int(q)} for r, q in sorted(x_map.items()) if q > 0],
        "y": [{"from": int(r1), "to": int(r2), "n": int(q)} for (r1, r2), q in sorted(y_map.items()) if q > 0],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _deep_descent_in_basin(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    w_vec: dict[int, int],
    seed_x: dict[int, int],
    seed_cost: float,
    rng: np.random.Generator,
    budget_sec: float,
    threads: int,
    seed: int,
    label: str,
) -> tuple[dict[int, int], float]:
    """Creuse en profondeur le nouveau bassin sur les 4 407 routes complètes (``w_vec`` verrouillé)."""
    whole_c = _is_whole_carrier_instance(instance)
    reuse_scens = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, seed_x, top_k=14)
    )
    mdl, h = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=reuse_scens
    )
    try:
        routes_b = h["routes"]
        u_b, x_b, e0_b, w_b = h["u"], h["x"], h["e0"], h["w_nom"]
        x_list = [x_b[r] for r in routes_b]
        orig_u = {r: (u_b[r].LB, u_b[r].UB) for r in routes_b}
        orig_x = {r: (x_b[r].LB, x_b[r].UB) for r in routes_b}
        spot_m = instance.spot_carrier_id

        mdl.Params.OutputFlag = 0
        mdl.Params.Method = 2
        mdl.Params.MIPFocus = 1
        mdl.Params.Heuristics = 0.40
        mdl.Params.StartNodeLimit = 0
        mdl.Params.Threads = threads
        mdl.Params.Seed = int(seed)

        # Ordre des compagnies prioritaires pour FREE_E0_m(213f) selon l'instance
        open_m = [m for m, val in w_vec.items() if val == 1 and m != spot_m]
        open_m.sort(key=lambda m: int(instance.carrier_trans[m]), reverse=True)

        cur_x, cur_c = dict(seed_x), float(seed_cost)
        t0 = time.perf_counter()

        def _run_step(
            step_name: str,
            free_flows: set[int],
            fix_e0_except_m: set[int] | None,
            ban_mt: set[tuple[int, int]] | None,
            lock_w: bool,
            tl: float,
        ) -> bool:
            nonlocal cur_x, cur_c
            rem = budget_sec - (time.perf_counter() - t0)
            if rem <= 4.0:
                return False
            act_mt = _active_mt_set(instance, cur_x)

            for m, wv in w_b.items():
                if lock_w:
                    val = float(w_vec.get(m, 0))
                    wv.LB, wv.UB = val, val
                else:
                    wv.LB, wv.UB = 0.0, 1.0

            for (m, t), ev in e0_b.items():
                if lock_w and w_vec.get(m, 0) == 0:
                    ev.LB, ev.UB = 0.0, 0.0
                elif ban_mt and (m, t) in ban_mt:
                    ev.LB, ev.UB = 0.0, 0.0
                elif fix_e0_except_m is not None:
                    if m in fix_e0_except_m:
                        ev.LB, ev.UB = 0.0, 1.0
                    else:
                        ub_v = 1.0 if (m, t) in act_mt else 0.0
                        ev.LB, ev.UB = 0.0, ub_v
                else:
                    ev.LB, ev.UB = 0.0, 1.0

            for r in routes_b:
                fid = int(instance.route_flow[r])
                qty = int(cur_x.get(r, 0))
                if fid in free_flows:
                    u_b[r].LB, u_b[r].UB = orig_u[r]
                    x_b[r].LB, x_b[r].UB = orig_x[r]
                else:
                    uv = 1.0 if qty > 0 else 0.0
                    u_b[r].LB, u_b[r].UB = uv, uv
                    x_b[r].LB, x_b[r].UB = float(qty), float(qty)

            _apply_mipstart(h, cur_x)
            mdl.Params.TimeLimit = min(tl, rem)
            mdl.optimize()
            if mdl.SolCount <= 0:
                return False
            xm = {routes_b[i]: int(round(float(v.X))) for i, v in enumerate(x_list) if float(v.X) > 0.5}
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.2)
            sol = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, sol)
            if chk.feasible and chk.cost < cur_c - 1.0:
                gain = cur_c - chk.cost
                cur_x, cur_c = xm, float(chk.cost)
                accepted, _ = manager.submit(sol, solver_name="cold_basin")
                flag = " *** RECORD GLOBAL ***" if accepted else ""
                print(
                    f"[cold_basin:{instance.name}] {label} | {step_name:18s} -> {cur_c:,.0f} (-{gain:,.0f}){flag}",
                    flush=True,
                )
                return True
            return False

        all_flows = set(range(instance.num_flows))
        # Boucle multi-cycles d'intensification profonde dans CE nouveau bassin
        cycle = 0
        while budget_sec - (time.perf_counter() - t0) > 15.0:
            cycle_start_c = cur_c
            win = 115 if cycle == 0 else 125
            lock_w = cycle < 2  # Garde le mix radical verrouillé sur les 2 premiers cycles

            # 1. FO_spot + FIXED_E0(213f)
            _run_step(f"c{cycle}:FO_spot({win})", set(_spot_and_neighbor_flows(instance, cur_x, win)), None, None, lock_w, 22.0)
            _run_step(f"c{cycle}:FIXED_E0", all_flows, set(), None, lock_w, 20.0)

            # 2. FREE_E0_m(213f) sur les compagnies ouvertes (par volume décroissant)
            for m in open_m:
                if budget_sec - (time.perf_counter() - t0) <= 15.0:
                    break
                cname = instance.data["carriers"][m]["name"]
                _run_step(f"c{cycle}:FREE_{cname}", all_flows, {m}, None, lock_w, 20.0)

            # 3. FO_ports + FO_worst + PURGE_TINY(<200 TEU) + FIXED_E0
            _run_step(f"c{cycle}:FO_ports({win})", set(_bottleneck_port_flows(instance, cur_x)[:win]), None, None, lock_w, 22.0)
            _run_step(f"c{cycle}:FO_worst({win})", set(_worst_scenario_flows(instance, cur_x)[:win]), None, None, lock_w, 22.0)

            vol_mt: dict[tuple[int, int], int] = defaultdict(int)
            for r, q in cur_x.items():
                m = int(instance.route_carrier[r])
                if m != spot_m and q > 0:
                    vol_mt[(m, int(instance.route_t_dep[r]))] += q
                    if int(instance.route_t_arr[r]) != int(instance.route_t_dep[r]):
                        vol_mt[(m, int(instance.route_t_arr[r]))] += q
            tiny_mt = sorted((v, k) for k, v in vol_mt.items() if 0 < v < 220)
            if tiny_mt and budget_sec - (time.perf_counter() - t0) > 15.0:
                ban = {k for _, k in tiny_mt[:6]}
                f_tiny = {
                    int(instance.route_flow[r])
                    for r in cur_x
                    if (int(instance.route_carrier[r]), int(instance.route_t_dep[r])) in ban
                    or (int(instance.route_carrier[r]), int(instance.route_t_arr[r])) in ban
                }
                free_p = set(_spot_and_neighbor_flows(instance, cur_x, win)) | f_tiny
                _run_step(f"c{cycle}:PURGE_TINY", free_p, None, ban, lock_w, 20.0)

            _run_step(f"c{cycle}:FIXED_E0_end", all_flows, set(), None, lock_w, 22.0)
            cycle += 1
            if cycle >= 2 and (cycle_start_c - cur_c) < 10_000.0:
                break

        return cur_x, cur_c
    finally:
        mdl.dispose()


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
) -> None:
    """Explore à froid des bassins radicaux ``(w, e0)`` et creuse les meilleurs sur 4 407 routes."""
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 5  # Cohabite proprement avec d'autres agents en parallèle sur 10 cœurs

    # Démarre un unique environnement WLS par défaut pour tout le run
    env_guard = gp.Env(empty=True)
    env_guard.setParam("OutputFlag", 0)
    env_guard.start()

    try:
        # 1. X-Ray LP global rapide (~8–15 s, sans e_scen) pour détecter les compagnies mortes/marginales
        reuse_f = 0.78 if instance.name == "reliability" else (0.90 if instance.name == "strikes" else 0.98)
        m_lp, h_lp = _build_diff_mip(
            instance, allowed_routes=set(range(instance.num_routes)), reuse_factor=reuse_f
        )
        for v in m_lp.getVars():
            if v.VType != GRB.CONTINUOUS:
                v.VType = GRB.CONTINUOUS
        m_lp.Params.OutputFlag = 0
        m_lp.Params.Method = 2
        m_lp.Params.Crossover = 0
        m_lp.Params.Threads = threads
        m_lp.optimize()

        w_lp = {m: float(v.X) for m, v in h_lp["w_nom"].items()}
        vol_lp = np.zeros(instance.num_carriers, dtype=np.float64)
        for r in h_lp["routes"]:
            vol_lp[int(instance.route_carrier[r])] += float(h_lp["x"][r].X)
        lp_global = float(m_lp.ObjVal)
        m_lp.dispose()
        print(
            f"[cold_basin:{instance.name}] LP globale froide = {lp_global:,.0f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        mixes = _generate_radical_mixes(instance, w_lp, vol_lp, seed=seed)
        # Concentre tout le budget sur 1 bassin radical en profondeur (utiliser seed=42/43/44 pour changer de mix)
        max_mixes = 1 if time_limit <= 400.0 else 2

        for m_idx, (label, w_vec) in enumerate(mixes[:max_mixes]):
            rem_total = deadline - time.perf_counter()
            if rem_total < 45.0:
                break
            mix_budget = rem_total / max(1, min(max_mixes, len(mixes)) - m_idx)
            off_names = [
                instance.data["carriers"][m]["name"]
                for m, val in sorted(w_vec.items())
                if val == 0
            ]
            print(
                f"\n[cold_basin:{instance.name}] === Bassin #{m_idx+1}: '{label}' (OFF={off_names}, budget={mix_budget:.0f}s) ===",
                flush=True,
            )

            # A. LP conditionnelle -> scénarios actifs |Pi| > 0
            t_m = time.perf_counter()
            lp_obj, e0_lp, u_lp, active_scs = _solve_conditional_lp(
                instance, w_vec, threads=threads
            )
            if not np.isfinite(lp_obj):
                print(f"[cold_basin:{instance.name}] Mix '{label}' infaisable en LP.", flush=True)
                continue
            print(
                f"[cold_basin:{instance.name}] '{label}' LP_cond={lp_obj:,.0f} ({len(active_scs)} sc critiques, {time.perf_counter()-t_m:.1f}s)",
                flush=True,
            )

            # B. Master semi-entier sur e0 (scénarios critiques)
            contracts = _solve_critical_master_e0(
                instance,
                w_vec,
                e0_lp,
                u_lp,
                active_scs,
                rng=rng,
                time_limit=min(22.0, mix_budget * 0.16),
                threads=threads,
                seed=seed + 31 * m_idx,
            )

            # C. Matérialisation entière à froid sur E*
            xm, cold_cost = _materialize_cold_basin(
                instance,
                manager,
                w_vec,
                contracts,
                active_scs,
                time_limit=min(28.0, mix_budget * 0.22),
                threads=threads,
                seed=seed + 71 * m_idx,
            )
            if xm is None or not np.isfinite(cold_cost):
                print(f"[cold_basin:{instance.name}] '{label}' matérialisation échouée.", flush=True)
                continue
            print(
                f"[cold_basin:{instance.name}] '{label}' cold-start matérialisé = {cold_cost:,.0f}",
                flush=True,
            )

            # D. Descente profonde dans ce nouveau bassin sur les 4 407 routes
            rem_mix = max(25.0, mix_budget - (time.perf_counter() - t_m))
            rem_mix = min(rem_mix, deadline - time.perf_counter() - 2.0)
            if rem_mix > 20.0:
                best_x, best_c = _deep_descent_in_basin(
                    instance,
                    manager,
                    w_vec,
                    seed_x=xm,
                    seed_cost=cold_cost,
                    rng=rng,
                    budget_sec=rem_mix,
                    threads=threads,
                    seed=seed + 131 * m_idx,
                    label=label,
                )
                ym_snap = solve_exact_reuse_gurobi(instance, best_x, time_limit=1.5)
                _save_basin_snapshot(instance, best_x, ym_snap, best_c, label)
                print(
                    f"[cold_basin:{instance.name}] Fin bassin '{label}' : {cold_cost:,.0f} -> {best_c:,.0f}",
                    flush=True,
                )
    finally:
        env_guard.dispose()
