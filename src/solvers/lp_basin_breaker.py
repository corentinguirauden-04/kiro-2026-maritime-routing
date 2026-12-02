"""LP-Guided Contract-Graph Basin-Breaker (Gurobi) pour KIRO 2026.

Conçu pour sortir des minima locaux et sauter directement dans le bassin du LP optimal :
1. Résout la relaxation ``Diff-LP`` rapide sur les 4 407 routes (~14–22 s, Barrier) ;
2. Extrait le squelette de contrats ``e0_lp[m, t]`` : pour chaque compagnie ``m``, ne
   conserve que les ``max_sites[m] + margin`` sites les mieux classés par ``e0_lp``
   (avec perturbation légère pilotée par ``seed``), éliminant > 70 % des routes ;
3. Résout le PLNE différentiel global **sans warm-start de l'ancien bassin** sur ce
   sous-graphe compact (~900–1 200 routes, ``NoRelHeurTime``, ``VarHint``, ``MIPFocus=1``) ;
4. Polit immédiatement le nouveau bassin trouvé via ``FIXED_E0(213f)`` + ``FO_spot`` +
   ``FO_ports`` + ``FREE_E0_m`` sur les 4 407 routes complètes.
"""

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import (
    _active_mt_set,
    _apply_mipstart,
    _critical_scenarios,
    _evaluate_and_submit,
    _is_whole_carrier_instance,
    _spot_and_neighbor_flows,
    build_exact_diff_model,
)
from src.solvers.finisher import _bottleneck_port_flows, _worst_scenario_flows


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
) -> None:
    """Exécute le Basin-Breaker guidé par le graphe de contrats LP + polissage."""
    from gurobipy import GRB

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    _cur_sol, cur_cost = manager.load_best_with_cost()
    spot_m = instance.spot_carrier_id
    threads = 14
    whole_c = _is_whole_carrier_instance(instance)

    # =========================================================================
    # ÉTAPE 1 : X-Ray Diff-LP rapide (reuse_nom, 4 407 routes, ~14-22 s)
    # =========================================================================
    t_lp = time.perf_counter()
    m_lp, h_lp = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=set()
    )
    for v in m_lp.getVars():
        if v.VType != GRB.CONTINUOUS:
            v.VType = GRB.CONTINUOUS
    m_lp.Params.OutputFlag = 0
    m_lp.Params.Method = 2
    m_lp.Params.Crossover = 0
    m_lp.Params.Threads = threads
    m_lp.optimize()

    lp_obj = float(m_lp.ObjVal) if m_lp.SolCount > 0 else 0.0
    e0_lp = {k: float(v.X) for k, v in h_lp["e0"].items()}
    w_lp = {m: float(v.X) for m, v in h_lp["w_nom"].items()}
    u_lp = {r: float(h_lp["u"][r].X) for r in h_lp["routes"]}
    vol_lp = np.zeros(instance.num_carriers)
    for r in h_lp["routes"]:
        vol_lp[int(instance.route_carrier[r])] += float(h_lp["x"][r].X)
    m_lp.dispose()

    # =========================================================================
    # ÉTAPE 2 : Squelette de contrats e0 guidé par le LP (élagage massif > 70 %)
    # =========================================================================
    margin = 3 if (seed % 2 == 0) else 5
    kept_mt: set[tuple[int, int]] = set()
    by_m: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for (m, t), val in e0_lp.items():
        # Légère perturbation stochastique pour diversifier entre graines
        noise = float(rng.uniform(0.92, 1.08))
        by_m[m].append((val * noise, t))

    for m, lst in by_m.items():
        if vol_lp[m] < 50.0 and w_lp.get(m, 0.0) < 0.25:
            continue
        lst.sort(reverse=True)
        limit = int(instance.carrier_max_sites[m]) + margin
        for sc_val, t in lst[:limit]:
            if sc_val > 0.02:
                kept_mt.add((m, t))

    # Routes compatibles avec kept_mt + toutes les routes SPOT + top support LP
    pruned_routes: set[int] = set()
    for fid in range(instance.num_flows):
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            pruned_routes.add(r_sp)
    for r in range(instance.num_routes):
        m = int(instance.route_carrier[r])
        if m == spot_m:
            pruned_routes.add(r)
            continue
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        if (m, td) in kept_mt and (m, ta) in kept_mt:
            # Conserve les routes portées par le LP ou les 2 moins chères par (fid, m)
            if u_lp.get(r, 0.0) > 1e-4:
                pruned_routes.add(r)

    # Complète avec la meilleure route par (flux, carrier) dans kept_mt pour garantir la faisabilité
    for fid in range(instance.num_flows):
        seen_m: set[int] = set()
        for r in sorted(
            (int(r) for r in instance.flow_routes[fid]),
            key=lambda r: int(instance.route_unit_cost[r]),
        ):
            m = int(instance.route_carrier[r])
            if m == spot_m:
                continue
            td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
            if (m, td) in kept_mt and (m, ta) in kept_mt and m not in seen_m:
                pruned_routes.add(r)
                seen_m.add(m)

    print(
        f"[lp_basin] {instance.name}: LP={lp_obj:,.0f} ({time.perf_counter()-t_lp:.1f}s) | "
        f"kept_mt={len(kept_mt)} | pruned_routes={len(pruned_routes)}/{instance.num_routes} | cur={cur_cost:,.0f}",
        flush=True,
    )

    # =========================================================================
    # ÉTAPE 3 : PLNE Global SANS warm-start sur le sous-graphe LP
    # =========================================================================
    rem = time_limit - (time.perf_counter() - t0)
    mip_budget = max(45.0, min(rem * 0.62, 160.0))
    reuse_sc = set(range(instance.num_scenarios)) if whole_c else set()
    m_mip, h = build_exact_diff_model(
        instance, allowed_routes=pruned_routes, exact_reuse_scens=reuse_sc
    )

    for m_id, wv in h["w_nom"].items():
        wv.BranchPriority = 100
        if w_lp.get(m_id, 0.0) > 0.90:
            wv.VarHintVal, wv.VarHintPri = 1.0, 2
        elif w_lp.get(m_id, 0.0) < 0.20:
            wv.VarHintVal, wv.VarHintPri = 0.0, 2

    for (m_id, t_id), ev in h["e0"].items():
        ev.BranchPriority = 50
        vl = e0_lp.get((m_id, t_id), 0.0)
        if vl > 0.65:
            ev.VarHintVal, ev.VarHintPri = 1.0, 2
        elif vl < 0.10:
            ev.VarHintVal, ev.VarHintPri = 0.0, 1

    m_mip.Params.OutputFlag = 0
    m_mip.Params.Method = 2
    m_mip.Params.MIPFocus = 1
    m_mip.Params.Heuristics = 0.6
    m_mip.Params.NoRelHeurTime = min(40.0, mip_budget * 0.35)
    m_mip.Params.RINS = 10
    m_mip.Params.Cuts = 1
    m_mip.Params.Seed = int(seed)
    m_mip.Params.Threads = threads
    m_mip.Params.TimeLimit = mip_budget

    rlist = h["routes"]
    x_list = [h["x"][r] for r in rlist]
    best_basin: list[Any] = [None, float("inf")]

    def _cb(cbm: Any, where: int) -> None:
        if where == GRB.Callback.MIPSOL:
            obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
            if obj < min(best_basin[1], cur_cost * 1.04) + 1_000_000.0:
                vals = cbm.cbGetSolution(x_list)
                xm = {
                    rlist[i]: int(round(v)) for i, v in enumerate(vals) if v > 0.5
                }
                ok, c_val = _evaluate_and_submit(
                    instance, manager, xm, solver_name="lp_basin_breaker", reuse_tl=0.8
                )
                if ok and c_val < best_basin[1]:
                    best_basin[0], best_basin[1] = xm, c_val
                    print(
                        f"  [lp_basin CB] {instance.name}: basin={c_val:,.0f} "
                        f"(mip_obj={obj:,.0f}, cur={cur_cost:,.0f}, t={time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )

    m_mip.optimize(_cb)
    if m_mip.SolCount > 0:
        xm = {
            rlist[i]: int(round(float(v.X)))
            for i, v in enumerate(x_list)
            if float(v.X) > 0.5
        }
        ok, c_val = _evaluate_and_submit(
            instance, manager, xm, solver_name="lp_basin_breaker", reuse_tl=1.5
        )
        if ok and c_val < best_basin[1]:
            best_basin[0], best_basin[1] = xm, c_val
    print(
        f"[lp_basin] {instance.name}: Global MIP done "
        f"(basin={best_basin[1]:,.0f}, bound={m_mip.ObjBound:,.0f}, t={time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    m_mip.dispose()

    # =========================================================================
    # ÉTAPE 4 : Polissage rapide du nouveau bassin sur les 4 407 routes complètes
    # =========================================================================
    if best_basin[0] is None or best_basin[1] > cur_cost * 1.035:
        return
    if time_limit - (time.perf_counter() - t0) <= 15.0:
        return

    seed_x, seed_c = dict(best_basin[0]), float(best_basin[1])
    reuse_p = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, seed_x, top_k=14)
    )
    model, hf = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=reuse_p
    )
    u_f, x_f, e0, routes_f = hf["u"], hf["x"], hf["e0"], hf["routes"]
    x_f_list = [x_f[r] for r in routes_f]
    orig_u = {r: (u_f[r].LB, u_f[r].UB) for r in routes_f}
    orig_x = {r: (x_f[r].LB, x_f[r].UB) for r in routes_f}
    model.Params.OutputFlag = 0
    model.Params.Method = 2
    model.Params.MIPFocus = 1
    model.Params.Heuristics = 0.5
    model.Params.StartNodeLimit = 10
    model.Params.Threads = threads

    it = 0
    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 8.0:
            break
        for ev in e0.values():
            ev.LB, ev.UB = 0.0, 1.0

        slot = it % 4
        if slot == 0:
            active_mt = _active_mt_set(instance, seed_x)
            for r in routes_f:
                u_f[r].LB, u_f[r].UB = orig_u[r]
                x_f[r].LB, x_f[r].UB = orig_x[r]
            for key, ev in e0.items():
                v = 1.0 if key in active_mt else 0.0
                ev.LB, ev.UB = v, v
            label = "FIXED_E0"
        else:
            window = 120
            if slot == 1:
                free_f = set(_spot_and_neighbor_flows(instance, seed_x, window))
                label = "FO_spot"
            elif slot == 2:
                hot = _bottleneck_port_flows(instance, seed_x)
                if len(hot) < window:
                    hot.extend(f for f in _worst_scenario_flows(instance, seed_x) if f not in hot)
                free_f = set(hot[:window])
                label = "FO_ports"
            else:
                free_f = set(_worst_scenario_flows(instance, seed_x)[:window])
                label = "FO_worst"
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

        _apply_mipstart(hf, seed_x)
        model.Params.TimeLimit = min(20.0, rem)
        model.Params.Seed = int(seed + 13 * it)
        model.optimize()
        if model.SolCount > 0 and model.ObjVal < seed_c - 50.0:
            xm = {
                routes_f[i]: int(round(float(v.X)))
                for i, v in enumerate(x_f_list)
                if float(v.X) > 0.5
            }
            ok, c_val = _evaluate_and_submit(
                instance, manager, xm, solver_name="lp_basin_breaker", reuse_tl=1.2
            )
            if ok and c_val < seed_c - 1.0:
                gain = seed_c - c_val
                seed_x, seed_c = xm, c_val
                print(
                    f"  [lp_basin polish {label}] {instance.name}: -{gain:,.0f} -> {seed_c:,.0f} "
                    f"(t={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        it += 1
    model.dispose()
