"""Basin-Hopping PLNE (ILS-MIP) sur modèle différentiel exact pour KIRO 2026.

Contrairement à une recherche locale pure qui rejette toute dégradation temporaire,
ce solveur franchit les barrières d'énergie entre bassins en 2 temps :
1. **Kick structurel (sans MIPStart, 35–45 s)** sur les 4 407 routes :
   - ``KICK_CLOSE`` : ferme une compagnie marginale (``w_nom[m] = 0``) et libère
     150 flux pour absorber son volume ailleurs ;
   - ``KICK_OPEN`` : ouvre une compagnie dormante (``w_nom[m] = 1``) et libère
     150 flux (très fort sur ``strikes`` où ``CARRIER_A``/``C`` sont OFF) ;
   - ``KICK_PURGE_TINY`` : interdit simultanément les 6 à 8 contrats ``(m, t)`` les
     moins denses (< 250 TEU) et libère 155 flux ;
   - ``KICK_SHUFFLE_E0`` : interdit 30 % des contrats ``e0[m, t]`` actuels de 2
     compagnies majeures pour forcer une nouvelle topologie de sites.
2. **Descente profonde dans le nouveau bassin (90–120 s)** :
   Accepte la solution perturbée même si elle est temporairement plus chère (+0.5 à +3 %),
   lève les contraintes de kick, puis enchaîne ``FIXED_E0(213f)`` → ``FO_spot(125)`` →
   ``FO_ports(125)`` → ``FREE_E0_m(213f)`` → ``FIXED_E0(213f)``.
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
from src.solvers.finisher import (
    _bottleneck_port_flows,
    _low_density_carrier_flows,
    _worst_scenario_flows,
)


def _mt_volumes(instance: Instance, x_map: dict[int, int]) -> dict[tuple[int, int], int]:
    """Volume nominal par contrat ``(m, t)`` hors SPOT."""
    spot_m = instance.spot_carrier_id
    vol: dict[tuple[int, int], int] = defaultdict(int)
    for r, q in x_map.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
                vol[(m, td)] += q
                if ta != td:
                    vol[(m, ta)] += q
    return vol


def _carrier_volumes(instance: Instance, x_map: dict[int, int]) -> np.ndarray:
    """Volume nominal par compagnie."""
    vol = np.zeros(instance.num_carriers, dtype=np.int64)
    for r, q in x_map.items():
        if q > 0:
            vol[int(instance.route_carrier[r])] += q
    return vol


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
) -> None:
    """Exécute des cycles Kick structurel + Descente profonde sur les 4 407 routes."""
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    global_best_x = dict(cur_sol.x)
    global_best_c = float(cur_cost)
    spot_m = instance.spot_carrier_id
    threads = 14
    whole_c = _is_whole_carrier_instance(instance)
    reuse_scens = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, global_best_x, top_k=14)
    )

    t_b = time.perf_counter()
    model, h = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=reuse_scens
    )
    print(
        f"[basin_hopper] {instance.name}: built in {time.perf_counter()-t_b:.1f}s "
        f"(vars={model.NumVars}, constrs={model.NumConstrs}, init={global_best_c:,.0f})",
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
    model.Params.Heuristics = 0.55
    model.Params.RINS = 10
    model.Params.StartNodeLimit = 150
    model.Params.Threads = threads

    reg_carriers = [m for m in range(instance.num_carriers) if m != spot_m]
    cycle = 0

    while True:
        rem_total = time_limit - (time.perf_counter() - t0)
        if rem_total <= 40.0:
            break

        # Toujours repartir du meilleur record connu (global_best_x)
        c_vol = _carrier_volumes(instance, global_best_x)
        off_c = [m for m in reg_carriers if c_vol[m] == 0]
        on_c_sorted = sorted((int(c_vol[m]), m) for m in reg_carriers if c_vol[m] > 0)

        # Réinitialise toutes les bornes
        for ev in e0.values():
            ev.LB, ev.UB = 0.0, 1.0
        for wv in w_nom.values():
            wv.LB, wv.UB = 0.0, 1.0

        extra_constrs: list[Any] = []
        kick_type = cycle % 4
        kick_label = ""
        free_f: set[int] = set()
        keep_w_constraint: tuple[int, float] | None = None
        kick_win = 105

        if kick_type == 0 and off_c:
            # KICK_OPEN : force l'ouverture d'une compagnie dormante (ex. CARRIER_A/C sur strikes)
            m_open = int(off_c[(cycle // 4) % len(off_c)])
            w_nom[m_open].LB = 1.0
            w_nom[m_open].UB = 1.0
            keep_w_constraint = (m_open, 1.0)
            cands = [
                fid for fid in range(instance.num_flows)
                if any(int(instance.route_carrier[int(r)]) == m_open for r in instance.flow_routes[fid])
            ]
            cands.sort(key=lambda f: int(instance.flow_n[f]), reverse=True)
            free_f = set(cands[:kick_win])
            for fid in _spot_and_neighbor_flows(instance, global_best_x, kick_win):
                if len(free_f) >= kick_win:
                    break
                free_f.add(fid)
            kick_label = f"KICK_OPEN_m{m_open}"
        elif kick_type == 1 or (kick_type == 0 and not off_c):
            # KICK_CLOSE : ferme une des 4 compagnies actives les moins volumineuses
            pool = [m for _, m in on_c_sorted[:4]]
            m_close = int(pool[cycle % len(pool)])
            w_nom[m_close].LB = 0.0
            w_nom[m_close].UB = 0.0
            keep_w_constraint = (m_close, 0.0)
            free_f = {
                int(instance.route_flow[r])
                for r, q in global_best_x.items()
                if q > 0 and int(instance.route_carrier[r]) == m_close
            }
            for fid in _spot_and_neighbor_flows(instance, global_best_x, max(kick_win, len(free_f) + 35)):
                if len(free_f) >= max(kick_win, len(free_f)):
                    break
                free_f.add(fid)
            # Ajoute ~35 flux SPOT/voisins pour absorber la capacité
            for fid in _spot_and_neighbor_flows(instance, global_best_x, 120):
                if len(free_f) >= max(kick_win, 115):
                    break
                free_f.add(fid)
            kick_label = f"KICK_CLOSE_m{m_close}"
        elif kick_type == 2:
            # KICK_PURGE_TINY : interdit les 5 pires contrats (m, t) à faible volume
            mt_v = _mt_volumes(instance, global_best_x)
            tiny = sorted((v, k) for k, v in mt_v.items())[:5]
            for _, k_mt in tiny:
                if k_mt in e0:
                    e0[k_mt].UB = 0.0
            free_f = set()
            for _, (m_k, t_k) in tiny:
                for r, q in global_best_x.items():
                    if q > 0 and int(instance.route_carrier[r]) == m_k:
                        if int(instance.route_t_dep[r]) == t_k or int(instance.route_t_arr[r]) == t_k:
                            free_f.add(int(instance.route_flow[r]))
            for fid in _spot_and_neighbor_flows(instance, global_best_x, 120):
                if len(free_f) >= kick_win:
                    break
                free_f.add(fid)
            kick_label = f"KICK_PURGE_{len(tiny)}tiny"
        else:
            # KICK_SHUFFLE_E0 : interdit 25 % des sites actuels d'une grosse compagnie
            big_c = [m for _, m in on_c_sorted[-4:]]
            m_c = int(rng.choice(big_c))
            active_mt = _active_mt_set(instance, global_best_x)
            m_sites = [t for (mm, t) in active_mt if mm == m_c and (mm, t) in e0]
            if len(m_sites) >= 4:
                cap_keep = int(len(m_sites) * 0.75)
                c_ref = model.addConstr(
                    gp.quicksum(e0[(m_c, t)] for t in m_sites) <= float(cap_keep),
                    name=f"shuffle_m{m_c}",
                )
                extra_constrs.append(c_ref)
            free_f = {
                int(instance.route_flow[r])
                for r, q in global_best_x.items()
                if q > 0 and int(instance.route_carrier[r]) == m_c
            }
            for fid in _spot_and_neighbor_flows(instance, global_best_x, 120):
                if len(free_f) >= max(kick_win, 115):
                    break
                free_f.add(fid)
            kick_label = f"KICK_SHUFFLE_m{m_c}"

        # Fixe les flux hors free_f
        for r in routes_f:
            fid = int(instance.route_flow[r])
            qty = int(global_best_x.get(r, 0))
            if fid in free_f:
                u_f[r].LB, u_f[r].UB = orig_u[r]
                x_f[r].LB, x_f[r].UB = orig_x[r]
            else:
                uv = 1.0 if qty > 0 else 0.0
                u_f[r].LB, u_f[r].UB = uv, uv
                x_f[r].LB, x_f[r].UB = float(qty), float(qty)

        # Étape 1 : Résolution du Kick avec MIPStart partiel (Gurobi répare vite au lieu de tomber en SPOT)
        _apply_mipstart(h, global_best_x)
        kick_tl = min(32.0, rem_total * 0.35)
        model.Params.TimeLimit = kick_tl
        model.Params.NoRelHeurTime = 0.0
        model.Params.Seed = int(seed + 101 * cycle)
        model.optimize()

        basin_x: dict[int, int] | None = None
        basin_c = float("inf")
        if model.SolCount > 0:
            xm = {
                routes_f[i]: int(round(float(v.X)))
                for i, v in enumerate(x_f_list)
                if float(v.X) > 0.5
            }
            ok, c_val = _evaluate_and_submit(
                instance, manager, xm, solver_name="basin_hopper", reuse_tl=1.2
            )
            if ok:
                basin_x, basin_c = xm, c_val
                if c_val < global_best_c - 1.0:
                    global_best_x, global_best_c = dict(xm), c_val

        # Retire les contraintes de shuffle après le kick
        for c_ref in extra_constrs:
            model.remove(c_ref)
        model.Params.NoRelHeurTime = 0.0

        print(
            f"[basin_hopper] {instance.name} #{cycle} {kick_label}: "
            f"kick_cost={basin_c:,.0f} (best={global_best_c:,.0f}, t={time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # Étape 2 : Descente profonde dans le nouveau bassin (même si temporairement +3.5 %)
        if basin_x is not None and basin_c <= global_best_c * 1.035:
            polish_steps = ["FIXED_E0", "FO_spot", "FO_ports", "FO_lowdens", "FIXED_E0", "FREE_E0"]
            for p_idx, step in enumerate(polish_steps):
                rem_p = time_limit - (time.perf_counter() - t0)
                if rem_p <= 8.0:
                    break
                for ev in e0.values():
                    ev.LB, ev.UB = 0.0, 1.0
                for wv in w_nom.values():
                    wv.LB, wv.UB = 0.0, 1.0
                # Maintient le toggle de compagnie sur les 2 premiers pas puis libère tout
                if keep_w_constraint is not None and p_idx < 2:
                    m_k, v_k = keep_w_constraint
                    w_nom[m_k].LB, w_nom[m_k].UB = v_k, v_k

                if step == "FIXED_E0":
                    active_mt = _active_mt_set(instance, basin_x)
                    for r in routes_f:
                        u_f[r].LB, u_f[r].UB = orig_u[r]
                        x_f[r].LB, x_f[r].UB = orig_x[r]
                    for key, ev in e0.items():
                        v = 1.0 if key in active_mt else 0.0
                        ev.LB, ev.UB = v, v
                elif step == "FREE_E0":
                    m_free = int(rng.choice(reg_carriers))
                    active_mt = _active_mt_set(instance, basin_x)
                    for r in routes_f:
                        u_f[r].LB, u_f[r].UB = orig_u[r]
                        x_f[r].LB, x_f[r].UB = orig_x[r]
                    for (m, t), ev in e0.items():
                        if m != m_free:
                            v = 1.0 if (m, t) in active_mt else 0.0
                            ev.LB, ev.UB = v, v
                else:
                    win = 125
                    if step == "FO_spot":
                        ff = set(_spot_and_neighbor_flows(instance, basin_x, win))
                    elif step == "FO_ports":
                        hot = _bottleneck_port_flows(instance, basin_x)
                        if len(hot) < win:
                            hot.extend(f for f in _worst_scenario_flows(instance, basin_x) if f not in hot)
                        ff = set(hot[:win])
                    else:
                        ld = _low_density_carrier_flows(instance, basin_x)
                        ff = set(ld[:win])
                    for r in routes_f:
                        fid = int(instance.route_flow[r])
                        qty = int(basin_x.get(r, 0))
                        if fid in ff:
                            u_f[r].LB, u_f[r].UB = orig_u[r]
                            x_f[r].LB, x_f[r].UB = orig_x[r]
                        else:
                            uv = 1.0 if qty > 0 else 0.0
                            u_f[r].LB, u_f[r].UB = uv, uv
                            x_f[r].LB, x_f[r].UB = float(qty), float(qty)

                _apply_mipstart(h, basin_x)
                model.Params.TimeLimit = min(18.0, rem_p)
                model.Params.Seed = int(seed + 17 * cycle + p_idx)
                model.optimize()
                if model.SolCount > 0 and model.ObjVal < basin_c - 50.0:
                    xm = {
                        routes_f[i]: int(round(float(v.X)))
                        for i, v in enumerate(x_f_list)
                        if float(v.X) > 0.5
                    }
                    ok, c_val = _evaluate_and_submit(
                        instance, manager, xm, solver_name="basin_hopper", reuse_tl=1.2
                    )
                    if ok and c_val < basin_c - 1.0:
                        basin_x, basin_c = xm, c_val
                        if c_val < global_best_c - 1.0:
                            gain = global_best_c - c_val
                            global_best_x, global_best_c = dict(xm), c_val
                            print(
                                f"  [basin_hopper NEW RECORD {step}] {instance.name}: "
                                f"-{gain:,.0f} -> {global_best_c:,.0f} (t={time.perf_counter()-t0:.1f}s)",
                                flush=True,
                            )
            print(
                f"  [basin_hopper] {instance.name} #{cycle} post-descent = {basin_c:,.0f} "
                f"(global_best={global_best_c:,.0f})",
                flush=True,
            )
        cycle += 1

    model.dispose()
