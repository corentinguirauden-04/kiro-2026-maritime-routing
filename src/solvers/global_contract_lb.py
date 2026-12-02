"""Local Branching Global sur les contrats e0 (213 flux tous libres) + Polissage Exact-XY.

Lève le verrou topologique ``ext_locked_mt`` des LNS par fenêtres :
- Construit un sous-graphe dense et propre de ~1 400–1 700 routes (100 % des routes
  actives + meilleures routes par compagnie et par hub de réutilisation + SPOT) où
  **tous les 213 flux sont simultanément libres** (0 flux figé !).
- Applique des contraintes de **Local Branching sur la matrice de contrats ``e0[m, t]``**
  (``Hamming(e0, cur_e0) <= K`` pour ``K = 10, 18, 28``) permettant à Gurobi de
  réaliser des chaînes d'échanges de sites entre plusieurs compagnies en un seul coup.
- Ajoute des **sauts globaux de topologie de compagnies** (sur les 213 flux libres :
  ouvrir ``CARRIER_C``/``A`` sur ``strikes``, fermer ``C`` ou ouvrir ``A`` sur
  ``reliability``, purger les contrats fantômes ``< 60 TEU`` sur ``alliances``).
- Un **callback live ``MIPSOL``** évalue chaque incumbent en ``y`` exact (``solve_exact_reuse_gurobi``),
  soumet immédiatement tout record et collecte les meilleures nouvelles topologies dans
  ``+0.6 %`` pour un polissage profond ``Exact-XY`` sans biais de relaxation.
"""

from __future__ import annotations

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
    _is_whole_carrier_instance,
    build_exact_diff_model,
)
from src.solvers.exact_xy_lns import _solve_exact_xy_window
from src.solvers.finisher import solve_exact_reuse_gurobi
from src.solvers.pair_basin_mip import _reuse_hub_flows, _tiny_contracts, _worst_net_flows


def _build_global_subgraph(
    instance: Instance,
    cur_x: dict[int, int],
    max_per_flow: int = 8,
    extra_carriers: set[int] | None = None,
) -> set[int]:
    """Construit un sous-graphe de ~1 400–1 700 routes garantissant MIPStart et diversité."""
    spot_m = instance.spot_carrier_id
    allowed: set[int] = {int(r) for r, q in cur_x.items() if q > 0}
    act_mt = _active_mt_set(instance, cur_x)

    for fid in range(instance.num_flows):
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            allowed.add(r_sp)
        rs = [int(r) for r in instance.flow_routes[fid]]
        reg = [r for r in rs if int(instance.route_carrier[r]) != spot_m]
        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        has_reutil = int(instance.site_reutil[td]) > 0 or int(instance.site_reutil[ta]) > 0

        by_m: dict[int, list[int]] = defaultdict(list)
        for r in reg:
            by_m[int(instance.route_carrier[r])].append(r)

        picked: list[int] = []
        # 1. Meilleure route pour chaque compagnie présente sur ce flux (garantit l'accès à toutes les compagnies)
        m_best: list[tuple[int, int, int]] = []
        for m, rlist in by_m.items():
            rlist.sort(key=lambda r: int(instance.route_unit_cost[r]))
            r0 = rlist[0]
            bonus = 180 if ((m, td) in act_mt and (m, ta) in act_mt) else 0
            if extra_carriers and m in extra_carriers:
                bonus += 400
            m_best.append((int(instance.route_unit_cost[r0]) - bonus, m, r0))
        m_best.sort()

        for _, m, r0 in m_best[:max_per_flow]:
            picked.append(r0)
            # Sur les hubs réutilisables ou compagnies cibles, ajoute une 2e route à port différent
            if (has_reutil or (extra_carriers and m in extra_carriers)) and len(by_m[m]) > 1:
                p0 = (int(instance.route_p_dep[r0]), int(instance.route_p_arr[r0]))
                for r_alt in by_m[m][1:]:
                    if (int(instance.route_p_dep[r_alt]), int(instance.route_p_arr[r_alt])) != p0:
                        picked.append(r_alt)
                        break
        allowed.update(picked)
    return allowed


def _polish_exact_xy_basin(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    seed_x: dict[int, int],
    seed_y: dict[tuple[int, int], int],
    seed_c: float,
    env: Any,
    time_limit: float,
    threads: int,
    seed: int,
    label_prefix: str,
) -> tuple[dict[int, int], dict[tuple[int, int], int], float]:
    """Polissage profond Exact-XY sur un nouveau bassin découvert par Local Branching Global."""
    t0 = time.perf_counter()
    deadline = t0 + max(15.0, time_limit)
    bx, by, bc = dict(seed_x), dict(seed_y), float(seed_c)

    ops = (
        ("SPLITS_0f", lambda x, y: set(), True, 8.0),
        ("OPEN_E0_95", lambda x, y: set(_reuse_hub_flows(instance, x, y, 95)), True, 24.0),
        ("REUSE_55", lambda x, y: set(_reuse_hub_flows(instance, x, y, 55)), False, 24.0),
        ("WORST_55", lambda x, y: set(_worst_net_flows(instance, x, y, 55)), False, 24.0),
        ("SPLITS_end", lambda x, y: set(), True, 8.0),
    )
    for idx, (sname, f_fn, fix_e0, stl) in enumerate(ops):
        rem = deadline - time.perf_counter()
        if rem <= 6.0:
            break
        xm, ym, _ = _solve_exact_xy_window(
            instance,
            bx,
            by,
            free_flows=f_fn(bx, by),
            env=env,
            fix_other_e0=fix_e0,
            time_limit=min(stl, rem - 1.5),
            threads=threads,
            seed=seed + 13 * idx,
        )
        if xm is None or ym is None:
            continue
        cand = Solution(x=xm, y=ym)
        chk = manager.adapter.check_solution(instance, cand)
        if chk.feasible and chk.cost < bc - 0.5:
            gain = bc - float(chk.cost)
            bx, by, bc = xm, ym, float(chk.cost)
            acc, _ = manager.submit(cand, solver_name="global_contract_lb")
            tag = " *** RECORD ***" if acc else ""
            print(
                f"  [global_lb:{instance.name}] {label_prefix}/{sname:10s} -> {bc:,.0f} (-{gain:,.0f}){tag}",
                flush=True,
            )
    return bx, by, bc


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 840.0,
    seed: int = 42,
    threads: int = 5,
) -> None:
    """Exécute le Local Branching Global sur e0 (213 flux libres) + Toggles Globaux + Polish Exact-XY."""
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    deadline = t0 + max(90.0, time_limit)
    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    cur_x = dict(cur_sol.x)
    cur_y = dict(cur_sol.y)
    cur_c = float(cur_cost)

    by_name = {c["name"]: int(c["id"]) for c in instance.data["carriers"]}
    extra_c: set[int] = set()
    if instance.name == "strikes":
        extra_c = {by_name["CARRIER_C"], by_name["CARRIER_A"]}
    elif instance.name == "reliability":
        extra_c = {by_name["CARRIER_A"], by_name["CARRIER_D"], by_name["CARRIER_C"]}

    allowed = _build_global_subgraph(instance, cur_x, max_per_flow=8, extra_carriers=extra_c)
    whole_c = _is_whole_carrier_instance(instance)
    reuse_scens = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, cur_x, top_k=14)
    )

    t_b = time.perf_counter()
    model, h = build_exact_diff_model(
        instance, allowed_routes=allowed, exact_reuse_scens=reuse_scens
    )
    print(
        f"[global_lb:{instance.name}] Modèle 213f construit en {time.perf_counter()-t_b:.1f}s "
        f"(routes={len(allowed)}/{instance.num_routes}, vars={model.NumVars}, "
        f"constrs={model.NumConstrs}, init={cur_c:,.0f})",
        flush=True,
    )

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        routes_b = h["routes"]
        x_b, e0_b, w_b = h["x"], h["e0"], h["w_nom"]
        x_list = [x_b[r] for r in routes_b]
        for wv in w_b.values():
            wv.BranchPriority = 100
        for ev in e0_b.values():
            ev.BranchPriority = 50

        model.Params.OutputFlag = 0
        model.Params.Method = 2
        model.Params.MIPFocus = 1
        model.Params.Heuristics = 0.60
        model.Params.RINS = 10
        model.Params.StartNodeLimit = 200
        model.Params.Threads = threads

        def _run_global_phase(
            phase_name: str,
            lb_radius: int | None,
            force_w: dict[int, int] | None,
            ban_mt: set[tuple[int, int]] | None,
            use_mipstart: bool,
            phase_tl: float,
            phase_seed: int,
        ) -> list[tuple[float, dict[int, int], dict[tuple[int, int], int]]]:
            nonlocal cur_x, cur_y, cur_c
            rel, rc = manager.load_best_with_cost()
            if rel is not None and rc < cur_c - 0.5:
                cur_x, cur_y, cur_c = dict(rel.x), dict(rel.y), float(rc)

            # Réinitialise bornes e0 et w_nom
            for wv in w_b.values():
                wv.LB, wv.UB = 0.0, 1.0
            for ev in e0_b.values():
                ev.LB, ev.UB = 0.0, 1.0
            if force_w:
                for m_id, val in force_w.items():
                    if m_id in w_b:
                        w_b[m_id].LB = float(val)
                        w_b[m_id].UB = float(val)
            if ban_mt:
                for k_mt in ban_mt:
                    if k_mt in e0_b:
                        e0_b[k_mt].UB = 0.0

            act_mt = _active_mt_set(instance, cur_x)
            lb_constr = None
            if lb_radius is not None:
                hamming = gp.quicksum(
                    (1.0 - ev) if key in act_mt else ev for key, ev in e0_b.items()
                )
                lb_constr = model.addConstr(hamming <= float(lb_radius), name="local_branch_e0")

            if use_mipstart:
                _apply_mipstart(h, cur_x)
                model.Params.NoRelHeurTime = 0.0
            else:
                for v in h["u"].values():
                    v.Start = GRB.UNDEFINED
                for v in x_list:
                    v.Start = GRB.UNDEFINED
                model.Params.NoRelHeurTime = min(35.0, phase_tl * 0.35)

            model.Params.TimeLimit = max(15.0, phase_tl)
            model.Params.Seed = int(phase_seed)

            promising: list[tuple[float, dict[int, int], dict[tuple[int, int], int]]] = []
            seen_sigs: set[frozenset[tuple[int, int]]] = {frozenset(act_mt)}
            best_cb = [cur_c]
            last_cb_t = [0.0]

            def _cb(cbm: Any, where: int) -> None:
                nonlocal cur_x, cur_y, cur_c
                if where != GRB.Callback.MIPSOL:
                    return
                now = time.perf_counter()
                obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
                if obj > cur_c * 1.012:
                    return
                if now - last_cb_t[0] < 3.0 and obj > best_cb[0] - 5000.0:
                    return
                last_cb_t[0] = now
                vals = cbm.cbGetSolution(x_list)
                xm = {routes_b[i]: int(round(v)) for i, v in enumerate(vals) if v > 0.5}
                ym = solve_exact_reuse_gurobi(instance, xm, time_limit=0.8)
                cand = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, cand)
                if not chk.feasible:
                    return
                c_val = float(chk.cost)
                sig = frozenset(_active_mt_set(instance, xm))
                if c_val < cur_c - 0.5:
                    gain = cur_c - c_val
                    cur_x, cur_y, cur_c = xm, ym, c_val
                    best_cb[0] = c_val
                    acc, _ = manager.submit(cand, solver_name="global_contract_lb")
                    tag = " *** RECORD ***" if acc else ""
                    print(
                        f"[global_lb:{instance.name}] {phase_name:20s} CB -> {c_val:,.0f} "
                        f"(-{gain:,.0f}) [mip={obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                        flush=True,
                    )
                if sig not in seen_sigs and c_val <= cur_c * 1.008:
                    seen_sigs.add(sig)
                    promising.append((c_val, xm, ym))
                    print(
                        f"[global_lb:{instance.name}] {phase_name:20s} NEW_TOPO -> {c_val:,.0f} "
                        f"(delta={c_val - cur_c:+,.0f}, diff_mt={len(sig ^ frozenset(act_mt))})",
                        flush=True,
                    )

            model.optimize(_cb)
            if model.SolCount > 0:
                xm = {
                    routes_b[i]: int(round(float(v.X)))
                    for i, v in enumerate(x_list)
                    if float(v.X) > 0.5
                }
                ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.2)
                cand = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, cand)
                if chk.feasible:
                    c_val = float(chk.cost)
                    sig = frozenset(_active_mt_set(instance, xm))
                    if c_val < cur_c - 0.5:
                        gain = cur_c - c_val
                        cur_x, cur_y, cur_c = xm, ym, c_val
                        acc, _ = manager.submit(cand, solver_name="global_contract_lb")
                        tag = " *** RECORD ***" if acc else ""
                        print(
                            f"[global_lb:{instance.name}] {phase_name:20s} END -> {c_val:,.0f} "
                            f"(-{gain:,.0f}) [t={time.perf_counter()-t0:.0f}s]{tag}",
                            flush=True,
                        )
                    if sig not in seen_sigs and c_val <= cur_c * 1.008:
                        seen_sigs.add(sig)
                        promising.append((c_val, xm, ym))

            if lb_constr is not None:
                model.remove(lb_constr)
                model.update()
            print(
                f"[global_lb:{instance.name}] Fin {phase_name} (t={time.perf_counter()-t0:.0f}s, "
                f"best={cur_c:,.0f}, new_topos={len(promising)})",
                flush=True,
            )
            promising.sort(key=lambda item: item[0])
            return promising

        # Séquence de phases globales (tous les 213 flux libres) adaptée à chaque instance
        tiny_ghosts = _tiny_contracts(instance, cur_x, thresh=80)
        ban_ghosts = {k for _, k in tiny_ghosts[: min(6, len(tiny_ghosts))]} if tiny_ghosts else None

        phases: list[tuple[str, int | None, dict[int, int] | None, set[tuple[int, int]] | None, bool, float]] = [
            ("LB_E0_K10", 10, None, None, True, 110.0),
            ("LB_E0_K20", 20, None, None, True, 130.0),
        ]
        if ban_ghosts:
            phases.append((f"GLOBAL_PURGE({len(ban_ghosts)})", 24, None, ban_ghosts, True, 120.0))
        if instance.name == "strikes":
            phases.append(("GLOBAL_OPEN_C", None, {by_name["CARRIER_C"]: 1}, None, False, 140.0))
            phases.append(("GLOBAL_OPEN_A", None, {by_name["CARRIER_A"]: 1}, None, False, 140.0))
        elif instance.name == "reliability":
            phases.append(("GLOBAL_CLOSE_C", None, {by_name["CARRIER_C"]: 0}, None, False, 140.0))
            phases.append(("GLOBAL_OPEN_A", None, {by_name["CARRIER_A"]: 1}, None, False, 140.0))
        else:
            phases.append(("LB_E0_K34", 34, None, None, True, 150.0))
            phases.append(("GLOBAL_FREE_213f", None, None, None, True, 150.0))

        for p_idx, (pname, k_rad, fw, bmt, use_ms, ptl) in enumerate(phases):
            rem = deadline - time.perf_counter()
            if rem <= 35.0:
                break
            topos = _run_global_phase(
                pname, k_rad, fw, bmt, use_ms,
                phase_tl=min(ptl, rem * 0.65),
                phase_seed=seed + 73 * p_idx,
            )
            # Polit en Exact-XY la meilleure nouvelle topologie trouvée dans cette phase !
            if topos and (deadline - time.perf_counter()) > 45.0:
                c0, tx, ty = topos[0]
                _polish_exact_xy_basin(
                    instance, manager, tx, ty, c0, env,
                    time_limit=min(80.0, (deadline - time.perf_counter()) * 0.40),
                    threads=threads,
                    seed=seed + 1000 + p_idx,
                    label_prefix=pname,
                )
    finally:
        model.dispose()
        env.dispose()
