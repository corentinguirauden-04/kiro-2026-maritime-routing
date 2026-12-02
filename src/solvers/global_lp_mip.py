"""PLNE Global 213 flux warm-starté sur l'union (Record ∪ Support LP) + Contract-LB (KIRO 2026).

Brise le blocage des Fix-and-Optimize partiels (qui figent ~90 flux et verrouillent ainsi
les 118 contrats ``e0[m, t]``) en gardant **les 213 flux et tous les contrats ``e0`` libres** :
1. Résout la relaxation LP différentielle complète (~10–15 s) pour extraire le support
   LP positif ``u_lp > 1e-4`` et les indications ``e0_lp`` / ``w_lp``.
2. Construit le sous-réseau **sans perte** :
   ``routes = active(record) ∪ support_LP ∪ top1_par_(flux, compagnie) ∪ SPOT`` (~1 600–1 850
   routes, préservant à la fois 100 % du record courant et 100 % de la borne LP).
3. **Phase 1 (Global MIP libre, 55 % du budget)** : PLNE différentiel exact sur les 16 pires
   scénarios NETS (``base - y_save``), warm-starté par le record complet, guidé vers le
   bassin LP par ``BranchPriority`` + ``VarHint`` + ``RINS=5`` + callback live ``y`` exact.
4. **Phase 2 (Contract Local Branching ``K_e = 6 -> 10 -> 16``, 45 % du budget)** : borne la
   distance de Hamming sur ``e0[m, t]`` tout en laissant les 213 flux libres pour explorer
   des échanges multi-compagnies impossibles en 1-compagnie.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import (
    _active_mt_set,
    _apply_mipstart,
    _is_whole_carrier_instance,
    build_exact_diff_model,
)
from src.solvers.finisher import _build_diff_mip, solve_exact_reuse_gurobi
from src.solvers.pair_basin_mip import _critical_net_scenarios


def _build_union_routes(
    instance: Instance,
    cur_x: dict[int, int],
    u_lp: dict[int, float],
    extra_per_flow: int = 2,
) -> set[int]:
    """Construit le sous-réseau ``active ∪ support_LP ∪ top1_par_(flux, compagnie) ∪ SPOT``."""
    spot_m = instance.spot_carrier_id
    selected: set[int] = {int(r) for r, q in cur_x.items() if q > 0}
    selected.update(r for r, uv in u_lp.items() if uv > 1e-4)

    for fid in range(instance.num_flows):
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            selected.add(r_sp)
        reg = sorted(
            (int(r) for r in instance.flow_routes[fid] if int(instance.route_carrier[r]) != spot_m),
            key=lambda r: int(instance.route_unit_cost[r]),
        )
        seen_m: set[int] = set()
        for r in reg:
            m = int(instance.route_carrier[r])
            if m not in seen_m:
                selected.add(r)
                seen_m.add(m)
        added = 0
        for r in reg:
            if r not in selected:
                selected.add(r)
                added += 1
                if added >= extra_per_flow:
                    break
    return selected


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 320.0,
    seed: int = 42,
) -> None:
    """Exécute le PLNE Global 213 flux sur (Record ∪ Support LP) puis Contract Local Branching."""
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    threads = 6

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return
    cur_x = dict(cur_sol.x)
    cur_y = dict(cur_sol.y)
    best_c = float(cur_cost)

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        # 1. X-Ray LP complet rapide (~10–15 s) pour support LP + VarHint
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

        u_lp = {r: float(h_lp["u"][r].X) for r in h_lp["routes"]}
        e0_lp = {k: float(v.X) for k, v in h_lp["e0"].items()}
        w_lp = {m: float(v.X) for m, v in h_lp["w_nom"].items()}
        lp_val = float(m_lp.ObjVal)
        m_lp.dispose()

        union_routes = _build_union_routes(instance, cur_x, u_lp, extra_per_flow=2)
        whole_c = _is_whole_carrier_instance(instance)
        reuse_scens = (
            set(range(instance.num_scenarios))
            if whole_c
            else _critical_net_scenarios(instance, cur_x, cur_y, top_k=16)
        )
        print(
            f"[global_lp_mip:{instance.name}] LP={lp_val:,.0f} ({time.perf_counter()-t0:.1f}s), "
            f"union={len(union_routes)} routes, reuse_scens={len(reuse_scens)}",
            flush=True,
        )

        # 2. Modèle différentiel exact sur l'union sans perte
        mdl, h = build_exact_diff_model(
            instance, allowed_routes=union_routes, exact_reuse_scens=reuse_scens
        )
        try:
            rlist = h["routes"]
            x_list = [h["x"][r] for r in rlist]

            # Priorités de branchement & VarHints alignés sur le LP optimal
            for m, wv in h["w_nom"].items():
                wv.BranchPriority = 100
                wv.VarHintVal = 1.0 if w_lp.get(m, 0.0) > 0.45 else 0.0
                wv.VarHintPri = 1
            for k, ev in h["e0"].items():
                ev.BranchPriority = 80
                vl = e0_lp.get(k, 0.0)
                if vl > 0.45:
                    ev.VarHintVal, ev.VarHintPri = 1.0, 2
                elif vl < 0.01:
                    ev.VarHintVal, ev.VarHintPri = 0.0, 1

            _apply_mipstart(h, cur_x)

            mdl.Params.OutputFlag = 0
            mdl.Params.Method = 2
            mdl.Params.MIPFocus = 1
            mdl.Params.Heuristics = 0.45
            mdl.Params.RINS = 5
            mdl.Params.Cuts = 2
            mdl.Params.StartNodeLimit = 0
            mdl.Params.Threads = threads
            mdl.Params.Seed = int(seed)

            best_state: list[Any] = [cur_x, cur_y, best_c, time.perf_counter()]

            def _eval_cand(vals: list[float], phase_tag: str) -> None:
                xm = {rlist[i]: int(round(v)) for i, v in enumerate(vals) if v > 0.5}
                ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.2)
                sol = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, sol)
                if chk.feasible and chk.cost < best_state[2] - 1.0:
                    gain = best_state[2] - chk.cost
                    best_state[0], best_state[1], best_state[2] = xm, ym, float(chk.cost)
                    acc, _ = manager.submit(sol, solver_name="global_lp_mip")
                    flag = " *** RECORD ***" if acc else ""
                    print(
                        f"[global_lp_mip:{instance.name}] {phase_tag:14s} -> {chk.cost:,.0f} (-{gain:,.0f}) "
                        f"[t={time.perf_counter()-t0:.0f}s]{flag}",
                        flush=True,
                    )

            def cb(cbm: Any, where: int) -> None:
                if where == GRB.Callback.MIPSOL:
                    obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
                    now = time.perf_counter()
                    if obj < best_state[2] + 600_000.0 and (now - best_state[3] >= 1.5 or obj < best_state[2] - 10_000.0):
                        best_state[3] = now
                        _eval_cand(cbm.cbGetSolution(x_list), "GLOBAL_CB")

            # PHASE 1 : Global MIP libre (213 flux, tous e0 libres)
            rem1 = max(25.0, (deadline - time.perf_counter()) * 0.55)
            mdl.Params.TimeLimit = rem1
            mdl.optimize(cb)
            if mdl.SolCount > 0:
                _eval_cand([float(v.X) for v in x_list], "GLOBAL_END")
            print(
                f"[global_lp_mip:{instance.name}] Fin Phase 1 : best={best_state[2]:,.0f}, bound={mdl.ObjBound:,.0f}",
                flush=True,
            )

            # PHASE 2 : Contract Local Branching K_e = 6 -> 10 -> 16 (213 flux libres)
            for k_e in (6, 10, 16):
                rem = deadline - time.perf_counter()
                if rem < 22.0:
                    break
                # Recharge si un agent parallèle a battu best_solutions/
                reloaded, r_cost = manager.load_best_with_cost()
                if reloaded is not None and r_cost < best_state[2] - 1.0:
                    if all(r in h["x"] for r in reloaded.x):
                        best_state[0], best_state[1], best_state[2] = dict(reloaded.x), dict(reloaded.y), float(r_cost)

                act_mt = _active_mt_set(instance, best_state[0])
                hamming = [
                    (1.0 - ev) if k in act_mt else ev
                    for k, ev in h["e0"].items()
                ]
                lb_c = mdl.addConstr(gp.quicksum(hamming) <= float(k_e))
                _apply_mipstart(h, best_state[0])
                mdl.Params.TimeLimit = min(rem * 0.50 if k_e < 16 else rem - 2.0, 55.0)
                mdl.Params.MIPFocus = 1
                mdl.Params.RINS = 10
                try:
                    mdl.optimize(cb)
                    if mdl.SolCount > 0:
                        _eval_cand([float(v.X) for v in x_list], f"CLB_K{k_e}")
                finally:
                    mdl.remove(lb_c)
        finally:
            mdl.dispose()
    finally:
        env.dispose()
