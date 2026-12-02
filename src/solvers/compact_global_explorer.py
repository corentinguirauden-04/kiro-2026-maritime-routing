"""Explorateur Global Ultra-Compact (~900 routes, 213 flux libres, 14 threads) (KIRO 2026).

Conçu pour casser les bassins sur les instances à grand nombre de scénarios
(``reliability`` 31 sc., ``strikes`` 38 sc., ``alliances`` 17 sc.) :
1. Construit un sous-graphe ultra-compact de ~850–1 050 routes (routes actives +
   top 3–4 routes par flux avec diversité de compagnies + SPOT) -> 3 à 4x moins de
   contraintes que le modèle complet, permettant à Gurobi 14 (14 threads) d'explorer
   profondément l'arbre B&B sur les **213 flux libres simultanément**.
2. Enchaîne :
   - **Phase A (`COMPACT_LB_K16`)** : Local Branching global sur ``e0`` (``Hamming <= 16``)
     avec MIPStart et callback live validé par ``solve_exact_reuse_gurobi``.
   - **Phase B (`COMPACT_COLD_NOREL`)** : exploration *sans MIPStart* (``NoRelHeurTime``
     agressif + ``MIPFocus=1``) pour chercher un bassin topologique entièrement neuf.
   - **Phase C (`DEEP_UNTRUNC_HUB_POLISH`)** : polissage profond 100 % exact ``(u, x, y, e0)``
     sans troncature de routes (22–28 flux, ``tl=22 s``) sur les meilleures topologies.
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
from src.solvers.finisher import solve_exact_reuse_gurobi
from src.solvers.sprint_polisher import _solve_untruncated_window


def _build_compact_subgraph(
    instance: Instance, cur_x: dict[int, int], k_extra: int = 3
) -> set[int]:
    """Sous-graphe ultra-compact (~900–1 050 routes) : routes actives + top k_extra compagnies + SPOT."""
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

        by_m: dict[int, list[int]] = defaultdict(list)
        for r in reg:
            by_m[int(instance.route_carrier[r])].append(r)

        cands: list[tuple[int, int]] = []
        for m, rlist in by_m.items():
            rlist.sort(key=lambda r: int(instance.route_unit_cost[r]))
            r0 = rlist[0]
            bonus = 160 if ((m, td) in act_mt and (m, ta) in act_mt) else 0
            cands.append((int(instance.route_unit_cost[r0]) - bonus, r0))
        cands.sort()
        for _, r0 in cands[:k_extra]:
            allowed.add(r0)
    return allowed


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
    threads: int = 14,
) -> None:
    """Exécute l'explorateur global ultra-compact (14 threads) + polissage profond Exact-XY."""
    import gurobipy as gp
    from gurobipy import GRB

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    rng = np.random.default_rng(seed)

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    cur_x, cur_y, cur_c = dict(cur_sol.x), dict(cur_sol.y), float(cur_cost)
    allowed = _build_compact_subgraph(instance, cur_x, k_extra=3)
    whole_c = _is_whole_carrier_instance(instance)
    reuse_scens = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, cur_x, top_k=12)
    )

    t_b = time.perf_counter()
    model, h = build_exact_diff_model(
        instance, allowed_routes=allowed, exact_reuse_scens=reuse_scens
    )
    print(
        f"[compact_global:{instance.name}] Construit en {time.perf_counter()-t_b:.1f}s "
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
        model.Params.Heuristics = 0.65
        model.Params.RINS = 10
        model.Params.Threads = threads

        discovered: list[tuple[float, dict[int, int], dict[tuple[int, int], int]]] = []
        act_mt_init = _active_mt_set(instance, cur_x)
        seen_sigs: set[frozenset[tuple[int, int]]] = {frozenset(act_mt_init)}

        def _run_mip(label: str, k_rad: int | None, use_ms: bool, tl: float, sd: int) -> None:
            nonlocal cur_x, cur_y, cur_c
            rel, rc = manager.load_best_with_cost()
            if rel is not None and rc < cur_c - 0.5:
                cur_x, cur_y, cur_c = dict(rel.x), dict(rel.y), float(rc)
            act_mt = _active_mt_set(instance, cur_x)

            lb_c = None
            if k_rad is not None:
                ham = gp.quicksum((1.0 - ev) if k in act_mt else ev for k, ev in e0_b.items())
                lb_c = model.addConstr(ham <= float(k_rad), name="compact_lb")

            if use_ms:
                _apply_mipstart(h, cur_x)
                model.Params.NoRelHeurTime = 0.0
            else:
                for v in h["u"].values():
                    v.Start = GRB.UNDEFINED
                for v in x_list:
                    v.Start = GRB.UNDEFINED
                model.Params.NoRelHeurTime = min(45.0, tl * 0.45)

            model.Params.TimeLimit = max(15.0, tl)
            model.Params.Seed = int(sd)
            last_t = [0.0]

            def _cb(cbm: Any, where: int) -> None:
                nonlocal cur_x, cur_y, cur_c
                if where != GRB.Callback.MIPSOL:
                    return
                now = time.perf_counter()
                obj = float(cbm.cbGet(GRB.Callback.MIPSOL_OBJ))
                if obj > cur_c * 1.015:
                    return
                if now - last_t[0] < 2.5:
                    return
                last_t[0] = now
                vals = cbm.cbGetSolution(x_list)
                xm = {routes_b[i]: int(round(v)) for i, v in enumerate(vals) if v > 0.5}
                ym = solve_exact_reuse_gurobi(instance, xm, time_limit=0.8)
                cand = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, cand)
                if not chk.feasible:
                    return
                cv = float(chk.cost)
                sig = frozenset(_active_mt_set(instance, xm))
                if cv < cur_c - 0.5:
                    gain = cur_c - cv
                    cur_x, cur_y, cur_c = xm, ym, cv
                    acc, _ = manager.submit(cand, solver_name="compact_global_explorer")
                    tag = " *** RECORD ***" if acc else ""
                    print(
                        f"[compact_global:{instance.name}] {label:16s} CB -> {cv:,.0f} "
                        f"(-{gain:,.0f}) [mip={obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                        flush=True,
                    )
                if sig not in seen_sigs and cv <= cur_c * 1.010:
                    seen_sigs.add(sig)
                    discovered.append((cv, xm, ym))
                    print(
                        f"[compact_global:{instance.name}] {label:16s} TOPO -> {cv:,.0f} "
                        f"(delta={cv-cur_c:+,.0f}, diff_mt={len(sig ^ frozenset(act_mt))})",
                        flush=True,
                    )

            model.optimize(_cb)
            if model.SolCount > 0:
                xm = {routes_b[i]: int(round(float(v.X))) for i, v in enumerate(x_list) if float(v.X) > 0.5}
                ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.0)
                cand = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, cand)
                if chk.feasible:
                    cv = float(chk.cost)
                    if cv < cur_c - 0.5:
                        gain = cur_c - cv
                        cur_x, cur_y, cur_c = xm, ym, cv
                        acc, _ = manager.submit(cand, solver_name="compact_global_explorer")
                        tag = " *** RECORD ***" if acc else ""
                        print(
                            f"[compact_global:{instance.name}] {label:16s} END -> {cv:,.0f} "
                            f"(-{gain:,.0f}) [t={time.perf_counter()-t0:.0f}s]{tag}",
                            flush=True,
                        )
                    sig = frozenset(_active_mt_set(instance, xm))
                    if sig not in seen_sigs and cv <= cur_c * 1.010:
                        seen_sigs.add(sig)
                        discovered.append((cv, xm, ym))
            bound_val = float(model.ObjBound) if model.SolCount > 0 else 0.0
            if lb_c is not None:
                model.remove(lb_c)
                model.update()
            print(
                f"[compact_global:{instance.name}] Fin {label} "
                f"(t={time.perf_counter()-t0:.0f}s, bound={bound_val:,.0f}, best={cur_c:,.0f})",
                flush=True,
            )

        # Phase A : Local Branching K=18 sur sous-graphe ultra-compact (~950 routes)
        rem = deadline - time.perf_counter()
        if rem > 45.0:
            _run_mip("COMPACT_LB_K18", 18, True, min(110.0, rem * 0.40), seed + 11)

        # Phase B : Cold-Start sans MIPStart (NoRelHeurTime) sur sous-graphe ultra-compact
        rem = deadline - time.perf_counter()
        if rem > 45.0:
            _run_mip("COMPACT_COLD", None, False, min(100.0, rem * 0.45), seed + 29)

        # Phase C : Polissage profond Exact-XY sans troncature (tl=20s) sur les hubs critiques
        reutil_sites = sorted(
            [t for t in range(instance.num_sites) if int(instance.site_reutil[t]) > 0],
            key=lambda t: int(instance.site_reutil[t]),
            reverse=True,
        )
        site_flows: dict[int, list[int]] = defaultdict(list)
        for fid in range(instance.num_flows):
            site_flows[int(instance.flow_t_dep[fid])].append(fid)
            ta = int(instance.flow_t_arr[fid])
            if ta != int(instance.flow_t_dep[fid]):
                site_flows[ta].append(fid)

        hub_win = 22 if instance.num_scenarios >= 35 else (32 if instance.num_scenarios <= 20 else 28)
        while deadline - time.perf_counter() > 14.0:
            rel, rc = manager.load_best_with_cost()
            if rel is not None and rc < cur_c - 0.5:
                cur_x, cur_y, cur_c = dict(rel.x), dict(rel.y), float(rc)
            h_pair = rng.choice(reutil_sites, size=2, replace=False)
            pool = list({f for th in h_pair for f in site_flows[int(th)]})
            if len(pool) > hub_win:
                pool = rng.choice(pool, size=hub_win, replace=False).tolist()
            xm, ym, mip_o = _solve_untruncated_window(
                instance,
                cur_x,
                cur_y,
                free_flows=set(pool),
                env=env,
                time_limit=min(22.0, deadline - time.perf_counter() - 2.0),
                threads=threads,
                seed=seed + int(rng.integers(1, 5000)),
            )
            if xm is not None and ym is not None:
                cand = Solution(x=xm, y=ym)
                chk = manager.adapter.check_solution(instance, cand)
                if chk.feasible and chk.cost < cur_c - 0.5:
                    gain = cur_c - float(chk.cost)
                    cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                    acc, _ = manager.submit(cand, solver_name="compact_global_explorer")
                    tag = " *** RECORD ***" if acc else ""
                    print(
                        f"[compact_global:{instance.name}] DEEP_HUB_{int(h_pair[0])}_{int(h_pair[1])} "
                        f"-> {cur_c:,.0f} (-{gain:,.0f}) [mip={mip_o:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                        flush=True,
                    )
    finally:
        model.dispose()
        env.dispose()
