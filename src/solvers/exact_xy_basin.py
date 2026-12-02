"""Basin-Hopping & Contract-Swap 100 % Exact (u, x, y, e0) sous Gurobi (KIRO 2026).

Complète ``exact_xy_lns.py`` pour franchir les barrières de bassins sur ``alliances``,
``strikes`` et ``reliability`` :
1. **``EXACT_XY_CONTRACT_SWAP``** : libère 80–95 flux autour de paires de compagnies
   complémentaires + flux SPOT avec tous les splits ``x`` des 213 flux libres et la
   matrice exacte ``y[r1, r2]`` sur tous les scénarios.
2. **``EXACT_XY_BASIN_HOP``** : applique un kick structurel exact (purge simultanée
   de 6–10 contrats ``< 220 TEU``, ou ouverture/fermeture d'une compagnie dormante/
   marginale), accepte temporairement jusqu'à ``+1.6 %``, puis enchaîne une descente
   multi-passes Exact-XY (``EXACT_OPEN_E0`` → ``EXACT_REUSE`` → ``EXACT_SPOT`` →
   ``EXACT_WORST``) dans le nouveau bassin.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import _spot_and_neighbor_flows
from src.solvers.exact_xy_lns import _solve_exact_xy_window
from src.solvers.finisher import _bottleneck_port_flows
from src.solvers.pair_basin_mip import (
    _reuse_hub_flows,
    _tiny_contracts,
    _worst_net_flows,
)


def _carrier_pairs_for(instance: Instance) -> list[tuple[int, int]]:
    """Renvoie les paires de compagnies stratégiques à libérer conjointement."""
    spot_m = instance.spot_carrier_id
    by_name = {
        c["name"]: int(c["id"])
        for c in instance.data["carriers"]
        if int(c["id"]) != spot_m
    }
    if instance.name == "reliability":
        names = [
            ("CARRIER_G", "CARRIER_E"),
            ("CARRIER_G", "CARRIER_I"),
            ("CARRIER_E", "CARRIER_F"),
            ("CARRIER_B", "CARRIER_H"),
            ("CARRIER_F", "CARRIER_I"),
        ]
    elif instance.name == "strikes":
        names = [
            ("CARRIER_H", "CARRIER_I"),
            ("CARRIER_H", "CARRIER_E"),
            ("CARRIER_H", "CARRIER_G"),
            ("CARRIER_E", "CARRIER_F"),
            ("CARRIER_B", "CARRIER_G"),
        ]
    else:
        names = [
            ("CARRIER_C", "CARRIER_I"),
            ("CARRIER_D", "CARRIER_I"),
            ("CARRIER_E", "CARRIER_G"),
            ("CARRIER_A", "CARRIER_B"),
            ("CARRIER_F", "CARRIER_H"),
        ]
    return [(by_name[a], by_name[b]) for a, b in names if a in by_name and b in by_name]


def _pair_swap_flows(
    instance: Instance,
    cur_x: dict[int, int],
    m1: int,
    m2: int,
    target: int = 84,
) -> set[int]:
    """Sélectionne les flux les plus porteurs touchant ``{m1, m2}`` + flux SPOT."""
    spot_m = instance.spot_carrier_id
    sel_m = {m1, m2, spot_m}
    touched: list[tuple[int, int]] = []
    seen: set[int] = set()
    for r, q in cur_x.items():
        if q > 0 and int(instance.route_carrier[r]) in sel_m:
            fid = int(instance.route_flow[r])
            if fid not in seen:
                seen.add(fid)
                bonus = 2 if int(instance.route_carrier[r]) == spot_m else 1
                touched.append((int(instance.flow_n[fid]) * bonus, fid))
    touched.sort(reverse=True)
    res = {fid for _, fid in touched[:target]}
    if len(res) < target:
        for fid in _spot_and_neighbor_flows(instance, cur_x, target):
            res.add(fid)
            if len(res) >= target:
                break
    return res


def _build_kicks(instance: Instance, cur_x: dict[int, int]) -> list[tuple[str, set[tuple[int, int]] | None, dict[int, int] | None]]:
    """Construit la séquence de kicks structurels adaptés à chaque instance."""
    by_name = {c["name"]: int(c["id"]) for c in instance.data["carriers"]}
    tiny = _tiny_contracts(instance, cur_x, thresh=220)
    kicks: list[tuple[str, set[tuple[int, int]] | None, dict[int, int] | None]] = []

    if len(tiny) >= 6:
        kicks.append(("KICK_PURGE_8TINY", {k for _, k in tiny[: min(8, len(tiny))]}, None))
    if len(tiny) >= 12:
        kicks.append(("KICK_PURGE_MID6", {k for _, k in tiny[4:10]}, None))

    if instance.name == "alliances":
        kicks.append(("KICK_OFF_C", None, {by_name["CARRIER_C"]: 0}))
        kicks.append(("KICK_OFF_D", None, {by_name["CARRIER_D"]: 0}))
    elif instance.name == "strikes":
        kicks.append(("KICK_ON_C", None, {by_name["CARRIER_C"]: 1}))
        kicks.append(("KICK_ON_A", None, {by_name["CARRIER_A"]: 1}))
    elif instance.name == "reliability":
        kicks.append(("KICK_ON_C", None, {by_name["CARRIER_C"]: 1}))
        kicks.append(("KICK_OFF_B", None, {by_name["CARRIER_B"]: 0}))
    return kicks


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
) -> None:
    """Enchaîne Contract-Swap Exact-XY et Basin-Hopping Exact-XY (Gurobi 100 % exact)."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 8

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        global_x = dict(cur_sol.x)
        global_y = dict(cur_sol.y)
        global_c = float(cur_cost)

        def _eval_submit(
            label: str,
            xm: dict[int, int] | None,
            ym: dict[tuple[int, int], int] | None,
            mip_obj: float,
            ref_c: float,
            temp_tol: float = 0.0,
        ) -> tuple[bool, dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
            nonlocal global_x, global_y, global_c
            if xm is None or ym is None:
                return False, None, None, float("inf")
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if not chk.feasible:
                return False, None, None, float("inf")
            c_val = float(chk.cost)
            if c_val < global_c - 1.0:
                gain = global_c - c_val
                global_x, global_y, global_c = dict(xm), dict(ym), c_val
                acc, _ = manager.submit(cand, solver_name="exact_xy_basin")
                tag = " *** RECORD ***" if acc else ""
                print(
                    f"[exact_xy_basin:{instance.name}] {label:24s} -> {c_val:,.0f} (-{gain:,.0f}) "
                    f"[mip={mip_obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                    flush=True,
                )
                return True, xm, ym, c_val
            if c_val < ref_c - 1.0:
                print(
                    f"[exact_xy_basin:{instance.name}] {label:24s} -> {c_val:,.0f} "
                    f"(bassin -{ref_c - c_val:,.0f}, t={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
                return True, xm, ym, c_val
            if temp_tol > 0.0 and c_val <= global_c * (1.0 + temp_tol):
                print(
                    f"[exact_xy_basin:{instance.name}] {label:24s} -> {c_val:,.0f} "
                    f"(kick +{c_val - global_c:,.0f}, t={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
                return True, xm, ym, c_val
            return False, None, None, c_val

        # =====================================================================
        # PHASE 1 : Contract-Swap Exact-XY sur les paires de compagnies stratégiques
        # =====================================================================
        pairs = _carrier_pairs_for(instance)
        phase1_end = t0 + time_limit * 0.48
        for idx, (m1, m2) in enumerate(pairs):
            rem = phase1_end - time.perf_counter()
            if rem <= 15.0:
                break
            reloaded, r_cost = manager.load_best_with_cost()
            if reloaded is not None and r_cost < global_c - 1.0:
                global_x, global_y, global_c = dict(reloaded.x), dict(reloaded.y), float(r_cost)

            n1 = instance.data["carriers"][m1]["name"].replace("CARRIER_", "")
            n2 = instance.data["carriers"][m2]["name"].replace("CARRIER_", "")
            free_f = _pair_swap_flows(instance, global_x, m1, m2, target=82)
            xm, ym, mip_obj = _solve_exact_xy_window(
                instance,
                global_x,
                global_y,
                free_flows=free_f,
                env=env,
                time_limit=min(32.0, rem - 2.0),
                threads=threads,
                seed=seed + 19 * idx,
            )
            _eval_submit(f"SWAP_{n1}_{n2}({len(free_f)})", xm, ym, mip_obj, global_c)

        # =====================================================================
        # PHASE 2 : Basin-Hopping Exact-XY (Kick structurel + Descente 4 passes)
        # =====================================================================
        kicks = _build_kicks(instance, global_x)
        for k_idx, (k_name, ban_mt, force_w) in enumerate(kicks):
            rem = deadline - time.perf_counter()
            if rem <= 45.0:
                break
            reloaded, r_cost = manager.load_best_with_cost()
            if reloaded is not None and r_cost < global_c - 1.0:
                global_x, global_y, global_c = dict(reloaded.x), dict(reloaded.y), float(r_cost)

            free_k: set[int] = set()
            if ban_mt:
                for r, q in global_x.items():
                    if q > 0:
                        m = int(instance.route_carrier[r])
                        if (m, int(instance.route_t_dep[r])) in ban_mt or (m, int(instance.route_t_arr[r])) in ban_mt:
                            free_k.add(int(instance.route_flow[r]))
            if force_w:
                for m_f in force_w:
                    for fid in range(instance.num_flows):
                        if any(int(instance.route_carrier[int(r)]) == m_f for r in instance.flow_routes[fid]):
                            free_k.add(fid)
                            if len(free_k) >= 70:
                                break
            for fid in _spot_and_neighbor_flows(instance, global_x, 90):
                free_k.add(fid)
                if len(free_k) >= 90:
                    break

            xm, ym, mip_obj = _solve_exact_xy_window(
                instance,
                global_x,
                global_y,
                free_flows=free_k,
                env=env,
                ban_mt=ban_mt,
                force_w=force_w,
                time_limit=min(32.0, rem * 0.30),
                threads=threads,
                seed=seed + 101 * k_idx,
            )
            ok, bx, by, bc = _eval_submit(k_name, xm, ym, mip_obj, global_c, temp_tol=0.016)
            if not ok or bx is None or by is None:
                continue

            # Descente profonde 4 passes Exact-XY dans le nouveau bassin
            steps_spec = (
                ("OPEN_E0", lambda x, y: set(_reuse_hub_flows(instance, x, y, 100)), True, 26.0),
                ("REUSE", lambda x, y: set(_reuse_hub_flows(instance, x, y, 74)), False, 26.0),
                ("SPOT", lambda x, y: set(_spot_and_neighbor_flows(instance, x, 74)), False, 26.0),
                ("WORST", lambda x, y: set(_worst_net_flows(instance, x, y, 74)), False, 26.0),
                ("PORTS", lambda x, y: set(_bottleneck_port_flows(instance, x)[:74]), False, 24.0),
            )
            for s_idx, (sname, f_fn, fix_e0, stl) in enumerate(steps_spec):
                rem2 = deadline - time.perf_counter()
                if rem2 <= 12.0:
                    break
                xm2, ym2, mip2 = _solve_exact_xy_window(
                    instance,
                    bx,
                    by,
                    free_flows=f_fn(bx, by),
                    env=env,
                    fix_other_e0=fix_e0,
                    time_limit=min(stl, rem2 - 2.0),
                    threads=threads,
                    seed=seed + 101 * k_idx + 7 * s_idx,
                )
                ok2, nx, ny, nc = _eval_submit(f"{k_name}/{sname}", xm2, ym2, mip2, bc)
                if ok2 and nx is not None and ny is not None:
                    bx, by, bc = nx, ny, nc
    finally:
        env.dispose()
