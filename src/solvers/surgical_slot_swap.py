"""Chirurgie Exact-XY des contrats fantômes et rotation des slots max_sites (KIRO 2026).

Exploite une structure critique observée sur les meilleures solutions :
- Presque toutes les compagnies actives sont saturées à ``sites_used == max_sites``,
  alors qu'elles paient plusieurs contrats fantômes de ``1 à 50 TEU`` (backups de
  survie à 160–297 k$ de frais fixes qui bloquent un slot ``max_sites`` !).
- Les fenêtres LNS de 75–90 flux sont trop grosses pour que Gurobi découvre ce
  double swap en 30 s. Ce solveur utilise des **fenêtres chirurgicales de 30–42 flux**
  dans le modèle 100 % EXACT ``(u, x, y, e0)`` (splits extérieurs libres, zéro écart
  MIP vs checker), résolues quasi-exactement en 15–24 s :
  1. ``GHOST_KILLER`` : pour chaque contrat ``(m, t)`` de faible volume (trié par
     ``fixed_cost / vol`` décroissant), libère ses flux + les top flux SPOT/chers
     atteignables par ``m`` + voisins sur ``t`` (essaie libre puis ``ban_mt={(m,t)}``).
  2. ``SLOT_ROTATION`` : pour chaque compagnie saturée ``m``, cible ses 3 plus petits
     sites + les top flux SPOT atteignables par ``m``.
  3. ``REUSE_HUB_SURGERY`` : optimise site par site les flux touchant chacun des
     14 sites ``reutil > 0``.
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.exact_xy_lns import _solve_exact_xy_window


def _carrier_contract_stats(
    instance: Instance, cur_x: dict[int, int]
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], set[int]]]:
    """Volume nominal et ensemble de flux par contrat ``(m, t)`` hors SPOT."""
    spot_m = instance.spot_carrier_id
    vol_mt: dict[tuple[int, int], int] = defaultdict(int)
    flows_mt: dict[tuple[int, int], set[int]] = defaultdict(set)
    for r, q in cur_x.items():
        if q <= 0:
            continue
        m = int(instance.route_carrier[r])
        if m == spot_m:
            continue
        fid = int(instance.route_flow[r])
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        vol_mt[(m, td)] += q
        flows_mt[(m, td)].add(fid)
        if ta != td:
            vol_mt[(m, ta)] += q
            flows_mt[(m, ta)].add(fid)
    return vol_mt, flows_mt


def _ghost_window_flows(
    instance: Instance,
    cur_x: dict[int, int],
    m: int,
    t_old: int,
    flows_mt: dict[tuple[int, int], set[int]],
    target: int = 36,
) -> set[int]:
    """Fenêtre chirurgicale : flux de ``(m, t_old)`` + top flux SPOT/chers atteignables par ``m`` + voisins de ``t_old``."""
    spot_m = instance.spot_carrier_id
    free_f: set[int] = set(flows_mt.get((m, t_old), set()))

    # 1. Top flux utilisant SPOT (ou chers) qui ont une route sur m (prêts à prendre le slot libéré !)
    spot_cands: list[tuple[int, int]] = []
    other_t_cands: list[tuple[int, int]] = []
    for fid in range(instance.num_flows):
        if fid in free_f:
            continue
        rs = instance.flow_routes[fid]
        has_m = any(int(instance.route_carrier[int(r)]) == m for r in rs)
        uses_spot = any(
            cur_x.get(int(r), 0) > 0 and int(instance.route_carrier[int(r)]) == spot_m
            for r in rs
        )
        touches_t = (int(instance.flow_t_dep[fid]) == t_old) or (int(instance.flow_t_arr[fid]) == t_old)
        nf = int(instance.flow_n[fid])
        if has_m and uses_spot:
            spot_cands.append((nf * 3, fid))
        elif touches_t:
            other_t_cands.append((nf * 2, fid))
        elif has_m:
            spot_cands.append((nf, fid))

    spot_cands.sort(reverse=True)
    other_t_cands.sort(reverse=True)

    # Ajoute d'abord jusqu'à 10 voisins de t_old (pour réabsorber le backup de (m, t_old) sans nouveau contrat)
    for _, fid in other_t_cands[:10]:
        free_f.add(fid)
        if len(free_f) >= target:
            return free_f

    # Complète avec les plus gros flux SPOT/candidats de m
    for _, fid in spot_cands:
        free_f.add(fid)
        if len(free_f) >= target:
            break
    return free_f


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
) -> None:
    """Exécute la chirurgie Exact-XY des contrats fantômes, rotations de slots et hubs réutil."""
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
        cur_x, cur_y, cur_c = dict(cur_sol.x), dict(cur_sol.y), float(cur_cost)
        spot_m = instance.spot_carrier_id

        def _sync() -> None:
            nonlocal cur_x, cur_y, cur_c
            rel, rc = manager.load_best_with_cost()
            if rel is not None and rc < cur_c - 1.0:
                cur_x, cur_y, cur_c = dict(rel.x), dict(rel.y), float(rc)

        def _try_window(
            label: str,
            free_f: set[int],
            ban_mt: set[tuple[int, int]] | None = None,
            tl: float = 22.0,
        ) -> bool:
            nonlocal cur_x, cur_y, cur_c
            rem = deadline - time.perf_counter()
            if rem <= 8.0 or not free_f:
                return False
            _sync()
            xm, ym, mip_obj = _solve_exact_xy_window(
                instance,
                cur_x,
                cur_y,
                free_flows=free_f,
                env=env,
                ban_mt=ban_mt,
                time_limit=min(tl, rem - 2.0),
                threads=threads,
                seed=seed + int(rng.integers(1, 2000)),
            )
            if xm is None or ym is None:
                return False
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible and chk.cost < cur_c - 1.0:
                gain = cur_c - float(chk.cost)
                cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                acc, _ = manager.submit(cand, solver_name="surgical_slot_swap")
                tag = " *** RECORD ***" if acc else ""
                print(
                    f"[surgical:{instance.name}] {label:26s} -> {cur_c:,.0f} (-{gain:,.0f}) "
                    f"[mip={mip_obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                    flush=True,
                )
                return True
            return False

        # =====================================================================
        # PASSE 1 : GHOST_KILLER sur chaque contrat < 180 TEU (du pire ratio $/TEU au meilleur)
        # =====================================================================
        vol_mt, flows_mt = _carrier_contract_stats(instance, cur_x)
        ghosts = sorted(
            (
                float(instance.carrier_fixed_cost[m]) / float(max(1, v)),
                v,
                m,
                t,
            )
            for (m, t), v in vol_mt.items()
            if 0 < v < 180
        )
        ghosts.reverse()

        for _, v_init, m, t_old in ghosts:
            if deadline - time.perf_counter() <= 20.0:
                break
            # Re-vérifie que le contrat existe encore dans cur_x
            vol_now, flows_now = _carrier_contract_stats(instance, cur_x)
            if vol_now.get((m, t_old), 0) == 0:
                continue
            cn = instance.data["carriers"][m]["name"].replace("CARRIER_", "")
            wf = _ghost_window_flows(instance, cur_x, m, t_old, flows_now, target=38)
            # 1a. Fenêtre libre (avec MIPStart) : peut éliminer (m, t_old) ET échanger le slot !
            improved = _try_window(f"GHOST_FREE({cn},t{t_old},{v_init}t)", wf, ban_mt=None, tl=20.0)
            # 1b. Si non éliminé, force l'interdiction stricte ban_mt={(m, t_old)} sur 42 flux !
            if not improved and deadline - time.perf_counter() > 25.0:
                wf_ban = _ghost_window_flows(instance, cur_x, m, t_old, flows_now, target=44)
                _try_window(f"GHOST_BAN({cn},t{t_old},{v_init}t)", wf_ban, ban_mt={(m, t_old)}, tl=22.0)

        # =====================================================================
        # PASSE 2 : SLOT_ROTATION par compagnie (2-3 plus petits sites + top SPOT)
        # =====================================================================
        reg_carriers = [m for m in range(instance.num_carriers) if m != spot_m]
        for m in reg_carriers:
            if deadline - time.perf_counter() <= 20.0:
                break
            vol_now, flows_now = _carrier_contract_stats(instance, cur_x)
            m_sites = sorted((v, t) for (cm, t), v in vol_now.items() if cm == m and v > 0)
            if len(m_sites) < 3:
                continue
            cn = instance.data["carriers"][m]["name"].replace("CARRIER_", "")
            free_f: set[int] = set()
            for _, t_s in m_sites[:3]:
                free_f.update(flows_now.get((m, t_s), set()))
            # Complète avec les top flux SPOT atteignables par m jusqu'à 42 flux
            cands = sorted(
                (
                    int(instance.flow_n[fid]) * (3 if any(cur_x.get(int(r), 0) > 0 and int(instance.route_carrier[int(r)]) == spot_m for r in instance.flow_routes[fid]) else 1),
                    fid,
                )
                for fid in range(instance.num_flows)
                if fid not in free_f and any(int(instance.route_carrier[int(r)]) == m for r in instance.flow_routes[fid])
            )
            cands.reverse()
            for _, fid in cands:
                free_f.add(fid)
                if len(free_f) >= 42:
                    break
            _try_window(f"SLOT_ROT_{cn}({len(free_f)}f)", free_f, ban_mt=None, tl=24.0)

        # =====================================================================
        # PASSE 3 : REUSE_HUB_SURGERY (site par site sur les 14 sites reutil > 0)
        # =====================================================================
        reutil_sites = sorted(
            (int(instance.site_reutil[t]), t)
            for t in range(instance.num_sites)
            if int(instance.site_reutil[t]) > 0
        )
        reutil_sites.reverse()
        for cap, t_hub in reutil_sites:
            if deadline - time.perf_counter() <= 18.0:
                break
            hub_flows = [
                fid for fid in range(instance.num_flows)
                if int(instance.flow_t_dep[fid]) == t_hub or int(instance.flow_t_arr[fid]) == t_hub
            ]
            if not hub_flows:
                continue
            hub_flows.sort(key=lambda f: int(instance.flow_n[f]), reverse=True)
            free_h = set(hub_flows[:38])
            _try_window(f"HUB_t{t_hub}({len(free_h)}f,cap={cap})", free_h, ban_mt=None, tl=20.0)
    finally:
        env.dispose()
