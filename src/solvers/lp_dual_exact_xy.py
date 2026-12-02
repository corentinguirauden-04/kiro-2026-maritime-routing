"""LNS 100 % Exact (u, x, y, e0) guidé par le LP Global & Dualité (KIRO 2026).

Exploite directement la solution de la relaxation LP globale (4 407 routes, Barrier)
pour guider les fenêtres 100 % exactes ``(u, x, y, e0)`` sans aucun écart MIP/checker :
1. **X-Ray LP Global** : extrait ``(x_lp, u_lp, e0_lp, w_lp)`` et classe :
   - les flux à plus fort désaccord de coût ``incumbent - LP`` ;
   - les contrats actifs ``(m, t)`` que le LP global ferme (``e0_lp < 0.05``) ;
   - les contrats inactifs que le LP global ouvre fortement (``e0_lp > 0.70``) ;
   - les compagnies actives à faible poids LP ``w_lp[m]`` (candidates à fermeture).
2. **Enrichissement des routes candidates** : inclut systématiquement dans la fenêtre
   toutes les routes actives du LP global (``x_lp[r] > 1e-3``) en plus des routes
   à coût unitaire faible, levant l'angle mort de la troncature myope à 16 routes.
3. **Opérateurs 100 % Exacts ``(u, x, y, e0)`` (splits extérieurs libres)** :
   - ``LP_DISAGREE`` : 78 flux de plus fort écart LP vs Incumbent ;
   - ``LP_OPEN_CLUSTER`` : 78 flux autour des contrats ``e0_lp > 0.70`` manquants ;
   - ``LP_PRUNE_ZERO(k)`` : purge progressive (3 → 5 → 7) des contrats actifs à ``e0_lp < 0.05`` ;
   - ``LP_CLOSE_WEAK_CARRIER`` : fermeture guidée par le LP de la compagnie la plus faible
     suivie d'une descente 4 passes Exact-XY.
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
    _spot_and_neighbor_flows,
    build_exact_diff_model,
)
from src.solvers.exact_xy_lns import _solve_exact_xy_window
from src.solvers.finisher import (
    _add_tight_e_links,
    _bottleneck_port_flows,
    solve_exact_reuse_gurobi,
)
from src.solvers.pair_basin_mip import _reuse_hub_flows, _worst_net_flows


def _solve_global_lp_xray(
    instance: Instance, threads: int = 8
) -> tuple[float, dict[int, float], dict[tuple[int, int], float], dict[int, float]]:
    """Résout le Diff-LP global sur les 4 407 routes et renvoie ``(obj, x_lp, e0_lp, w_lp)``."""
    from gurobipy import GRB

    m_lp, h_lp = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=set()
    )
    try:
        for v in m_lp.getVars():
            if v.VType != GRB.CONTINUOUS:
                v.VType = GRB.CONTINUOUS
        m_lp.Params.OutputFlag = 0
        m_lp.Params.Method = 2
        m_lp.Params.Crossover = 0
        m_lp.Params.BarConvTol = 1e-4
        m_lp.Params.Threads = threads
        m_lp.optimize()
        if m_lp.SolCount <= 0:
            return 0.0, {}, {}, {}
        lp_obj = float(m_lp.ObjVal)
        x_lp = {r: float(h_lp["x"][r].X) for r in h_lp["routes"] if float(h_lp["x"][r].X) > 1e-3}
        e0_lp = {k: float(v.X) for k, v in h_lp["e0"].items()}
        w_lp = {m: float(v.X) for m, v in h_lp["w_nom"].items()}
        return lp_obj, x_lp, e0_lp, w_lp
    finally:
        m_lp.dispose()


def _solve_lp_enriched_exact_xy(
    instance: Instance,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    free_flows: set[int],
    x_lp: dict[int, float],
    env: Any,
    ban_mt: set[tuple[int, int]] | None = None,
    force_w: dict[int, int] | None = None,
    fix_other_e0: bool = False,
    time_limit: float = 30.0,
    threads: int = 8,
    seed: int = 42,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
    """Résout la fenêtre Exact-XY en injectant obligatoirement les routes actives du LP global."""
    # Enrichit temporairement _select_window_routes via monkey-patch local sûr
    import src.solvers.exact_xy_lns as exy

    orig_sel = exy._select_window_routes

    def _enriched_sel(inst: Instance, cx: dict[int, int], ff: set[int], max_routes_per_free_flow: int = 16) -> set[int]:
        allowed = orig_sel(inst, cx, ff, max_routes_per_free_flow=max_routes_per_free_flow)
        # Ajoute TOUTES les routes du LP global touchant les flux libres (zéro angle mort !)
        for r, q_lp in x_lp.items():
            if q_lp > 1e-2 and int(inst.route_flow[r]) in ff:
                allowed.add(int(r))
        return allowed

    exy._select_window_routes = _enriched_sel
    try:
        return _solve_exact_xy_window(
            instance,
            cur_x,
            cur_y,
            free_flows=free_flows,
            env=env,
            ban_mt=ban_mt,
            force_w=force_w,
            fix_other_e0=fix_other_e0,
            time_limit=time_limit,
            threads=threads,
            seed=seed,
        )
    finally:
        exy._select_window_routes = orig_sel


def _rank_lp_disagreement_flows(
    instance: Instance,
    cur_x: dict[int, int],
    x_lp: dict[int, float],
) -> list[int]:
    """Classe les flux par économie potentielle ``coût_incumbent(f) - coût_LP(f)`` + divergence de support."""
    cur_cost_f = np.zeros(instance.num_flows, dtype=np.float64)
    lp_cost_f = np.zeros(instance.num_flows, dtype=np.float64)
    cur_r_by_f: dict[int, set[int]] = defaultdict(set)
    lp_r_by_f: dict[int, set[int]] = defaultdict(set)

    for r, q in cur_x.items():
        if q > 0:
            fid = int(instance.route_flow[r])
            cur_cost_f[fid] += float(q) * float(instance.route_unit_cost[r])
            cur_r_by_f[fid].add(int(r))

    for r, q_lp in x_lp.items():
        if q_lp > 1e-2:
            fid = int(instance.route_flow[r])
            lp_cost_f[fid] += q_lp * float(instance.route_unit_cost[r])
            lp_r_by_f[fid].add(int(r))

    scored: list[tuple[float, int]] = []
    for fid in range(instance.num_flows):
        diff = cur_cost_f[fid] - lp_cost_f[fid]
        # Bonus si le LP utilise un support de routes différent de l'incumbent
        sym_diff = len(cur_r_by_f[fid] ^ lp_r_by_f[fid])
        score = diff + 15_000.0 * float(sym_diff)
        scored.append((score, fid))
    scored.sort(reverse=True)
    return [fid for _, fid in scored]


def _lp_zero_active_contracts(
    instance: Instance,
    cur_x: dict[int, int],
    e0_lp: dict[tuple[int, int], float],
) -> list[tuple[float, int, tuple[int, int]]]:
    """Contrats actifs ``(m, t)`` que le LP global ferme (triés par ``e0_lp`` puis volume)."""
    spot_m = instance.spot_carrier_id
    vol_mt: dict[tuple[int, int], int] = defaultdict(int)
    for r, q in cur_x.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
                vol_mt[(m, td)] += q
                if ta != td:
                    vol_mt[(m, ta)] += q
    res: list[tuple[float, int, tuple[int, int]]] = []
    for k, v in vol_mt.items():
        if v > 0:
            res.append((e0_lp.get(k, 0.0), v, k))
    res.sort(key=lambda item: (item[0], item[1]))
    return res


def _lp_missing_strong_contracts(
    instance: Instance,
    cur_x: dict[int, int],
    e0_lp: dict[tuple[int, int], float],
) -> list[tuple[float, tuple[int, int]]]:
    """Contrats inactifs dans l'incumbent mais fortement ouverts dans le LP (``e0_lp > 0.5``)."""
    act = _active_mt_set(instance, cur_x)
    missing = [
        (val, k)
        for k, val in e0_lp.items()
        if k not in act and val > 0.45
    ]
    missing.sort(reverse=True)
    return missing


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 300.0,
    seed: int = 42,
) -> None:
    """Exécute la recherche LNS 100 % Exacte guidée par X-Ray LP global."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 8

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    global_x = dict(cur_sol.x)
    global_y = dict(cur_sol.y)
    global_c = float(cur_cost)

    # 1. X-Ray LP Global (4 407 routes)
    t_lp = time.perf_counter()
    lp_obj, x_lp, e0_lp, w_lp = _solve_global_lp_xray(instance, threads=threads)
    spot_m = instance.spot_carrier_id
    c_vol = np.zeros(instance.num_carriers, dtype=np.int64)
    for r, q in global_x.items():
        if q > 0:
            c_vol[int(instance.route_carrier[r])] += q
    zero_mt = _lp_zero_active_contracts(instance, global_x, e0_lp)
    miss_mt = _lp_missing_strong_contracts(instance, global_x, e0_lp)
    weak_carriers = sorted(
        (
            w_lp.get(m, 0.0),
            int(c_vol[m]),
            m,
        )
        for m in range(instance.num_carriers)
        if m != spot_m and c_vol[m] > 0
    )
    print(
        f"[lp_dual_xy:{instance.name}] X-Ray LP={lp_obj:,.0f} ({time.perf_counter()-t_lp:.1f}s) | "
        f"zero_mt(<0.05)={sum(1 for v,_,_ in zero_mt if v < 0.05)} | "
        f"missing_strong(>0.45)={len(miss_mt)} | weakest_c="
        + ", ".join(
            f"{instance.data['carriers'][m]['name'].replace('CARRIER_','')}(w_lp={wl:.2f},v={cv})"
            for wl, cv, m in weak_carriers[:4]
        ),
        flush=True,
    )

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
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
                acc, _ = manager.submit(cand, solver_name="lp_dual_exact_xy")
                tag = " *** RECORD ***" if acc else ""
                print(
                    f"[lp_dual_xy:{instance.name}] {label:24s} -> {c_val:,.0f} (-{gain:,.0f}) "
                    f"[mip={mip_obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                    flush=True,
                )
                return True, xm, ym, c_val
            if c_val < ref_c - 1.0:
                print(
                    f"[lp_dual_xy:{instance.name}] {label:24s} -> {c_val:,.0f} "
                    f"(bassin -{ref_c - c_val:,.0f}, t={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
                return True, xm, ym, c_val
            if temp_tol > 0.0 and c_val <= global_c * (1.0 + temp_tol):
                print(
                    f"[lp_dual_xy:{instance.name}] {label:24s} -> {c_val:,.0f} "
                    f"(kick +{c_val - global_c:,.0f}, t={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
                return True, xm, ym, c_val
            return False, None, None, c_val

        def _sync_best() -> None:
            nonlocal global_x, global_y, global_c
            rel, rc = manager.load_best_with_cost()
            if rel is not None and rc < global_c - 1.0:
                global_x, global_y, global_c = dict(rel.x), dict(rel.y), float(rc)

        def _descend_basin(prefix: str, bx: dict[int, int], by: dict[tuple[int, int], int], bc: float) -> None:
            for s_idx, (sname, f_fn, fix_e0, stl) in enumerate((
                ("OPEN_E0", lambda x, y: set(_reuse_hub_flows(instance, x, y, 100)), True, 26.0),
                ("LP_DIFF", lambda x, y: set(_rank_lp_disagreement_flows(instance, x, x_lp)[:76]), False, 28.0),
                ("REUSE", lambda x, y: set(_reuse_hub_flows(instance, x, y, 74)), False, 26.0),
                ("SPOT", lambda x, y: set(_spot_and_neighbor_flows(instance, x, 74)), False, 26.0),
                ("WORST", lambda x, y: set(_worst_net_flows(instance, x, y, 74)), False, 24.0),
            )):
                rem2 = deadline - time.perf_counter()
                if rem2 <= 12.0:
                    break
                xm2, ym2, mip2 = _solve_lp_enriched_exact_xy(
                    instance, bx, by,
                    free_flows=f_fn(bx, by),
                    x_lp=x_lp,
                    env=env,
                    fix_other_e0=fix_e0,
                    time_limit=min(stl, rem2 - 2.0),
                    threads=threads,
                    seed=seed + 31 * s_idx + int(rng.integers(1, 500)),
                )
                ok2, nx, ny, nc = _eval_submit(f"{prefix}/{sname}", xm2, ym2, mip2, bc)
                if ok2 and nx is not None and ny is not None:
                    bx, by, bc = nx, ny, nc

        # =====================================================================
        # OPÉRATEUR 1 : Fenêtres de désaccord LP vs Incumbent (routes LP incluses)
        # =====================================================================
        ranked_diff = _rank_lp_disagreement_flows(instance, global_x, x_lp)
        for win_label, f_slice in (
            ("LP_DISAGREE_TOP76", ranked_diff[:76]),
            ("LP_DISAGREE_MID76", ranked_diff[25:101]),
            ("LP_DISAGREE_MIX80", ranked_diff[:40] + _spot_and_neighbor_flows(instance, global_x, 60)[:40]),
        ):
            rem = deadline - time.perf_counter()
            if rem <= 20.0:
                break
            _sync_best()
            xm, ym, mip_obj = _solve_lp_enriched_exact_xy(
                instance, global_x, global_y,
                free_flows=set(f_slice),
                x_lp=x_lp,
                env=env,
                time_limit=min(32.0, rem - 2.0),
                threads=threads,
                seed=seed + int(rng.integers(1, 1000)),
            )
            _eval_submit(win_label, xm, ym, mip_obj, global_c)

        # =====================================================================
        # OPÉRATEUR 2 : Ouvrir un cluster de contrats forts du LP manquants
        # =====================================================================
        if miss_mt and deadline - time.perf_counter() > 30.0:
            _sync_best()
            top_miss = {k for _, k in miss_mt[:10]}
            f_miss = {
                int(instance.route_flow[r])
                for r, q_lp in x_lp.items()
                if q_lp > 1e-2
                and (
                    (int(instance.route_carrier[r]), int(instance.route_t_dep[r])) in top_miss
                    or (int(instance.route_carrier[r]), int(instance.route_t_arr[r])) in top_miss
                )
            }
            for fid in ranked_diff:
                if len(f_miss) >= 82:
                    break
                f_miss.add(fid)
            xm, ym, mip_obj = _solve_lp_enriched_exact_xy(
                instance, global_x, global_y,
                free_flows=f_miss,
                x_lp=x_lp,
                env=env,
                time_limit=min(34.0, deadline - time.perf_counter() - 2.0),
                threads=threads,
                seed=seed + 111,
            )
            _eval_submit(f"LP_OPEN_CLUSTER({len(f_miss)})", xm, ym, mip_obj, global_c)

        # =====================================================================
        # OPÉRATEUR 3 : Purge progressive (3 -> 5 -> 7) des contrats actifs à e0_lp < 0.05
        # =====================================================================
        for k_ban in (3, 5, 7):
            rem = deadline - time.perf_counter()
            if rem <= 45.0:
                break
            _sync_best()
            cur_zeros = _lp_zero_active_contracts(instance, global_x, e0_lp)
            cands_ban = [k for val, _, k in cur_zeros if val < 0.08][:k_ban]
            if not cands_ban:
                break
            ban_set = set(cands_ban)
            free_b: set[int] = set()
            for r, q in global_x.items():
                if q > 0:
                    m = int(instance.route_carrier[r])
                    if (m, int(instance.route_t_dep[r])) in ban_set or (m, int(instance.route_t_arr[r])) in ban_set:
                        free_b.add(int(instance.route_flow[r]))
            for fid in _rank_lp_disagreement_flows(instance, global_x, x_lp):
                if len(free_b) >= 84:
                    break
                free_b.add(fid)
            xm, ym, mip_obj = _solve_lp_enriched_exact_xy(
                instance, global_x, global_y,
                free_flows=free_b,
                x_lp=x_lp,
                env=env,
                ban_mt=ban_set,
                time_limit=min(32.0, rem * 0.35),
                threads=threads,
                seed=seed + 200 + k_ban,
            )
            ok, bx, by, bc = _eval_submit(f"LP_PRUNE_ZERO({k_ban})", xm, ym, mip_obj, global_c, temp_tol=0.012)
            if ok and bx is not None and by is not None:
                _descend_basin(f"PRUNE{k_ban}", bx, by, bc)

        # =====================================================================
        # OPÉRATEUR 4 : Fermeture guidée par le LP des 2 compagnies les plus faibles
        # =====================================================================
        for w_idx, (wl, cv, m_weak) in enumerate(weak_carriers[:2]):
            rem = deadline - time.perf_counter()
            if rem <= 50.0:
                break
            _sync_best()
            cname = instance.data["carriers"][m_weak]["name"].replace("CARRIER_", "")
            free_c = {
                int(instance.route_flow[r])
                for r, q in global_x.items()
                if q > 0 and int(instance.route_carrier[r]) == m_weak
            }
            for fid in _rank_lp_disagreement_flows(instance, global_x, x_lp):
                if len(free_c) >= max(92, len(free_c)):
                    break
                free_c.add(fid)
            xm, ym, mip_obj = _solve_lp_enriched_exact_xy(
                instance, global_x, global_y,
                free_flows=free_c,
                x_lp=x_lp,
                env=env,
                force_w={m_weak: 0},
                time_limit=min(36.0, rem * 0.35),
                threads=threads,
                seed=seed + 300 + w_idx,
            )
            ok, bx, by, bc = _eval_submit(f"LP_CLOSE_{cname}", xm, ym, mip_obj, global_c, temp_tol=0.015)
            if ok and bx is not None and by is not None:
                _descend_basin(f"CLOSE_{cname}", bx, by, bc)
    finally:
        env.dispose()
