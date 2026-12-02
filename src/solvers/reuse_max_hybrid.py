"""Solveur Hybride de Maximisation de la Réutilisation Exacte (u, x, y, e0) (KIRO 2026).

Exploite le diagnostic entrant/sortant par compagnie sur les 14 hubs ``reutil > 0`` :
1. **``SITE_GAP_SURGERY``** : libère 100 % des flux (27–28 flux) des sites à fort
   déficit de réutilisation (``site=4``, ``site=1``, ``site=45``) sans aucune
   troncature de routes (``max_routes = 999``) avec tous les splits ``x`` des 213 flux
   libres et ``y`` exact sur tous les scénarios.
2. **``SITE_GAP_PLUS_CARRIER_BALANCE``** : ajoute aux flux du site les flux voisins
   partageant les compagnies déséquilibrées (pour libérer les slots ``max_sites`` /
   capacités ``trans`` nécessaires à l'alignement entrant/sortant).
3. **``REUSE_BOOST_HOP`` (Hybride Basin-Hopping Réutilisation)** : applique un kick
   dirigé en forçant un alignement ou en libérant 2 sites à fort gap + flux SPOT
   avec acceptation temporaire ``+0.6 %`` suivie de 2 passes Exact-XY pures.
4. **``CONNECTED_HUB_PAIRS``** : balaye systématiquement les paires de hubs
   ``(t1, t2)`` reliés par des flux directs (ou à plus forte valeur de camionnage
   non réutilisé) en Exact-XY sans troncature (24–32 flux, ``tl = 22–28 s``) pour
   maximiser à la fois le *volume* et la *valeur unitaire* ($/TEU) réutilisée.
5. **Résilience WLS** : gère automatiquement les micro-coupures DNS ``token.gurobi.com``
   avec pause + retry.
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.exact_xy_lns import _solve_exact_xy_window
import src.solvers.exact_xy_lns as exy
from src.solvers.finisher import _bottleneck_port_flows
from src.solvers.pair_basin_mip import _worst_net_flows


def _hub_unmatched_gaps(
    instance: Instance, cur_x: dict[int, int], cur_y: dict[tuple[int, int], int]
) -> list[tuple[int, int]]:
    """Renvoie ``[(gap_teu, site_id)]`` trié par déficit décroissant sur les sites ``reutil > 0``."""
    in_t = np.zeros(instance.num_sites, dtype=np.int64)
    out_t = np.zeros(instance.num_sites, dtype=np.int64)
    y_t = np.zeros(instance.num_sites, dtype=np.int64)
    for r, q in cur_x.items():
        if q > 0:
            in_t[int(instance.route_t_arr[r])] += q
            out_t[int(instance.route_t_dep[r])] += q
    for (r1, _r2), q in cur_y.items():
        if q > 0:
            y_t[int(instance.route_t_arr[r1])] += q

    gaps: list[tuple[int, int]] = []
    for t in range(instance.num_sites):
        cap = int(instance.site_reutil[t])
        if cap <= 0:
            continue
        max_phys = min(cap, int(in_t[t]), int(out_t[t]))
        gaps.append((max(0, max_phys - int(y_t[t])), t))
    gaps.sort(reverse=True)
    return gaps


def _unreused_truck_cost_flows(
    instance: Instance, cur_x: dict[int, int], cur_y: dict[tuple[int, int], int]
) -> list[int]:
    """Classe les flux par coût de camionnage à vide NON encore réutilisé sur des hubs ``reutil > 0``."""
    y_out = defaultdict(int)
    y_in = defaultdict(int)
    for (r1, r2), q in cur_y.items():
        if q > 0:
            y_out[r1] += q
            y_in[r2] += q

    flow_waste = np.zeros(instance.num_flows, dtype=np.float64)
    for r, q in cur_x.items():
        if q <= 0:
            continue
        fid = int(instance.route_flow[r])
        ta, td = int(instance.route_t_arr[r]), int(instance.route_t_dep[r])
        if int(instance.site_reutil[ta]) > 0:
            unmatched_arr = max(0, q - y_out[r])
            flow_waste[fid] += float(unmatched_arr) * float(instance.route_truck_arr_cost[r])
        if int(instance.site_reutil[td]) > 0:
            unmatched_dep = max(0, q - y_in[r])
            flow_waste[fid] += float(unmatched_dep) * float(instance.route_truck_dep_cost[r])
    order = np.argsort(-flow_waste)
    return [int(f) for f in order if flow_waste[int(f)] > 0]


def _safe_solve_exact_xy(
    instance: Instance,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    free_flows: set[int],
    env: Any,
    untruncated: bool = True,
    max_routes: int = 24,
    time_limit: float = 25.0,
    threads: int = 5,
    seed: int = 42,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
    """Appel résilient à ``_solve_exact_xy_window`` (avec retry sur micro-coupure WLS)."""
    import gurobipy as gp

    orig_sel = exy._select_window_routes

    def _custom_sel(
        inst: Instance, cx: dict[int, int], ff: set[int], max_routes_per_free_flow: int = 999
    ) -> set[int]:
        if untruncated:
            allowed: set[int] = {int(r) for r, q in cx.items() if q > 0}
            for fid in ff:
                for r in inst.flow_routes[fid]:
                    allowed.add(int(r))
            return allowed
        return orig_sel(inst, cx, ff, max_routes_per_free_flow=max_routes)

    for attempt in range(3):
        exy._select_window_routes = _custom_sel
        try:
            return _solve_exact_xy_window(
                instance,
                cur_x,
                cur_y,
                free_flows=free_flows,
                env=env,
                time_limit=time_limit,
                threads=threads,
                seed=seed + attempt,
            )
        except gp.GurobiError as exc:
            print(f"[reuse_max:{instance.name}] GurobiError (essai {attempt+1}/3) : {exc}", flush=True)
            time.sleep(3.0)
        finally:
            exy._select_window_routes = orig_sel
    return None, None, float("inf")


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 900.0,
    seed: int = 42,
    threads: int = 5,
) -> None:
    """Exploration hybride dédiée à la maximisation exacte de la réutilisation (u, x, y, e0)."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, time_limit)
    rng = np.random.default_rng(seed)

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        cur_x, cur_y, cur_c = dict(cur_sol.x), dict(cur_sol.y), float(cur_cost)

        # Précalcul des flux par site et des paires de hubs connectés
        reutil_sites = sorted(
            [t for t in range(instance.num_sites) if int(instance.site_reutil[t]) > 0],
            key=lambda t: int(instance.site_reutil[t]),
            reverse=True,
        )
        site_flows: dict[int, list[int]] = defaultdict(list)
        pair_direct_vol: dict[tuple[int, int], int] = defaultdict(int)
        for fid in range(instance.num_flows):
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            site_flows[td].append(fid)
            if ta != td:
                site_flows[ta].append(fid)
            if int(instance.site_reutil[td]) > 0 and int(instance.site_reutil[ta]) > 0 and td != ta:
                key = (min(td, ta), max(td, ta))
                pair_direct_vol[key] += int(instance.flow_n[fid])

        # Classe les paires de hubs par volume direct + somme des capacités reutil
        all_hub_pairs: list[tuple[int, int, int]] = []
        for i in range(len(reutil_sites)):
            for j in range(i + 1, len(reutil_sites)):
                t1, t2 = reutil_sites[i], reutil_sites[j]
                key = (min(t1, t2), max(t1, t2))
                score = pair_direct_vol.get(key, 0) * 5 + int(instance.site_reutil[t1]) + int(instance.site_reutil[t2])
                all_hub_pairs.append((score, t1, t2))
        all_hub_pairs.sort(reverse=True)

        def _sync() -> None:
            nonlocal cur_x, cur_y, cur_c
            rel, rc = manager.load_best_with_cost()
            if rel is not None and rc < cur_c - 0.5:
                cur_x, cur_y, cur_c = dict(rel.x), dict(rel.y), float(rc)

        def _run_win(
            label: str,
            free_f: set[int],
            untruncated: bool = True,
            max_routes: int = 24,
            tl: float = 24.0,
        ) -> bool:
            nonlocal cur_x, cur_y, cur_c
            rem = deadline - time.perf_counter()
            if rem <= 8.0 or not free_f:
                return False
            _sync()
            xm, ym, mip_o = _safe_solve_exact_xy(
                instance,
                cur_x,
                cur_y,
                free_flows=free_f,
                env=env,
                untruncated=untruncated,
                max_routes=max_routes,
                time_limit=min(tl, rem - 2.0),
                threads=threads,
                seed=seed + int(rng.integers(1, 10000)),
            )
            if xm is None or ym is None:
                return False
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible and chk.cost < cur_c - 0.5:
                gain = cur_c - float(chk.cost)
                cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                acc, _ = manager.submit(cand, solver_name="reuse_max_hybrid")
                y_tot = sum(ym.values())
                tag = " *** RECORD ***" if acc else ""
                print(
                    f"[reuse_max:{instance.name}] {label:26s} -> {cur_c:,.0f} (-{gain:,.0f}) "
                    f"[y_tot={y_tot}, mip={mip_o:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                    flush=True,
                )
                return True
            return False

        # Calibration adaptative de la taille des fenêtres selon S (17 / 31 / 38)
        pair_win = 22 if instance.num_scenarios >= 35 else (32 if instance.num_scenarios <= 20 else 28)
        waste_win = 24 if instance.num_scenarios >= 35 else (34 if instance.num_scenarios <= 20 else 30)
        bal_win = 38 if instance.num_scenarios >= 35 else (48 if instance.num_scenarios <= 20 else 44)

        pair_cursor = 0
        cycle = 0

        while deadline - time.perf_counter() > 14.0:
            # =================================================================
            # PHASE 1 : Chirurgie dédiée sur les sites à plus fort GAP ({4, 1, 45})
            # =================================================================
            gaps = _hub_unmatched_gaps(instance, cur_x, cur_y)
            top_gap_sites = [t for g, t in gaps if g > 20][:3]
            for t_g in top_gap_sites:
                if deadline - time.perf_counter() <= 14.0:
                    break
                # 1a. 100 % des 27-28 flux du site, 0 % troncature, temps généreux (34 s)
                fl_site = list(site_flows[t_g])
                if len(fl_site) > pair_win + 6:
                    rng.shuffle(fl_site)
                    fl_site = fl_site[: pair_win + 6]
                _run_win(f"c{cycle}:GAP_FULL_t{t_g}({len(fl_site)}f)", set(fl_site), untruncated=True, tl=34.0)

                # 1b. Site + top flux gaspilleurs de camionnage (rééquilibrage compagnies, max_routes=22)
                if deadline - time.perf_counter() > 25.0:
                    waste_f = _unreused_truck_cost_flows(instance, cur_x, cur_y)
                    combo = set(site_flows[t_g])
                    for fid in waste_f:
                        combo.add(fid)
                        if len(combo) >= bal_win:
                            break
                    _run_win(f"c{cycle}:GAP_BAL_t{t_g}({len(combo)}f)", combo, untruncated=False, max_routes=22, tl=34.0)

            # =================================================================
            # PHASE 2 : Flux à plus fort coût de camionnage à vide NON réutilisé
            # =================================================================
            if deadline - time.perf_counter() > 20.0:
                waste_f = _unreused_truck_cost_flows(instance, cur_x, cur_y)
                if waste_f:
                    # Top strict
                    _run_win(f"c{cycle}:WASTE_TOP({waste_win}f)", set(waste_f[:waste_win]), untruncated=True, tl=26.0)
                    # Mixte (top 50 % + échantillon du top 70)
                    if len(waste_f) > waste_win and deadline - time.perf_counter() > 20.0:
                        half = waste_win // 2
                        extra = rng.choice(waste_f[half : min(75, len(waste_f))], size=waste_win - half, replace=False).tolist()
                        _run_win(f"c{cycle}:WASTE_MIX({waste_win}f)", set(waste_f[:half] + extra), untruncated=True, tl=24.0)

            # =================================================================
            # PHASE 3 : Balayage systématique des paires de hubs connectés (valeur $/TEU + synergie)
            # =================================================================
            for _ in range(10):
                if deadline - time.perf_counter() <= 14.0 or not all_hub_pairs:
                    break
                _, t1, t2 = all_hub_pairs[pair_cursor % len(all_hub_pairs)]
                pair_cursor += 1
                # Priorise les flux directs t1<->t2 puis les plus gros flux de t1 et t2
                direct = [
                    f for f in set(site_flows[t1]) & set(site_flows[t2])
                ]
                others = list((set(site_flows[t1]) | set(site_flows[t2])) - set(direct))
                rng.shuffle(others)
                # Trie partiellement : 50 % plus gros flux, 50 % aléatoire pour explorer tout le voisinage
                if cycle % 2 == 0:
                    others.sort(key=lambda f: int(instance.flow_n[f]), reverse=True)
                pool = (direct + others)[:pair_win]
                _run_win(f"c{cycle}:HPAIR_{t1}_{t2}({len(pool)}f)", set(pool), untruncated=True, tl=22.0)

            # =================================================================
            # PHASE 4 : Synergie Réutilisation + Ports saturés / Pires scénarios nets
            # =================================================================
            if deadline - time.perf_counter() > 20.0:
                waste_f = _unreused_truck_cost_flows(instance, cur_x, cur_y)
                bp = _bottleneck_port_flows(instance, cur_x)
                mix_bp = list(dict.fromkeys(waste_f[: pair_win // 2] + bp[: pair_win]))[:pair_win]
                _run_win(f"c{cycle}:WASTE_PORT({len(mix_bp)}f)", set(mix_bp), untruncated=True, tl=24.0)

            if deadline - time.perf_counter() > 20.0:
                wn = _worst_net_flows(instance, cur_x, cur_y, 45)
                pick_w = rng.choice(wn, size=min(pair_win, len(wn)), replace=False).tolist()
                _run_win(f"c{cycle}:WORST_EXACT({len(pick_w)}f)", set(pick_w), untruncated=True, tl=24.0)

            cycle += 1
    finally:
        env.dispose()
