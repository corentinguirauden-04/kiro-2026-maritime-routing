"""Sprint Polisher 100 % Exact (u, x, y, e0) sans troncature de routes (KIRO 2026).

Conçu pour le sprint final (vitesse et précision maximale) :
- Utilise des fenêtres compactes de **18 à 28 flux** où Gurobi converge vite vers
  l'optimum exact (5 à 14 s) avec **tous les splits ``x`` des 213 flux libres** et
  la **matrice exacte ``y`` sur tous les scénarios**.
- Supprime la troncature à 16 routes (``max_routes = 999``) afin que Gurobi voie
  **100 % des routes** de chaque flux de la fenêtre.
- Enchaîne à haute cadence :
  1. ``EXACT_SPLITS_XY`` (0 binaire, ~1 s) ;
  2. ``FREE_SLOTS`` (compagnies ayant ``sites_used < max_sites`` + top flux SPOT) ;
  3. ``GHOST_MICRO`` (contrats ``< 150 TEU`` + 22 flux SPOT/voisins) ;
  4. ``HUB_MICRO`` (chacun des 14 sites ``reutil > 0``) ;
  5. ``PORT_MICRO`` (ports chargés > 82 %) ;
  6. ``CORRELATED_RAND`` (fenêtres aléatoires corrélées par site/compagnie/SPOT).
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
from src.solvers.surgical_slot_swap import _carrier_contract_stats, _ghost_window_flows


def _solve_untruncated_window(
    instance: Instance,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    free_flows: set[int],
    env: Any,
    ban_mt: set[tuple[int, int]] | None = None,
    time_limit: float = 12.0,
    threads: int = 6,
    seed: int = 42,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float]:
    """Appelle ``_solve_exact_xy_window`` sans aucune troncature sur les routes des flux libres."""
    orig_sel = exy._select_window_routes

    def _full_routes_sel(
        inst: Instance, cx: dict[int, int], ff: set[int], max_routes_per_free_flow: int = 999
    ) -> set[int]:
        allowed: set[int] = {int(r) for r, q in cx.items() if q > 0}
        for fid in ff:
            for r in inst.flow_routes[fid]:
                allowed.add(int(r))
        return allowed

    exy._select_window_routes = _full_routes_sel
    try:
        return _solve_exact_xy_window(
            instance,
            cur_x,
            cur_y,
            free_flows=free_flows,
            env=env,
            ban_mt=ban_mt,
            time_limit=time_limit,
            threads=threads,
            seed=seed,
        )
    finally:
        exy._select_window_routes = orig_sel


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
    threads: int = 6,
) -> None:
    """Balayage chirurgical haute cadence sans troncature de routes."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(30.0, time_limit)
    rng = np.random.default_rng(seed)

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
            if rel is not None and rc < cur_c - 0.5:
                cur_x, cur_y, cur_c = dict(rel.x), dict(rel.y), float(rc)

        def _try_win(
            label: str,
            free_f: set[int],
            ban_mt: set[tuple[int, int]] | None = None,
            tl: float = 12.0,
        ) -> bool:
            nonlocal cur_x, cur_y, cur_c
            rem = deadline - time.perf_counter()
            if rem <= 5.0:
                return False
            _sync()
            xm, ym, mip_obj = _solve_untruncated_window(
                instance,
                cur_x,
                cur_y,
                free_flows=free_f,
                env=env,
                ban_mt=ban_mt,
                time_limit=min(tl, rem - 1.5),
                threads=threads,
                seed=seed + int(rng.integers(1, 5000)),
            )
            if xm is None or ym is None:
                return False
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible and chk.cost < cur_c - 0.5:
                gain = cur_c - float(chk.cost)
                cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                acc, _ = manager.submit(cand, solver_name="sprint_polisher")
                tag = " *** RECORD ***" if acc else ""
                print(
                    f"[sprint:{instance.name}] {label:26s} -> {cur_c:,.0f} (-{gain:,.0f}) "
                    f"[mip={mip_obj:,.0f}, t={time.perf_counter()-t0:.0f}s]{tag}",
                    flush=True,
                )
                return True
            return False

        # 0. Polissage global exact (x, y) à u fixé (~1 s)
        _try_win("INIT_SPLITS_XY", set(), tl=8.0)

        # Précalcul des sites à réutilisation et des sites par flux
        reutil_sites = [
            t for t in range(instance.num_sites) if int(instance.site_reutil[t]) > 0
        ]
        reutil_sites.sort(key=lambda t: int(instance.site_reutil[t]), reverse=True)
        site_flows: dict[int, list[int]] = defaultdict(list)
        for fid in range(instance.num_flows):
            site_flows[int(instance.flow_t_dep[fid])].append(fid)
            ta = int(instance.flow_t_arr[fid])
            if ta != int(instance.flow_t_dep[fid]):
                site_flows[ta].append(fid)

        rnd_iter = 0
        hub_win = 18 if instance.num_scenarios >= 35 else (28 if instance.num_scenarios <= 20 else 25)
        rand_win = 17 if instance.num_scenarios >= 35 else (26 if instance.num_scenarios <= 20 else 24)
        while deadline - time.perf_counter() > 8.0:
            # 1. PRIORITÉ MAXIMALE : Balayage direct des 14 sites à réutilisation (là où tombent les gros gains !)
            order_hubs = list(reutil_sites)
            if rnd_iter > 0:
                rng.shuffle(order_hubs)
            for t_hub in order_hubs:
                if deadline - time.perf_counter() <= 8.0:
                    break
                fl = list(site_flows[t_hub])
                if len(fl) > hub_win:
                    rng.shuffle(fl)
                    fl = fl[:hub_win]
                _try_win(f"HUB{hub_win}_t{t_hub}", set(fl), tl=11.0)

            # 2. Paires de hubs réutilisables (synergie inter-hubs !)
            for _ in range(6):
                if deadline - time.perf_counter() <= 8.0 or len(reutil_sites) < 2:
                    break
                h_pair = rng.choice(reutil_sites, size=2, replace=False)
                pool_h = list({f for th in h_pair for f in site_flows[int(th)]})
                if len(pool_h) > hub_win + 2:
                    pool_h = rng.choice(pool_h, size=hub_win + 2, replace=False).tolist()
                _try_win(f"HUBPAIR_{int(h_pair[0])}_{int(h_pair[1])}", set(pool_h), tl=12.0)

            # 3. Fenêtres aléatoires corrélées (pire scénario, ports saturés, paires de sites, SPOT)
            for _ in range(10):
                if deadline - time.perf_counter() <= 8.0:
                    break
                mode = rnd_iter % 4
                rnd_iter += 1
                if mode == 0:
                    s_pick = rng.choice(instance.num_sites, size=2, replace=False)
                    pool = list({f for s_id in s_pick for f in site_flows[int(s_id)]})
                    if len(pool) > rand_win:
                        pool = rng.choice(pool, size=rand_win, replace=False).tolist()
                    _try_win(f"SITES2_{int(s_pick[0])}_{int(s_pick[1])}", set(pool), tl=10.0)
                elif mode == 1:
                    wn = _worst_net_flows(instance, cur_x, cur_y, 50)
                    pick = rng.choice(wn, size=min(rand_win, len(wn)), replace=False).tolist()
                    _try_win(f"WORST{rand_win}_r{rnd_iter}", set(pick), tl=11.0)
                elif mode == 2:
                    bp = _bottleneck_port_flows(instance, cur_x)[:55]
                    pick = rng.choice(bp, size=min(rand_win, len(bp)), replace=False).tolist()
                    _try_win(f"PORT{rand_win}_r{rnd_iter}", set(pick), tl=11.0)
                else:
                    spot_fl = [
                        int(instance.route_flow[r])
                        for r, q in cur_x.items()
                        if q > 0 and int(instance.route_carrier[r]) == spot_m
                    ]
                    if spot_fl:
                        pick = rng.choice(spot_fl, size=min(rand_win, len(spot_fl)), replace=False).tolist()
                        _try_win(f"SPOT{rand_win}_r{rnd_iter}", set(pick), tl=11.0)

            # 4. Contrats fantômes < 120 TEU (rapide)
            vol_mt, flows_mt = _carrier_contract_stats(instance, cur_x)
            ghosts = sorted(
                (float(instance.carrier_fixed_cost[m]) / float(max(1, v)), v, m, t)
                for (m, t), v in vol_mt.items()
                if 0 < v < 120
            )
            ghosts.reverse()
            for _, v0, m, t0_s in ghosts[:4]:
                if deadline - time.perf_counter() <= 8.0:
                    break
                cn = instance.data["carriers"][m]["name"].replace("CARRIER_", "")
                wf = _ghost_window_flows(instance, cur_x, m, t0_s, flows_mt, target=rand_win)
                _try_win(f"GHOST({cn},t{t0_s},{v0}t)", wf, tl=11.0)
    finally:
        env.dispose()
