"""Solveur constructif rapide et 100 % faisable (baseline KIRO 2026).

Combine :
1. Un filet de sécurité immédiat via la compagnie SPOT (faisabilité garantie) ;
2. Une construction gloutonne robuste multi-scénarios évaluant routes invulnérables,
   paires de routes complémentaires et secours SPOT, avec filtrage itératif des seuils
   minimaux ``alpha * trans(m)`` ;
3. Un couplage glouton exact maximisant les économies de réutilisation ``y`` par site.
"""

from collections import defaultdict
import time

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution


def compute_optimal_reuse(
    instance: Instance, x_map: dict[int, int]
) -> dict[tuple[int, int], int]:
    """Calcule la réutilisation nominale optimale ``y`` par couple (site, compagnie)."""
    arr_by_tc: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    dep_by_tc: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    carriers_at_site: dict[int, set[int]] = defaultdict(set)

    for r_id, qty in x_map.items():
        if qty <= 0:
            continue
        m = int(instance.route_carrier[r_id])
        t_arr = int(instance.route_t_arr[r_id])
        t_dep = int(instance.route_t_dep[r_id])
        arr_by_tc[(t_arr, m)].append(
            (int(instance.route_truck_arr_cost[r_id]), r_id, qty)
        )
        dep_by_tc[(t_dep, m)].append(
            (int(instance.route_truck_dep_cost[r_id]), r_id, qty)
        )
        carriers_at_site[t_arr].add(m)

    y_map: dict[tuple[int, int], int] = {}
    for site_id, carriers in carriers_at_site.items():
        rem_site = int(instance.site_reutil[site_id])
        if rem_site <= 0:
            continue

        blocks: list[tuple[int, int, int, int]] = []
        for m in carriers:
            arrs = sorted(arr_by_tc.get((site_id, m), []), reverse=True)
            deps = sorted(dep_by_tc.get((site_id, m), []), reverse=True)
            if not arrs or not deps:
                continue

            i, j = 0, 0
            rem_a = arrs[0][2]
            rem_d = deps[0][2]
            while i < len(arrs) and j < len(deps):
                take = rem_a if rem_a < rem_d else rem_d
                gain = arrs[i][0] + deps[j][0]
                if gain > 0 and take > 0:
                    blocks.append((gain, arrs[i][1], deps[j][1], take))
                rem_a -= take
                rem_d -= take
                if rem_a == 0:
                    i += 1
                    if i < len(arrs):
                        rem_a = arrs[i][2]
                if rem_d == 0:
                    j += 1
                    if j < len(deps):
                        rem_d = deps[j][2]

        blocks.sort(reverse=True)
        for _gain, r1, r2, b_qty in blocks:
            if rem_site <= 0:
                break
            used = b_qty if b_qty < rem_site else rem_site
            if used > 0:
                y_map[(r1, r2)] = used
                rem_site -= used

    return y_map


def _build_spot_solution(instance: Instance) -> Solution | None:
    """Construit la solution de repli 100 % SPOT si chaque flux possède une route SPOT."""
    if np.any(instance.flow_spot_route < 0):
        return None
    x_spot = {
        int(instance.flow_spot_route[f]): int(instance.flow_n[f])
        for f in range(instance.num_flows)
        if instance.flow_n[f] > 0
    }
    return Solution(x=x_spot, y=compute_optimal_reuse(instance, x_spot))


def _greedy_pass(
    instance: Instance,
    flow_order: list[int],
    banned_carriers: set[int],
    banned_routes: set[int],
) -> tuple[dict[int, int], np.ndarray]:
    """Affecte gloutonnement les flux en minimisant le coût pire-cas sur les scénarios."""
    num_s = instance.num_scenarios
    num_p = instance.num_ports
    num_m = instance.num_carriers
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id

    port_load = np.zeros((num_s, num_p), dtype=np.int64)
    carrier_load = np.zeros((num_s, num_m), dtype=np.int64)
    site_refs = np.zeros((num_s, num_m, num_t), dtype=np.int32)
    sites_used = np.zeros((num_s, num_m), dtype=np.int64)
    scen_cost = np.zeros(num_s, dtype=np.int64)

    chosen: dict[int, tuple[int, int, int, int]] = {}

    def apply_alloc(
        fid: int, r1: int, x1: int, r2: int, x2: int, sign: int
    ) -> None:
        n_f = int(instance.flow_n[fid])
        t_d = int(instance.flow_t_dep[fid])
        t_a = int(instance.flow_t_arr[fid])
        f1 = instance.scenario_disabled[:, r1]
        if x2 > 0:
            f2 = instance.scenario_disabled[:, r2]
            xs1 = np.where(f1, 0, np.where(f2, n_f, x1))
            xs2 = np.where(f2, 0, np.where(f1, n_f, x2))
        else:
            xs1 = np.full(num_s, x1, dtype=np.int64)
            xs2 = np.zeros(num_s, dtype=np.int64)

        for r_id, xs in ((r1, xs1), (r2, xs2)) if x2 > 0 else ((r1, xs1),):
            p_d = int(instance.route_p_dep[r_id])
            p_a = int(instance.route_p_arr[r_id])
            m_id = int(instance.route_carrier[r_id])
            u_c = int(instance.route_unit_cost[r_id])

            port_load[:, p_d] += sign * xs
            port_load[:, p_a] += sign * xs
            carrier_load[:, m_id] += sign * xs
            scen_cost[:] += sign * u_c * xs

            act = (xs > 0).astype(np.int32)
            if sign > 0:
                new_d = (act > 0) & (site_refs[:, m_id, t_d] == 0)
                site_refs[:, m_id, t_d] += act
                new_a = (act > 0) & (site_refs[:, m_id, t_a] == 0)
                site_refs[:, m_id, t_a] += act
                added = new_d.astype(np.int64) + new_a.astype(np.int64)
                sites_used[:, m_id] += added
                scen_cost[:] += added * int(instance.carrier_fixed_cost[m_id])
            else:
                site_refs[:, m_id, t_d] -= act
                rem_d = (act > 0) & (site_refs[:, m_id, t_d] == 0)
                site_refs[:, m_id, t_a] -= act
                rem_a = (act > 0) & (site_refs[:, m_id, t_a] == 0)
                freed = rem_d.astype(np.int64) + rem_a.astype(np.int64)
                sites_used[:, m_id] -= freed
                scen_cost[:] -= freed * int(instance.carrier_fixed_cost[m_id])

    # Initialise tous les flux sur SPOT pour réserver les capacités de secours.
    for fid in range(instance.num_flows):
        n_f = int(instance.flow_n[fid])
        r_sp = int(instance.flow_spot_route[fid])
        if n_f > 0 and r_sp >= 0:
            chosen[fid] = (r_sp, n_f, r_sp, 0)
            apply_alloc(fid, r_sp, n_f, r_sp, 0, +1)

    for fid in flow_order:
        n_f = int(instance.flow_n[fid])
        if n_f <= 0:
            continue
        r_sp = int(instance.flow_spot_route[fid])
        if fid in chosen:
            apply_alloc(fid, *chosen[fid], -1)

        t_d = int(instance.flow_t_dep[fid])
        t_a = int(instance.flow_t_arr[fid])
        rs = instance.flow_routes[fid]
        reg_routes = [
            int(r)
            for r in rs
            if int(instance.route_carrier[r]) != spot_m
            and int(instance.route_carrier[r]) not in banned_carriers
            and int(r) not in banned_routes
        ]
        reg_routes.sort(key=lambda r: int(instance.route_unit_cost[r]))
        top_reg = reg_routes[:10]

        candidates: list[tuple[int, int, int, int]] = []
        for r in top_reg[:6]:
            if not np.any(instance.scenario_disabled[:, r]):
                candidates.append((r, n_f, r, 0))

        if n_f >= 2:
            half = (n_f + 1) // 2
            for idx_a, r_a in enumerate(top_reg):
                dis_a = instance.scenario_disabled[:, r_a]
                for r_b in top_reg[idx_a + 1 :]:
                    if not np.any(dis_a & instance.scenario_disabled[:, r_b]):
                        candidates.append((r_a, half, r_b, n_f - half))
                        if n_f > 2:
                            candidates.append((r_a, n_f - 1, r_b, 1))
                if r_sp >= 0 and np.any(dis_a):
                    candidates.append((r_a, n_f - 1, r_sp, 1))

        if r_sp >= 0:
            candidates.append((r_sp, n_f, r_sp, 0))

        best_cand: tuple[int, int, int, int] | None = None
        best_score: tuple[int, int] | None = None

        for r1, x1, r2, x2 in candidates:
            f1 = instance.scenario_disabled[:, r1]
            if x2 > 0:
                f2 = instance.scenario_disabled[:, r2]
                xs1 = np.where(f1, 0, np.where(f2, n_f, x1))
                xs2 = np.where(f2, 0, np.where(f1, n_f, x2))
                active_pairs = ((r1, xs1), (r2, xs2))
            else:
                xs1 = np.full(num_s, x1, dtype=np.int64)
                active_pairs = ((r1, xs1),)

            # Vérifie les plafonds ports.
            port_deltas: dict[int, np.ndarray] = {}
            for r_id, xs in active_pairs:
                for p_id in (
                    int(instance.route_p_dep[r_id]),
                    int(instance.route_p_arr[r_id]),
                ):
                    if p_id in port_deltas:
                        port_deltas[p_id] = port_deltas[p_id] + xs
                    else:
                        port_deltas[p_id] = xs
            if any(
                np.any(port_load[:, p_id] + d_p > instance.port_manut[p_id])
                for p_id, d_p in port_deltas.items()
            ):
                continue

            # Vérifie les plafonds compagnies (trans et sites) et calcule le coût exact.
            carrier_deltas: dict[int, np.ndarray] = {}
            for r_id, xs in active_pairs:
                m_id = int(instance.route_carrier[r_id])
                if m_id in carrier_deltas:
                    carrier_deltas[m_id] = carrier_deltas[m_id] + xs
                else:
                    carrier_deltas[m_id] = xs

            feasible_m = True
            fixed_delta = np.zeros(num_s, dtype=np.int64)
            for m_id, d_m in carrier_deltas.items():
                if np.any(carrier_load[:, m_id] + d_m > instance.carrier_trans[m_id]):
                    feasible_m = False
                    break
                act_m = d_m > 0
                new_d = act_m & (site_refs[:, m_id, t_d] == 0)
                new_a = act_m & (site_refs[:, m_id, t_a] == 0) & (t_a != t_d)
                extra_s = new_d.astype(np.int64) + new_a.astype(np.int64)
                if np.any(
                    sites_used[:, m_id] + extra_s > instance.carrier_max_sites[m_id]
                ):
                    feasible_m = False
                    break
                fixed_delta += extra_s * int(instance.carrier_fixed_cost[m_id])

            if not feasible_m:
                continue

            var_delta = sum(
                int(instance.route_unit_cost[r_id]) * xs
                for r_id, xs in active_pairs
            )
            cand_scen = scen_cost + var_delta + fixed_delta
            score = (int(cand_scen.max()), int(cand_scen.sum()))
            if best_score is None or score < best_score:
                best_score = score
                best_cand = (r1, x1, r2, x2)

        assert best_cand is not None
        chosen[fid] = best_cand
        apply_alloc(fid, *best_cand, +1)

    x_map: dict[int, int] = {}
    for r1, x1, r2, x2 in chosen.values():
        if x1 > 0:
            x_map[r1] = x_map.get(r1, 0) + x1
        if x2 > 0:
            x_map[r2] = x_map.get(r2, 0) + x2

    return x_map, carrier_load


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 60.0,
    seed: int = 42,
) -> None:
    """Construit une solution robuste réalisable et optimise sa réutilisation ``y``."""
    del seed  # Déterministe par conception pour reproductibilité immédiate.
    deadline = time.perf_counter() + max(1.0, time_limit)

    best_existing, _ = manager.load_best_with_cost()
    spot_sol = _build_spot_solution(instance)
    if best_existing is None and spot_sol is not None:
        manager.submit(spot_sol, solver_name="baseline")

    # Trie les flux par potentiel d'économie décroissant (SPOT vs meilleure route régulière).
    spot_m = instance.spot_carrier_id
    flow_priority: list[tuple[int, int]] = []
    for fid in range(instance.num_flows):
        n_f = int(instance.flow_n[fid])
        r_sp = int(instance.flow_spot_route[fid])
        sp_u = int(instance.route_unit_cost[r_sp]) if r_sp >= 0 else 10**9
        reg_u = [
            int(instance.route_unit_cost[r])
            for r in instance.flow_routes[fid]
            if int(instance.route_carrier[r]) != spot_m
        ]
        min_u = min(reg_u) if reg_u else sp_u
        flow_priority.append((n_f * (sp_u - min_u), fid))
    flow_priority.sort(reverse=True)
    flow_order = [fid for _, fid in flow_priority]

    banned_carriers: set[int] = set()
    banned_routes: set[int] = set()
    carrier_strikes: dict[int, int] = defaultdict(int)

    for _ in range(30):
        if time.perf_counter() >= deadline:
            break
        x_map, carrier_load = _greedy_pass(
            instance, flow_order, banned_carriers, banned_routes
        )

        under = (carrier_load > 0) & (
            carrier_load < instance.carrier_min_trans_int[None, :]
        )
        if not np.any(under):
            y_map = compute_optimal_reuse(instance, x_map)
            manager.submit(Solution(x=x_map, y=y_map), solver_name="baseline")
            break

        # Élimine les compagnies globalement sous-utilisées ou élague les routes résiduelles.
        bad_carriers = np.flatnonzero(np.any(under, axis=0))
        progressed = False
        for m_int in bad_carriers:
            m_id = int(m_int)
            sc_bad = np.flatnonzero(under[:, m_id])
            carrier_strikes[m_id] += 1
            # Si sous le seuil dans beaucoup de scénarios ou après 2 tentatives, bannit la compagnie.
            if carrier_strikes[m_id] > 2 or sc_bad.size * 3 > instance.num_scenarios:
                banned_carriers.add(m_id)
                progressed = True
            else:
                for sc in sc_bad:
                    for r_id in x_map:
                        if (
                            int(instance.route_carrier[r_id]) == m_id
                            and not instance.scenario_disabled[int(sc), r_id]
                        ):
                            banned_routes.add(r_id)
                            progressed = True
        if not progressed:
            break
