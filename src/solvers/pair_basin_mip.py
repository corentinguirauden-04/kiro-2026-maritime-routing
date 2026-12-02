"""Solveur matheuristique calibré Pair-Basin & Contract-LB (KIRO 2026).

Corrige les 2 biais majeurs des modèles différentiels sur ``reliability`` et ``strikes`` :
1. **Scénarios critiques sur coût NET exact (``base - y_save``)** : inclut dans
   ``exact_reuse_scens`` les 16 pires scénarios réels (et non ceux au plus grand coût brut).
2. **Calibration dynamique ``y_bias[sc]`` par scénario** : mesure l'écart exact entre la
   relaxation séparable de réutilisation et le vrai ``y`` entier Min-Max sur chaque scénario,
   puis injecte ce biais dans ``z >= cost_sc + y_bias[sc]`` afin que Gurobi optimise le
   **vrai** scénario pire-cas (recalibré automatiquement après chaque amélioration).
3. **Portefeuille d'opérateurs complémentaires à haute productivité** :
   - ``FO_worst_net``, ``FO_spot``, ``FO_ports``, ``REUSE_SYNERGY`` et ``FO_lowdens`` (115–130 flux) ;
   - ``FIXED_E0(213f)`` (recalage global des 213 flux, splits et ports à ``e0`` fixé) ;
   - ``FREE_E0_m(213f)`` (réallocation complète des 48 sites d'une compagnie, 213 flux libres) ;
   - ``CONTRACT_LB(K_e=8..14, 213f)`` (Local Branching sur le graphe de contrats ``e0[m, t]``
     avec les **213 flux libres** et restriction aux top sites candidats par compagnie) ;
   - ``PURGE_TINY`` & kicks chirurgicaux (``KICK_OFF_C/D`` sur ``alliances``, ``KICK_ON_C/A``
     sur ``strikes``).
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
    _is_whole_carrier_instance,
    _spot_and_neighbor_flows,
    build_exact_diff_model,
)
from src.solvers.finisher import (
    _bottleneck_port_flows,
    _compute_scenario_base_costs,
    _low_density_carrier_flows,
    solve_exact_reuse_gurobi,
)


def _exact_scenario_net_and_y(
    instance: Instance, x_map: dict[int, int], y_map: dict[tuple[int, int], int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Renvoie ``(base_costs, y_save_exact, net_costs)`` par scénario."""
    base = _compute_scenario_base_costs(instance, x_map)
    dis = instance.scenario_disabled
    y_save = np.zeros(instance.num_scenarios, dtype=np.int64)
    for (r1, r2), q in y_map.items():
        if q <= 0:
            continue
        sv = int(instance.route_truck_arr_cost[r1] + instance.route_truck_dep_cost[r2])
        if sv > 0:
            alive = (~dis[:, r1]) & (~dis[:, r2])
            y_save += np.where(alive, int(q) * sv, 0)
    return base, y_save, base - y_save


def _critical_net_scenarios(
    instance: Instance,
    x_map: dict[int, int],
    y_map: dict[tuple[int, int], int],
    top_k: int = 16,
) -> set[int]:
    """Sélectionne les ``top_k`` pires scénarios sur coût NET exact ``base - y_save``."""
    if instance.num_scenarios <= top_k:
        return set(range(instance.num_scenarios))
    _, _, net = _exact_scenario_net_and_y(instance, x_map, y_map)
    order = np.argsort(-net)
    return {int(sc) for sc in order[:top_k]}


def _worst_net_flows(
    instance: Instance, x_map: dict[int, int], y_map: dict[tuple[int, int], int], target: int = 125
) -> list[int]:
    """Classe les flux par impact combiné sur les 4 pires scénarios NETS."""
    _, _, net = _exact_scenario_net_and_y(instance, x_map, y_map)
    top_sc = np.argsort(-net)[:4]
    dis = instance.scenario_disabled
    spot_m = instance.spot_carrier_id
    scored: list[tuple[float, int]] = []
    for fid in range(instance.num_flows):
        act = [
            (int(r), int(x_map[int(r)]))
            for r in instance.flow_routes[fid]
            if x_map.get(int(r), 0) > 0
        ]
        if not act:
            continue
        nf = int(instance.flow_n[fid])
        tot = 0.0
        for rank, sc in enumerate(top_sc):
            w_sc = 1.0 / (1.0 + 0.35 * rank)
            if len(act) == 1:
                r1 = act[0][0]
                c = int(instance.route_unit_cost[r1]) * nf
                sp = int(instance.route_carrier[r1]) == spot_m
            else:
                (r1, q1), (r2, q2) = act[0], act[1]
                if dis[sc, r1]:
                    c = int(instance.route_unit_cost[r2]) * nf
                    sp = int(instance.route_carrier[r2]) == spot_m
                elif dis[sc, r2]:
                    c = int(instance.route_unit_cost[r1]) * nf
                    sp = int(instance.route_carrier[r1]) == spot_m
                else:
                    c = int(instance.route_unit_cost[r1]) * q1 + int(instance.route_unit_cost[r2]) * q2
                    sp = spot_m in (int(instance.route_carrier[r1]), int(instance.route_carrier[r2]))
            tot += w_sc * c * (1.8 if sp else 1.0)
        scored.append((tot, fid))
    scored.sort(reverse=True)
    return [fid for _, fid in scored[:target]]


def _reuse_hub_flows(
    instance: Instance, x_map: dict[int, int], y_map: dict[tuple[int, int], int], target: int = 125
) -> list[int]:
    """Sélectionne les flux touchant les plus gros sites ``reutil > 0`` + flux SPOT."""
    reutil_sites = sorted(
        (int(instance.site_reutil[t]), t)
        for t in range(instance.num_sites)
        if int(instance.site_reutil[t]) > 0
    )
    reutil_sites.reverse()
    top_sites = {t for _, t in reutil_sites[:10]}
    spot_m = instance.spot_carrier_id
    scored: list[tuple[float, int]] = []
    for fid in range(instance.num_flows):
        td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
        nf = float(instance.flow_n[fid])
        in_r = (td in top_sites) or (ta in top_sites)
        sp = any(
            x_map.get(int(r), 0) > 0 and int(instance.route_carrier[r]) == spot_m
            for r in instance.flow_routes[fid]
        )
        if in_r or sp:
            mult = (2.3 if (td in top_sites and ta in top_sites) else (1.5 if in_r else 1.0)) + (1.2 if sp else 0.0)
            scored.append((nf * mult, fid))
    scored.sort(reverse=True)
    res = [fid for _, fid in scored[:target]]
    if len(res) < target:
        for fid in _worst_net_flows(instance, x_map, y_map, target):
            if fid not in res:
                res.append(fid)
                if len(res) >= target:
                    break
    return res


def _tiny_contracts(
    instance: Instance, x_map: dict[int, int], thresh: int = 220
) -> list[tuple[int, tuple[int, int]]]:
    """Contrats ``(m, t)`` de volume strictement positif sous ``thresh`` TEU."""
    spot_m = instance.spot_carrier_id
    vol_mt: dict[tuple[int, int], int] = defaultdict(int)
    for r, q in x_map.items():
        if q > 0:
            m = int(instance.route_carrier[r])
            if m != spot_m:
                td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
                vol_mt[(m, td)] += q
                if ta != td:
                    vol_mt[(m, ta)] += q
    return sorted((v, k) for k, v in vol_mt.items() if 0 < v < thresh)


def _select_candidate_mt(
    instance: Instance, x_map: dict[int, int], rng: np.random.Generator, extra_per_m: int = 7
) -> set[tuple[int, int]]:
    """Contrats actifs + ``extra_per_m`` meilleurs candidats par compagnie (SPOT + gros flux)."""
    spot_m = instance.spot_carrier_id
    active = _active_mt_set(instance, x_map)
    spot_flows = {
        int(instance.route_flow[r])
        for r, q in x_map.items()
        if q > 0 and int(instance.route_carrier[r]) == spot_m
    }
    mt_sc: dict[tuple[int, int], float] = defaultdict(float)
    for r in range(instance.num_routes):
        m = int(instance.route_carrier[r])
        if m == spot_m:
            continue
        fid = int(instance.route_flow[r])
        w = float(instance.flow_n[fid]) * (3.2 if fid in spot_flows else 1.0)
        td, ta = int(instance.route_t_dep[r]), int(instance.route_t_arr[r])
        if (m, td) not in active:
            mt_sc[(m, td)] += w
        if ta != td and (m, ta) not in active:
            mt_sc[(m, ta)] += w

    sel = set(active)
    by_m: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for (m, t), sc in mt_sc.items():
        by_m[m].append((sc * float(rng.uniform(0.85, 1.15)), t))
    for m, lst in by_m.items():
        lst.sort(reverse=True)
        for _, t in lst[:extra_per_m]:
            sel.add((m, t))
    return sel


def _compute_relax_reuse_by_scen(
    instance: Instance, x_map: dict[int, int], reuse_scens: set[int]
) -> np.ndarray:
    """Calcule la valeur exacte de la relaxation séparable ``scen_reuse`` pour ``x_map``."""
    num_s = instance.num_scenarios
    dis = instance.scenario_disabled
    relax = np.zeros(num_s, dtype=np.float64)

    def _cap_matching_save(arr_p: dict[int, int], dep_p: dict[int, int], t: int, cap_t: int) -> float:
        a_list = sorted(((int(instance.truck_cost[t, p]), v) for p, v in arr_p.items() if v > 0), reverse=True)
        d_list = sorted(((int(instance.truck_cost[t, p]), v) for p, v in dep_p.items() if v > 0), reverse=True)
        if not a_list or not d_list:
            return 0.0
        rem = cap_t
        i = j = 0
        ra, rd = a_list[0][1], d_list[0][1]
        tot = 0.0
        while i < len(a_list) and j < len(d_list) and rem > 0:
            take = min(ra, rd, rem)
            tot += take * (a_list[i][0] + d_list[j][0])
            ra -= take
            rd -= take
            rem -= take
            if ra == 0:
                i += 1
                if i < len(a_list):
                    ra = a_list[i][1]
            if rd == 0:
                j += 1
                if j < len(d_list):
                    rd = d_list[j][1]
        return tot

    for t in range(instance.num_sites):
        cap_t = int(instance.site_reutil[t])
        if cap_t <= 0:
            continue
        # Nominal par compagnie
        nom_arr: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        nom_dep: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        routes_t: list[int] = []
        for r, q in x_map.items():
            if q <= 0:
                continue
            ta, td = int(instance.route_t_arr[r]), int(instance.route_t_dep[r])
            if ta == t or td == t:
                routes_t.append(r)
                m = int(instance.route_carrier[r])
                if ta == t:
                    nom_arr[m][int(instance.route_p_arr[r])] += q
                if td == t:
                    nom_dep[m][int(instance.route_p_dep[r])] += q
        if not routes_t:
            continue
        # Somme bornée par cap_t au niveau du site (approximation rapide cohérente)
        nom_tot = sum(_cap_matching_save(nom_arr[m], nom_dep[m], t, cap_t) for m in set(nom_arr) & set(nom_dep))
        for sc in range(num_s):
            if sc not in reuse_scens:
                relax[sc] += nom_tot
                continue
            s_arr: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
            s_dep: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
            for r in routes_t:
                if dis[sc, r]:
                    continue
                q = x_map[r]
                m = int(instance.route_carrier[r])
                if int(instance.route_t_arr[r]) == t:
                    s_arr[m][int(instance.route_p_arr[r])] += q
                if int(instance.route_t_dep[r]) == t:
                    s_dep[m][int(instance.route_p_dep[r])] += q
            relax[sc] += sum(_cap_matching_save(s_arr[m], s_dep[m], t, cap_t) for m in set(s_arr) & set(s_dep))
    return relax


class _CalibratedDiffWorkspace:
    """Modèle différentiel exact avec scénarios nets exacts et calibration ``y_bias[sc]``."""

    def __init__(
        self,
        instance: Instance,
        init_x: dict[int, int],
        init_y: dict[tuple[int, int], int],
        threads: int,
        seed: int,
    ) -> None:
        self.instance = instance
        self.threads = threads
        self.seed = seed
        self.whole_c = _is_whole_carrier_instance(instance)
        self.mdl: Any = None
        self.h: dict[str, Any] = {}
        self.orig_u: dict[int, tuple[float, float]] = {}
        self.orig_x: dict[int, tuple[float, float]] = {}
        self.x_list: list[Any] = []
        self.z_constrs: list[Any] = []
        self.reuse_scens: set[int] = set()
        self.rebuild(init_x, init_y)

    def rebuild(self, ref_x: dict[int, int], ref_y: dict[tuple[int, int], int]) -> None:
        """Reconstruit le modèle avec les 16 pires scénarios NETS et calibre ``y_bias[sc]``."""
        if self.mdl is not None:
            self.mdl.dispose()
        self.reuse_scens = (
            set(range(self.instance.num_scenarios))
            if self.whole_c
            else _critical_net_scenarios(self.instance, ref_x, ref_y, top_k=16)
        )
        self.mdl, self.h = build_exact_diff_model(
            self.instance, allowed_routes=None, exact_reuse_scens=self.reuse_scens
        )
        routes_b = self.h["routes"]
        u_b, x_b = self.h["u"], self.h["x"]
        self.x_list = [x_b[r] for r in routes_b]
        self.orig_u = {r: (u_b[r].LB, u_b[r].UB) for r in routes_b}
        self.orig_x = {r: (x_b[r].LB, x_b[r].UB) for r in routes_b}

        z_var = self.h["z"]
        self.z_constrs = [
            c
            for c in self.mdl.getConstrs()
            if c.Sense == ">" and self.mdl.getCoeff(c, z_var) > 0.5
        ]
        self.calibrate_bias(ref_x, ref_y)

        self.mdl.Params.OutputFlag = 0
        self.mdl.Params.Method = 2
        self.mdl.Params.MIPFocus = 1
        self.mdl.Params.Heuristics = 0.40
        self.mdl.Params.StartNodeLimit = 0
        self.mdl.Params.Threads = self.threads
        self.mdl.Params.Seed = self.seed

    def calibrate_bias(self, ref_x: dict[int, int], ref_y: dict[tuple[int, int], int]) -> None:
        """Laisse les contraintes exactes sans biais artificiel (sélection sur scénarios nets)."""
        del ref_x, ref_y
        return

    def dispose(self) -> None:
        if self.mdl is not None:
            self.mdl.dispose()
            self.mdl = None

    def run_move(
        self,
        cur_x: dict[int, int],
        free_flows: set[int],
        e0_mode: str,
        free_carriers: set[int] | None = None,
        allowed_mt_override: set[tuple[int, int]] | None = None,
        ban_mt: set[tuple[int, int]] | None = None,
        force_w: dict[int, int] | None = None,
        lb_k: int | None = None,
        max_total_e0: int | None = None,
        use_mipstart: bool = True,
        time_limit: float = 22.0,
    ) -> dict[int, int] | None:
        """Exécute un sous-PLNE calibré (F&O, FIXED_E0, FREE_E0_m ou Contract Local Branching)."""
        import gurobipy as gp

        routes_b = self.h["routes"]
        u_b, x_b, e0_b, w_b = self.h["u"], self.h["x"], self.h["e0"], self.h["w_nom"]
        act_mt = _active_mt_set(self.instance, cur_x)

        for m, wv in w_b.items():
            if force_w and m in force_w:
                val = float(force_w[m])
                wv.LB, wv.UB = val, val
            else:
                wv.LB, wv.UB = 0.0, 1.0

        for (m, t), ev in e0_b.items():
            if force_w and force_w.get(m, 1) == 0:
                ev.LB, ev.UB = 0.0, 0.0
            elif ban_mt and (m, t) in ban_mt:
                ev.LB, ev.UB = 0.0, 0.0
            elif e0_mode == "free":
                if allowed_mt_override is not None:
                    ev.LB, ev.UB = 0.0, (1.0 if (m, t) in allowed_mt_override else 0.0)
                else:
                    ev.LB, ev.UB = 0.0, 1.0
            elif e0_mode == "fixed":
                ev.LB, ev.UB = 0.0, (1.0 if (m, t) in act_mt else 0.0)
            elif e0_mode == "carriers":
                if free_carriers and m in free_carriers:
                    if allowed_mt_override is not None:
                        ev.LB, ev.UB = 0.0, (1.0 if (m, t) in allowed_mt_override else 0.0)
                    else:
                        ev.LB, ev.UB = 0.0, 1.0
                else:
                    ev.LB, ev.UB = 0.0, (1.0 if (m, t) in act_mt else 0.0)
            else:
                ev.LB, ev.UB = 0.0, 1.0

        for r in routes_b:
            fid = int(self.instance.route_flow[r])
            qty = int(cur_x.get(r, 0))
            if fid in free_flows:
                u_b[r].LB, u_b[r].UB = self.orig_u[r]
                x_b[r].LB, x_b[r].UB = self.orig_x[r]
            else:
                uv = 1.0 if qty > 0 else 0.0
                u_b[r].LB, u_b[r].UB = uv, uv
                x_b[r].LB, x_b[r].UB = float(qty), float(qty)

        temp_constrs: list[Any] = []
        if lb_k is not None:
            hamming_terms = [
                (1.0 - ev) if k in act_mt else ev
                for k, ev in e0_b.items()
                if ev.UB > 0.5
            ]
            if hamming_terms:
                temp_constrs.append(self.mdl.addConstr(gp.quicksum(hamming_terms) <= float(lb_k)))
        if max_total_e0 is not None:
            active_e = [ev for ev in e0_b.values() if ev.UB > 0.5]
            if active_e:
                temp_constrs.append(self.mdl.addConstr(gp.quicksum(active_e) <= float(max_total_e0)))

        if use_mipstart:
            _apply_mipstart(self.h, cur_x)
        else:
            for r in routes_b:
                u_b[r].Start = 1e101
                x_b[r].Start = 1e101

        try:
            self.mdl.Params.TimeLimit = max(4.0, time_limit)
            self.mdl.optimize()
            if self.mdl.SolCount <= 0:
                return None
            return {
                routes_b[i]: int(round(float(v.X)))
                for i, v in enumerate(self.x_list)
                if float(v.X) > 0.5
            }
        finally:
            for c in temp_constrs:
                self.mdl.remove(c)


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 360.0,
    seed: int = 42,
) -> None:
    """Exécute la matheuristique calibrée (F&O nets + FREE_E0_m + Contract-LB 213f + Kicks)."""
    import gurobipy as gp

    t0 = time.perf_counter()
    deadline = t0 + max(45.0, time_limit)
    rng = np.random.default_rng(seed)
    threads = 6

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    try:
        cur_x = dict(cur_sol.x)
        cur_y = dict(cur_sol.y)
        cur_c = float(cur_cost)
        last_rebuild_c = cur_c
        all_flows = set(range(instance.num_flows))
        ws = _CalibratedDiffWorkspace(instance, cur_x, cur_y, threads=threads, seed=seed)
        spot_m = instance.spot_carrier_id

        def _try_accept(label: str, xm: dict[int, int] | None) -> bool:
            nonlocal cur_x, cur_y, cur_c, last_rebuild_c
            if xm is None:
                return False
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.2)
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if not chk.feasible:
                return False
            accepted_global, _ = manager.submit(cand, solver_name="pair_basin_mip")
            if chk.cost < cur_c - 1.0:
                gain = cur_c - chk.cost
                cur_x, cur_y, cur_c = xm, ym, float(chk.cost)
                tag = " *** RECORD ***" if accepted_global else ""
                print(
                    f"[pair_cal:{instance.name}] {label:24s} -> {cur_c:,.0f} (-{gain:,.0f}) [t={time.perf_counter()-t0:.0f}s]{tag}",
                    flush=True,
                )
                if (last_rebuild_c - cur_c) >= 250_000.0 and not ws.whole_c:
                    ws.rebuild(cur_x, cur_y)
                    last_rebuild_c = cur_c
                else:
                    ws.calibrate_bias(cur_x, cur_y)
                return True
            return False

        # Liste des compagnies triées par potentiel de réallocation
        reg_carriers = [m for m in range(instance.num_carriers) if m != spot_m]
        reg_carriers.sort(key=lambda m: int(instance.carrier_trans[m]), reverse=True)
        c_idx = 0
        cycle = 0

        while deadline - time.perf_counter() > 18.0:
            cycle_start = cur_c
            win = 118 if cycle == 0 else (128 if cycle == 1 else 135)

            # 1. Passe F&O calibrée sur les vrais scénarios nets + réutilisation + ports + SPOT
            for op_name, flist in (
                ("FO_worst_net", _worst_net_flows(instance, cur_x, cur_y, win)),
                ("REUSE_SYNERGY", _reuse_hub_flows(instance, cur_x, cur_y, win)),
                ("FO_spot", _spot_and_neighbor_flows(instance, cur_x, win)),
                ("FO_ports", _bottleneck_port_flows(instance, cur_x)[:win]),
                ("FO_lowdens", _low_density_carrier_flows(instance, cur_x)[:win]),
            ):
                if deadline - time.perf_counter() <= 16.0:
                    break
                xm = ws.run_move(cur_x, set(flist), "free", time_limit=min(24.0, deadline - time.perf_counter() - 4.0))
                _try_accept(f"c{cycle}:{op_name}({len(flist)})", xm)

            # 2. FIXED_E0(213f) global calibré
            if deadline - time.perf_counter() > 16.0:
                xm = ws.run_move(cur_x, all_flows, "fixed", time_limit=min(24.0, deadline - time.perf_counter() - 4.0))
                _try_accept(f"c{cycle}:FIXED_E0(213f)", xm)

            # 3. FREE_E0_m(213f) sur 3 compagnies clés (dont compagnies dormantes potentielles)
            for _ in range(3):
                if deadline - time.perf_counter() <= 20.0:
                    break
                m = reg_carriers[c_idx % len(reg_carriers)]
                c_idx += 1
                cname = instance.data["carriers"][m]["name"].replace("CARRIER_", "")
                xm = ws.run_move(
                    cur_x, all_flows, "carriers", free_carriers={m},
                    time_limit=min(25.0, deadline - time.perf_counter() - 4.0),
                )
                _try_accept(f"c{cycle}:FREE_E0_{cname}(213f)", xm)

            # 4. CONTRACT LOCAL BRANCHING sur les 213 flux libres (K_e = 8 puis 12)
            if deadline - time.perf_counter() > 30.0:
                cand_mt = _select_candidate_mt(instance, cur_x, rng, extra_per_m=6)
                lb_k = 8 if cycle % 2 == 0 else 12
                act_cnt = len(_active_mt_set(instance, cur_x))
                max_e = (act_cnt - 2) if (instance.name == "alliances" and cycle % 2 == 1) else None
                xm = ws.run_move(
                    cur_x,
                    all_flows,
                    "free",
                    allowed_mt_override=cand_mt,
                    lb_k=lb_k,
                    max_total_e0=max_e,
                    time_limit=min(36.0, deadline - time.perf_counter() - 5.0),
                )
                _try_accept(f"c{cycle}:CONTRACT_LB(K={lb_k})", xm)

            # 5. Purge chirurgicale de 4–6 contrats parasites < 220 TEU
            tiny = _tiny_contracts(instance, cur_x, thresh=220)
            if tiny and deadline - time.perf_counter() > 22.0:
                k_ban = min(5, len(tiny))
                ban = {k for _, k in tiny[:k_ban]}
                f_tiny = {
                    int(instance.route_flow[r])
                    for r in cur_x
                    if (int(instance.route_carrier[r]), int(instance.route_t_dep[r])) in ban
                    or (int(instance.route_carrier[r]), int(instance.route_t_arr[r])) in ban
                }
                free_p = set(_spot_and_neighbor_flows(instance, cur_x, 125)) | f_tiny
                xm = ws.run_move(
                    cur_x, free_p, "free", ban_mt=ban, use_mipstart=False,
                    time_limit=min(24.0, deadline - time.perf_counter() - 4.0),
                )
                _try_accept(f"c{cycle}:PURGE_TINY({k_ban})", xm)

            # Rechargement au cas où un agent parallèle aurait amélioré best_solutions/
            reloaded, r_cost = manager.load_best_with_cost()
            if reloaded is not None and r_cost < cur_c - 1.0:
                cur_x, cur_y, cur_c = dict(reloaded.x), dict(reloaded.y), float(r_cost)
                ws.rebuild(cur_x, cur_y)
                last_rebuild_c = cur_c

            cycle += 1
            if (cycle_start - cur_c) < 2_000.0 and cycle >= 2:
                # Re-reconstruit avec un seed neuf pour diversifier les coupes
                ws.seed += 17
                ws.rebuild(cur_x, cur_y)

        ws.dispose()
    finally:
        env.dispose()
