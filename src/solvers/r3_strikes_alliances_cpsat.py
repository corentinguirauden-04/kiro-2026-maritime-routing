"""Spécialiste OR-Tools CP-SAT LNS chirurgical dédié `strikes`, `alliances` et `reliability`.

Conçu pour fonctionner en parallèle du solveur principal Gurobi (100 % CP-SAT +
SciPy HiGHS, zéro Gurobi, 4 workers CPU max) via des voisinages LNS structurés
de 35 à 55 flux libres :
- `strikes` : transfert des 68 flux SPOT non forcés vers `CARRIER_H` (`m=9`),
  `CARRIER_I` (`m=6`), `E` et `G`, déblocage des ports saturés, libération
  atomique des contrats faibles (< 200 TEU) et sonde d'ouverture de `CARRIER_C`
  (`m=8`, 50 flux libres + descente dédiée si prometteuse).
- `alliances` : élimination par vagues de 4–6 contrats parasites (< 200 TEU)
  avec réallocation simultanée des slots `max_sites` aux gros flux SPOT (modèle
  exact `save_m` dans CP-SAT), plus sonde dédiée forçant `CARRIER_C` (`m=8`)
  fermé (1 002 TEU pour 2,08 M$ fixe) avec descente multi-passes dans le bassin.
- `reliability` : récupération de la réutilisation `y` sur les 14 sites à
  `reutil > 0` (en particulier les sites sous-utilisés et les pires scénarios)
  et purge des contrats faibles (< 200 TEU), en gardant `CARRIER_A` et
  `CARRIER_D` fermés.

Chaque incumbent améliorant est poli en réutilisation `y` exacte Min-Max via
SciPy HiGHS (LP + MILP `mip_rel_gap=0.0`) avant toute soumission via
``manager.submit()``.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from ortools.sat.python import cp_model

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers import baseline as baseline_solver
from src.solvers.exact_cpsat import (
    _InstanceMeta,
    _analyze_instance,
    _eval_x_scenarios,
    _eval_y_worst_cost,
    _match_marginals_to_y,
    compute_minmax_reuse,
)
from src.solvers.r2_cpsat_basin import (
    _build_basin_cp_model,
    _carrier_name_map,
    _contract_flow_groups,
    _find_weak_contracts,
    _repair_x_to_spot,
)

SOLVER_NAME = "r3_strikes_alliances_cpsat"
MAX_CPU_WORKERS = 4

# Statistiques détaillées de la dernière exécution par instance.
LAST_STATS: dict[str, dict[str, Any]] = {}


@dataclass
class _SurgicalMove:
    """Spécification d'un sous-problème CP-SAT LNS chirurgical."""

    name: str
    free_flows: set[int]
    focus_carriers: set[int] = field(default_factory=set)
    force_open_carriers: set[int] = field(default_factory=set)
    force_close_carriers: set[int] = field(default_factory=set)
    forbid_contracts: set[tuple[int, int]] = field(default_factory=set)
    boost_target_vol: dict[int, int] = field(default_factory=dict)
    boost_weight: int = 0
    include_reuse: bool = True
    max_routes_per_flow: int = 8
    time_weight: float = 1.0


def _precompute_avoidable_spot_flows(instance: Instance) -> np.ndarray:
    """Identifie les flux pouvant éviter SPOT (au moins 1 route sûre ou 1 paire disjointe)."""
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    avoidable = np.zeros(instance.num_flows, dtype=np.bool_)

    for fid in range(instance.num_flows):
        rs = instance.flow_routes[fid]
        reg_rs = [int(r) for r in rs if int(instance.route_carrier[int(r)]) != spot_m]
        if not reg_rs:
            continue
        if any(not np.any(dis[:, r]) for r in reg_rs):
            avoidable[fid] = True
            continue
        if len(reg_rs) >= 2:
            d_mat = dis[:, reg_rs]
            found = False
            for i in range(len(reg_rs)):
                di = d_mat[:, i]
                for j in range(i + 1, len(reg_rs)):
                    if not np.any(di & d_mat[:, j]):
                        found = True
                        break
                if found:
                    break
            avoidable[fid] = found
    return avoidable


def _eval_net_scenarios(
    instance: Instance,
    base_sc: np.ndarray,
    y_map: dict[tuple[int, int], int],
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule ``(net_sc, savings_sc)`` scénario par scénario pour ``y_map``."""
    num_s = instance.num_scenarios
    if not y_map:
        return base_sc.copy(), np.zeros(num_s, dtype=np.int64)
    r1s = np.array([k[0] for k in y_map], dtype=np.int64)
    r2s = np.array([k[1] for k in y_map], dtype=np.int64)
    vals = np.array(list(y_map.values()), dtype=np.int64)
    gains = (
        instance.route_truck_arr_cost[r1s] + instance.route_truck_dep_cost[r2s]
    ) * vals
    alive = (~instance.scenario_disabled[:, r1s]) & (~instance.scenario_disabled[:, r2s])
    savings = alive.astype(np.int64) @ gains
    return base_sc - savings, savings


def _select_surgical_routes(
    instance: Instance,
    meta: _InstanceMeta,
    ref_x: dict[int, int],
    free_flows: set[int],
    focus_carriers: set[int],
    exclude_carriers: set[int],
    forbid_contracts: set[tuple[int, int]],
    worst_scens: list[int],
    max_routes_per_flow: int = 8,
) -> dict[int, list[int]]:
    """Sélectionne un jeu riche mais compact de routes (coût, sites déjà ouverts, secours et réutil)."""
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    reutil_set = set(meta.reutil_sites)
    ws_arr = np.asarray(worst_scens[:6], dtype=np.int64) if worst_scens else np.zeros(0, dtype=np.int64)

    # Identifie les contrats (m, t) déjà ouverts sur les flux FIGÉS (coût fixe marginal nul !).
    fixed_open_mt: set[tuple[int, int]] = set()
    for r, q in ref_x.items():
        if q <= 0:
            continue
        fid_r = int(instance.route_flow[r])
        if fid_r in free_flows:
            continue
        m_r = int(instance.route_carrier[r])
        if m_r == spot_m:
            continue
        fixed_open_mt.add((m_r, int(instance.route_t_dep[r])))
        fixed_open_mt.add((m_r, int(instance.route_t_arr[r])))

    selected: dict[int, list[int]] = {}
    for fid in free_flows:
        rs = instance.flow_routes[fid]
        keep: set[int] = set()
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            keep.add(r_sp)

        td_f = int(instance.flow_t_dep[fid])
        ta_f = int(instance.flow_t_arr[fid])
        n_f = max(1, int(instance.flow_n[fid]))
        dep_reut = td_f in reutil_set
        arr_reut = ta_f in reutil_set

        by_carrier: dict[int, list[int]] = defaultdict(list)
        for r in rs:
            ri = int(r)
            m = int(instance.route_carrier[ri])
            if m in exclude_carriers:
                continue
            if m != spot_m and forbid_contracts:
                if (m, td_f) in forbid_contracts or (m, ta_f) in forbid_contracts:
                    continue
            if ref_x.get(ri, 0) > 0:
                keep.add(ri)
            if m != spot_m:
                by_carrier[m].append(ri)

        ranked: list[tuple[int, float, int, list[int]]] = []
        for m, r_list in by_carrier.items():
            r_list.sort(key=lambda r: int(instance.route_unit_cost[r]))
            both_open = ((m, td_f) in fixed_open_mt) and ((m, ta_f) in fixed_open_mt)
            one_open = ((m, td_f) in fixed_open_mt) or ((m, ta_f) in fixed_open_mt)
            # Priorise les compagnies qui couvrent DÉJÀ les deux sites (indispensable pour
            # absorber les backups 1-TEU à coût fixe marginal nul !) et les compagnies focus.
            if both_open:
                prio = 0
                keep.add(r_list[0])
            elif m in focus_carriers:
                prio = 1
            elif one_open:
                prio = 2
            else:
                prio = 3
            new_sites = (0 if (m, td_f) in fixed_open_mt else 1) + (
                0 if (ta_f == td_f or (m, ta_f) in fixed_open_mt) else 1
            )
            eff_cost = float(instance.route_unit_cost[r_list[0]]) + (
                0.35 * float(new_sites * int(instance.carrier_fixed_cost[m])) / float(n_f)
            )
            ranked.append((prio, eff_cost, m, r_list))
        ranked.sort(key=lambda it: (it[0], it[1]))

        for prio, _ec, m, r_list in ranked:
            if len(keep) >= max_routes_per_flow and prio >= 2:
                break
            r0 = r_list[0]
            keep.add(r0)

            # Compagnie focus : conserve la 2e meilleure route (déblocage ports / réutilisation).
            if m in focus_carriers and len(r_list) > 1 and len(keep) < max_routes_per_flow + 2:
                keep.add(r_list[1])

            # Sur site réutilisable : ajoute la route minimisant le coût net avec réutilisation.
            if (dep_reut or arr_reut) and len(r_list) > 1 and (prio <= 1 or len(keep) < max_routes_per_flow):
                best_reut_r = min(
                    r_list,
                    key=lambda r: int(instance.route_unit_cost[r])
                    - (int(instance.route_truck_dep_cost[r]) if dep_reut else 0)
                    - (int(instance.route_truck_arr_cost[r]) if arr_reut else 0),
                )
                keep.add(best_reut_r)

            # Sur pannes partielles : garantit une route de secours disjointe sur les pires scénarios.
            if not meta.carrier_whole_scen[m] and len(r_list) > 1:
                if prio <= 1 or len(keep) < max_routes_per_flow:
                    d0 = dis[:, r0]
                    if np.any(d0):
                        best_alt = -1
                        best_key: tuple[int, int, int] = (10**9, 10**9, 10**9)
                        for r_alt in r_list[1:]:
                            da = dis[:, r_alt]
                            ov_ws = int(np.sum(d0[ws_arr] & da[ws_arr])) if ws_arr.size > 0 else 0
                            ov_all = int(np.sum(d0 & da))
                            k = (ov_ws, ov_all, int(instance.route_unit_cost[r_alt]))
                            if k < best_key:
                                best_key = k
                                best_alt = r_alt
                                if ov_ws == 0 and ov_all == 0:
                                    break
                        if best_alt >= 0:
                            keep.add(best_alt)

        selected[fid] = sorted(keep)
    return selected


def _solve_surgical_subproblem(
    instance: Instance,
    meta: _InstanceMeta,
    manager: SolutionManager[Instance, Solution],
    base_x: dict[int, int],
    base_y: dict[tuple[int, int], int],
    move: _SurgicalMove,
    worst_scens: list[int],
    time_limit: float,
    seed: int,
    global_best_cost: float,
    cur_cost: float,
) -> tuple[str, dict[int, int] | None, dict[tuple[int, int], int] | None, float, float, float]:
    """Construit et résout un sous-problème CP-SAT (4 workers) + HiGHS exact sur chaque incumbent."""
    t0 = time.perf_counter()

    # Prépare le point d'ancrage et le hint réalisable si fermeture/interdiction active.
    ref_x = base_x
    ref_y = base_y
    hint_mode = "full"
    z_ub = int(cur_cost) + 1_500_000
    fallback_sol: tuple[dict[int, int], dict[tuple[int, int], int], float] | None = None

    if move.force_close_carriers or move.forbid_contracts:
        needs_repair = any(
            q > 0
            and (
                int(instance.route_carrier[r]) in move.force_close_carriers
                or (int(instance.route_carrier[r]), int(instance.route_t_dep[r]))
                in move.forbid_contracts
                or (int(instance.route_carrier[r]), int(instance.route_t_arr[r]))
                in move.forbid_contracts
            )
            for r, q in base_x.items()
        )
        if needs_repair:
            rep_x = _repair_x_to_spot(
                instance, base_x, move.force_close_carriers, move.forbid_contracts
            )
            rep_y, rep_c = compute_minmax_reuse(instance, rep_x, meta, solve_mip=False)
            chk = manager.adapter.check_solution(instance, Solution(x=rep_x, y=rep_y))
            if chk.feasible:
                ref_x = rep_x
                ref_y = rep_y
                fallback_sol = (rep_x, rep_y, float(rep_c))
                z_ub = max(int(rep_c) + 8_000_000, int(cur_cost) + 12_000_000)
            else:
                hint_mode = "none"
                z_ub = int(cur_cost * 1.18)

    if move.force_open_carriers:
        z_ub = max(z_ub, int(cur_cost * 1.15))

    # Garantit que tout flux actuellement sur une compagnie fermée ou un contrat interdit est libre.
    free_flows = set(move.free_flows)
    if move.force_close_carriers or move.forbid_contracts:
        for r, q in base_x.items():
            if q <= 0:
                continue
            m = int(instance.route_carrier[r])
            td = int(instance.route_t_dep[r])
            ta = int(instance.route_t_arr[r])
            if (
                m in move.force_close_carriers
                or (m, td) in move.forbid_contracts
                or (m, ta) in move.forbid_contracts
            ):
                free_flows.add(int(instance.route_flow[r]))

    cand_routes = _select_surgical_routes(
        instance=instance,
        meta=meta,
        ref_x=ref_x,
        free_flows=free_flows,
        focus_carriers=move.focus_carriers,
        exclude_carriers=move.force_close_carriers,
        forbid_contracts=move.forbid_contracts,
        worst_scens=worst_scens,
        max_routes_per_flow=move.max_routes_per_flow,
    )

    model, extract_fn = _build_basin_cp_model(
        instance=instance,
        meta=meta,
        base_x=ref_x,
        base_y=ref_y,
        free_flows=free_flows,
        cand_routes_map=cand_routes,
        include_reuse=move.include_reuse,
        force_open_carriers=move.force_open_carriers,
        force_close_carriers=move.force_close_carriers,
        boost_target_vol=move.boost_target_vol,
        boost_weight=move.boost_weight,
        z_upper_bound=z_ub,
        hint_mode=hint_mode,
    )
    build_dt = time.perf_counter() - t0
    solve_budget = max(1.5, float(time_limit) - build_dt)

    state: dict[str, Any] = {
        "local_best_cost": float("inf"),
        "local_best_x": None,
        "local_best_y": None,
        "global_best_cost": global_best_cost,
        "submitted_gains": 0,
    }

    def evaluate_incumbent(
        raw_sol: tuple[dict[int, int], dict[int, int], dict[int, int], dict[tuple[int, int], int]],
        is_final: bool,
    ) -> None:
        x_map, yo_map, yi_map, fixed_y_part = raw_sol

        # Évaluation rapide d'abord si whole_carrier + marginales CP-SAT, puis polissage HiGHS exact
        # sur tout incumbent améliorant avant soumission !
        if meta.whole_carrier_scens and (yo_map or fixed_y_part) and not is_final:
            y_fast = dict(fixed_y_part)
            y_fast.update(_match_marginals_to_y(instance, yo_map, yi_map))
            _, _, base_sc, _, _ = _eval_x_scenarios(instance, x_map)
            fast_cost = float(_eval_y_worst_cost(instance, base_sc, y_fast))
            # Ne dépense un appel HiGHS MILP que si on est proche du record ou du meilleur local.
            if fast_cost < min(state["local_best_cost"], state["global_best_cost"]) + 80_000.0:
                y_opt, exact_c = compute_minmax_reuse(
                    instance, x_map, meta, solve_mip=True, mip_time_limit=0.25
                )
                if float(exact_c) <= fast_cost:
                    y_map = y_opt
                    true_cost = float(exact_c)
                else:
                    y_map = y_fast
                    true_cost = fast_cost
            else:
                y_map = y_fast
                true_cost = fast_cost
        else:
            # Sur pannes partielles : LP + arrondi ultra-rapide dans le callback, puis MILP exact
            # dès qu'on s'approche du record ou sur l'incumbent final avant soumission !
            if is_final:
                y_map, exact_c = compute_minmax_reuse(
                    instance, x_map, meta, solve_mip=True, mip_time_limit=0.45
                )
                true_cost = float(exact_c)
            else:
                y_lp, lp_c = compute_minmax_reuse(
                    instance, x_map, meta, solve_mip=False
                )
                if float(lp_c) < min(state["local_best_cost"], state["global_best_cost"]) + 60_000.0:
                    y_opt, exact_c = compute_minmax_reuse(
                        instance, x_map, meta, solve_mip=True, mip_time_limit=0.25
                    )
                    if float(exact_c) <= float(lp_c):
                        y_map = y_opt
                        true_cost = float(exact_c)
                    else:
                        y_map = y_lp
                        true_cost = float(lp_c)
                else:
                    y_map = y_lp
                    true_cost = float(lp_c)

        if true_cost < state["local_best_cost"] - 1e-9 or state["local_best_x"] is None:
            state["local_best_cost"] = true_cost
            state["local_best_x"] = x_map
            state["local_best_y"] = y_map

        if true_cost < state["global_best_cost"] - 1e-9:
            sol = Solution(x=x_map, y=y_map)
            accepted, res = manager.submit(sol, solver_name=SOLVER_NAME)
            if res.feasible and res.cost < state["global_best_cost"] - 1e-9:
                state["global_best_cost"] = res.cost
                state["submitted_gains"] += 1
                if res.cost < state["local_best_cost"] - 1e-9:
                    state["local_best_cost"] = res.cost
                    state["local_best_x"] = x_map
                    state["local_best_y"] = y_map
            elif accepted and res.feasible:
                state["global_best_cost"] = min(state["global_best_cost"], res.cost)
                state["submitted_gains"] += 1

    class _SurgicalCallback(cp_model.CpSolverSolutionCallback):
        def __init__(self) -> None:
            super().__init__()
            self.last_cp_obj = float("inf")
            self.last_eval_t = 0.0

        def on_solution_callback(self) -> None:
            obj = float(self.objective_value)
            if obj < self.last_cp_obj - 1e-9:
                self.last_cp_obj = obj
                now = time.perf_counter()
                min_gap = 0.40 if meta.whole_carrier_scens else 0.85
                if (now - self.last_eval_t) < min_gap:
                    return
                self.last_eval_t = now
                raw = extract_fn(self.value)
                evaluate_incumbent(raw, is_final=False)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = solve_budget
    solver.parameters.num_search_workers = MAX_CPU_WORKERS
    solver.parameters.random_seed = int(seed)
    solver.parameters.log_search_progress = False
    solver.parameters.repair_hint = True
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.symmetry_level = 0

    cb = _SurgicalCallback()
    status = solver.solve(model, cb)
    status_name = solver.status_name(status)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        final_raw = extract_fn(solver.value)
        evaluate_incumbent(final_raw, is_final=True)
    elif fallback_sol is not None and state["local_best_x"] is None:
        state["local_best_x"], state["local_best_y"], state["local_best_cost"] = fallback_sol

    return (
        status_name,
        state["local_best_x"],
        state["local_best_y"],
        state["local_best_cost"],
        state["global_best_cost"],
        build_dt,
    )


# ---------------------------------------------------------------------------
# Générateurs de voisinages chirurgicaux par instance (35 à 55 flux libres)
# ---------------------------------------------------------------------------


def _build_strikes_move(
    instance: Instance,
    meta: _InstanceMeta,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    avoidable_spot: np.ndarray,
    cname: dict[str, int],
    mode: str,
    iteration: int,
    rng: np.random.Generator,
    force_open_C: bool = False,
) -> _SurgicalMove:
    """Construit un voisinage chirurgical (38–54 flux) dédié à ``strikes``."""
    num_f = instance.num_flows
    spot_m = instance.spot_carrier_id
    mA = cname.get("CARRIER_A", 2)
    mC = cname.get("CARRIER_C", 8)
    mD = cname.get("CARRIER_D", 5)
    mE = cname.get("CARRIER_E", 1)
    mG = cname.get("CARRIER_G", 3)
    mH = cname.get("CARRIER_H", 9)
    mI = cname.get("CARRIER_I", 6)

    x_nom, x_scen, base_sc, port_load, carrier_load = _eval_x_scenarios(instance, cur_x)
    net_sc, _ = _eval_net_scenarios(instance, base_sc, cur_y)
    top_ws = np.argsort(-net_sc)[:6].tolist()

    flow_spot_vol = np.zeros(num_f, dtype=np.int64)
    flow_carriers: list[set[int]] = []
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            flow_spot_vol[fid] = int(x_nom[r_sp])
        flow_carriers.append({int(instance.route_carrier[int(r)]) for r in rs if x_nom[int(r)] > 0})

    # Flux SPOT non forcés triés par volume SPOT décroissant (avec légère diversification).
    nf_spot = [
        fid for fid in range(num_f) if flow_spot_vol[fid] > 0 and bool(avoidable_spot[fid])
    ]
    nf_spot.sort(key=lambda f: (int(flow_spot_vol[f]), int(instance.flow_n[f])), reverse=True)

    # Ports saturés (slack == 0 ou util >= 0.92).
    port_slack = instance.port_manut - np.max(port_load, axis=0)
    port_util = np.max(port_load, axis=0) / np.maximum(1.0, instance.port_manut.astype(np.float64))
    hot_ports = {int(p) for p in range(instance.num_ports) if port_util[p] >= 0.90 or port_slack[p] <= 300}

    weak_list = _find_weak_contracts(instance, x_nom, threshold_teu=200)
    mt_groups = _contract_flow_groups(instance, x_nom)
    base_close = {mA, mD} if force_open_C else {mA, mC, mD}

    selected: set[int] = set()

    if mode == "strikes_open_C":
        # 50 flux libres : top flux éligibles sur CARRIER_C (hubs <= 9) + déblocage ports + H/I.
        target = 50
        c_cands: list[tuple[float, int, int, int]] = []
        site_sc = np.zeros(instance.num_sites, dtype=np.float64)
        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            rc = rs[instance.route_carrier[rs] == mC]
            if rc.size == 0:
                continue
            cur_c = int(np.dot(x_nom[rs], instance.route_unit_cost[rs]))
            best_c = int(instance.route_unit_cost[rc].min()) * int(instance.flow_n[fid])
            gain = float(cur_c - best_c)
            bonus = 500.0 * float(flow_spot_vol[fid]) if avoidable_spot[fid] else 0.0
            sc_v = gain + bonus
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            if sc_v > -400.0 * int(instance.flow_n[fid]):
                w = max(50.0 * int(instance.flow_n[fid]), sc_v)
                site_sc[td] += w
                site_sc[ta] += w
                c_cands.append((sc_v, fid, td, ta))

        top_hubs = set(np.argsort(-site_sc)[: int(instance.carrier_max_sites[mC]) + 1].tolist())
        c_cands.sort(
            key=lambda it: (
                int(it[2] in top_hubs) + int(it[3] in top_hubs),
                it[0],
            ),
            reverse=True,
        )
        for _, fid, _, _ in c_cands[:32]:
            selected.add(fid)

        # Ajoute des gros flux SPOT non forcés et des flux de déblocage portuaire sur I/E/G/H.
        for fid in nf_spot[:8]:
            if len(selected) < target - 10:
                selected.add(fid)

        relieve: list[tuple[int, int, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            p_hit = sum(
                1
                for r in act
                if int(instance.route_p_dep[int(r)]) in hot_ports
                or int(instance.route_p_arr[int(r)]) in hot_ports
            )
            if p_hit > 0:
                on_hi = int(bool(flow_carriers[fid] & {mH, mI, mE, mG}))
                relieve.append((on_hi, p_hit * int(instance.flow_n[fid]), fid))
        relieve.sort(reverse=True)
        for _, _, fid in relieve[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name="strikes_open_C",
            free_flows=selected,
            focus_carriers={mC, mH, mI, mE, mG},
            force_open_carriers={mC},
            force_close_carriers={mA, mD},
            boost_target_vol={mH: 7600},
            boost_weight=35,
            include_reuse=True,
            max_routes_per_flow=7,
            time_weight=1.35,
        )

    # Ajuste légèrement les fenêtres : 42-48 flux sur strikes (max_routes=7), 44-52 sur alliances, 38-44 sur reliability.
    if mode == "strikes_spot_to_HI":
        target = 44
        # 1) Libération atomique des contrats faibles de H et I (libère les slots 12/12 et 15/15 !).
        hi_weak = [w for w in weak_list if w[2] in (mH, mI, mE, mG)]
        for _rat, _vol, m, t in hi_weak:
            grp = mt_groups.get((m, t), set())
            if grp and len(grp) <= 4 and len(selected | grp) <= 14:
                selected.update(grp)

        # 2) Top flux SPOT non forcés (en priorité les 10 plus gros + ceux ayant des routes sur H/I).
        spot_hi = []
        for idx, fid in enumerate(nf_spot):
            rs = instance.flow_routes[fid]
            has_h = int(np.any(instance.route_carrier[rs] == mH))
            has_i = int(np.any(instance.route_carrier[rs] == mI))
            jitter = float(rng.uniform(0.85, 1.15)) if idx >= 6 else 1.0
            score = (float(flow_spot_vol[fid]) + 350.0 * has_h + 200.0 * has_i) * jitter
            spot_hi.append((score, fid))
        spot_hi.sort(reverse=True)
        for _, fid in spot_hi[:22]:
            if len(selected) >= target - 14:
                break
            selected.add(fid)

        # 3) Flux de H et flux occupant les ports saturés sur I/E/G pour transférer en cascade.
        ports_needed: set[int] = set()
        for fid in selected:
            if flow_spot_vol[fid] > 0:
                for r in instance.flow_routes[fid]:
                    ri = int(r)
                    if int(instance.route_carrier[ri]) in (mH, mI, mE, mG):
                        pd, pa = int(instance.route_p_dep[ri]), int(instance.route_p_arr[ri])
                        if pd in hot_ports:
                            ports_needed.add(pd)
                        if pa in hot_ports:
                            ports_needed.add(pa)

        cascade: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            p_hit = sum(
                1
                for r in act
                if int(instance.route_p_dep[int(r)]) in ports_needed
                or int(instance.route_p_arr[int(r)]) in ports_needed
            )
            has_h = int(np.any(instance.route_carrier[rs] == mH))
            on_h = int(mH in flow_carriers[fid])
            on_ieg = int(bool(flow_carriers[fid] & {mI, mE, mG}))
            if p_hit > 0 or on_h or has_h:
                sc_val = (
                    p_hit * 250_000.0
                    + (180_000.0 if (on_ieg and has_h) else 0.0)
                    + (120_000.0 if on_h else 0.0)
                    + float(instance.flow_n[fid]) * 120.0
                    + float(rng.uniform(0.0, 45_000.0))
                )
                cascade.append((sc_val, fid))
        cascade.sort(reverse=True)
        for _, fid in cascade[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name="strikes_spot_to_HI",
            free_flows=selected,
            focus_carriers={mH, mI, mE, mG},
            force_close_carriers=base_close,
            include_reuse=True,
            max_routes_per_flow=7,
            time_weight=1.15,
        )

    if mode == "strikes_H_scaleup":
        target = 44
        # Libère les flux actuels de H (16 flux !) + contrats faibles de H + meilleurs candidats vers H + SPOT !
        h_active = [fid for fid in range(num_f) if mH in flow_carriers[fid]]
        selected.update(h_active[:18])

        # Candidats sur E/G/I/F/SPOT pouvant basculer sur H (libère E/G/I pour absorber les gros SPOT).
        h_cands: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            rh = rs[instance.route_carrier[rs] == mH]
            if rh.size == 0:
                continue
            cur_c = int(np.dot(x_nom[rs], instance.route_unit_cost[rs]))
            best_h = int(instance.route_unit_cost[rh].min()) * int(instance.flow_n[fid])
            gain = float(cur_c - best_h)
            is_sp = 1.0 if (flow_spot_vol[fid] > 0 and avoidable_spot[fid]) else 0.0
            on_ieg = 1.0 if bool(flow_carriers[fid] & {mI, mE, mG}) else 0.0
            sc_v = gain + is_sp * 400_000.0 + on_ieg * 160_000.0 + float(rng.uniform(0.0, 60_000.0))
            h_cands.append((sc_v, fid))
        h_cands.sort(reverse=True)
        for _, fid in h_cands[:18]:
            if len(selected) >= target - 12:
                break
            selected.add(fid)

        # Complète avec les plus gros flux SPOT non forcés (surtout site 17/45/3/4).
        for fid in nf_spot:
            if len(selected) >= target:
                break
            selected.add(fid)

        return _SurgicalMove(
            name="strikes_H_scaleup",
            free_flows=selected,
            focus_carriers={mH, mI, mE, mG},
            force_close_carriers=base_close,
            include_reuse=True,
            max_routes_per_flow=7,
            time_weight=1.1,
        )

    if mode == "strikes_port_unblock_spot":
        target = 42
        # Cible les 6-12 plus gros flux SPOT non forcés + tous les flux qui bloquent leurs ports !
        offset = (iteration // 4) * 4
        spot_batch = nf_spot[:6] + nf_spot[6 + offset : 16 + offset]
        for fid in spot_batch:
            if len(selected) >= 16:
                break
            selected.add(fid)

        # Sites et ports impliqués par ces flux SPOT.
        spot_sites = {int(instance.flow_t_dep[f]) for f in selected} | {
            int(instance.flow_t_arr[f]) for f in selected
        }
        spot_hot_ports: set[int] = set()
        for fid in selected:
            for r in instance.flow_routes[fid]:
                ri = int(r)
                if int(instance.route_carrier[ri]) != spot_m:
                    pd, pa = int(instance.route_p_dep[ri]), int(instance.route_p_arr[ri])
                    if pd in hot_ports:
                        spot_hot_ports.add(pd)
                    if pa in hot_ports:
                        spot_hot_ports.add(pa)

        # Libère les flux bloquant ces ports ou partageant ces sites sur I/E/G/F/H/B.
        blockers: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            p_hit = sum(
                1
                for r in act
                if int(instance.route_p_dep[int(r)]) in spot_hot_ports
                or int(instance.route_p_arr[int(r)]) in spot_hot_ports
            )
            s_hit = int(int(instance.flow_t_dep[fid]) in spot_sites) + int(
                int(instance.flow_t_arr[fid]) in spot_sites
            )
            if p_hit > 0 or s_hit > 0:
                sc_v = (
                    p_hit * 300_000.0
                    + s_hit * 120_000.0
                    + float(instance.flow_n[fid]) * 100.0
                    + float(rng.uniform(0.0, 50_000.0))
                )
                blockers.append((sc_v, fid))
        blockers.sort(reverse=True)
        for _, fid in blockers[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name="strikes_port_unblock_spot",
            free_flows=selected,
            focus_carriers={mI, mE, mG, mH},
            force_close_carriers=base_close,
            include_reuse=True,
            max_routes_per_flow=7,
            time_weight=1.1,
        )

    if mode == "strikes_weak_contracts_reutil":
        target = 42
        # Libère atomiquement 5–7 contrats faibles < 200 TEU + flux des sites de réutilisation + SPOT.
        rot = (iteration // 3) % max(1, len(weak_list))
        ordered_weak = weak_list[rot:] + weak_list[:rot]
        touched_sites: set[int] = set()
        for _rat, _vol, m, t in ordered_weak:
            grp = mt_groups.get((m, t), set())
            if grp and len(grp) <= 5 and len(selected | grp) <= 22:
                selected.update(grp)
                touched_sites.add(t)

        # Flux SPOT non forcés partageant ces sites ou les sites réutilisables.
        reut_set = set(meta.reutil_sites)
        sp_ranked = sorted(
            [f for f in nf_spot if f not in selected],
            key=lambda f: (
                int(int(instance.flow_t_dep[f]) in touched_sites)
                + int(int(instance.flow_t_arr[f]) in touched_sites),
                int(int(instance.flow_t_dep[f]) in reut_set)
                + int(int(instance.flow_t_arr[f]) in reut_set),
                int(flow_spot_vol[f]),
            ),
            reverse=True,
        )
        for fid in sp_ranked[:14]:
            if len(selected) >= target - 10:
                break
            selected.add(fid)

        # Complète avec les flux des sites réutilisables les plus tendus dans les pires scénarios.
        reut_cands: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            if int(instance.flow_t_dep[fid]) in reut_set or int(instance.flow_t_arr[fid]) in reut_set:
                rs = instance.flow_routes[fid]
                ws_c = max(float(np.dot(x_scen[ws, rs], instance.route_unit_cost[rs])) for ws in top_ws[:3])
                reut_cands.append((ws_c + float(rng.uniform(0.0, 80_000.0)), fid))
        reut_cands.sort(reverse=True)
        for _, fid in reut_cands[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name="strikes_weak_contracts_reutil",
            free_flows=selected,
            focus_carriers={mH, mI, mE, mG},
            force_close_carriers=base_close,
            include_reuse=True,
            max_routes_per_flow=8,
            time_weight=1.0,
        )

    # Mode fallback : strikes_worst_scen_coupled (44 flux sur les pires scénarios + SPOT non forcés).
    target = 44
    s0 = meta.nominal_scen_id if meta.has_nominal_scen else 0
    delta_ws: list[tuple[float, int]] = []
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        uc = instance.route_unit_cost[rs]
        c0 = int(np.dot(x_scen[s0, rs], uc))
        cw = max(int(np.dot(x_scen[ws, rs], uc)) for ws in top_ws[:5])
        sp_b = 1800.0 * float(flow_spot_vol[fid]) if avoidable_spot[fid] else 0.0
        delta_ws.append((float(cw - c0) + sp_b + float(rng.uniform(0.0, 50_000.0)), fid))
    delta_ws.sort(reverse=True)
    for _, fid in delta_ws[:target]:
        selected.add(fid)

    return _SurgicalMove(
        name="strikes_worst_scen_coupled",
        free_flows=selected,
        focus_carriers={mH, mI, mE, mG},
        force_close_carriers=base_close,
        include_reuse=True,
        max_routes_per_flow=8,
        time_weight=1.0,
    )


def _build_alliances_move(
    instance: Instance,
    meta: _InstanceMeta,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    cname: dict[str, int],
    mode: str,
    iteration: int,
    rng: np.random.Generator,
    force_close_set: set[int] | None = None,
) -> _SurgicalMove:
    """Construit un voisinage chirurgical (40–54 flux) dédié à ``alliances`` (exact `save_m`)."""
    num_f = instance.num_flows
    mA = cname.get("CARRIER_A", 2)
    mC = cname.get("CARRIER_C", 8)
    mD = cname.get("CARRIER_D", 5)
    mE = cname.get("CARRIER_E", 1)
    mF = cname.get("CARRIER_F", 7)
    mG = cname.get("CARRIER_G", 3)
    mH = cname.get("CARRIER_H", 9)
    mI = cname.get("CARRIER_I", 6)

    x_nom, x_scen, base_sc, port_load, carrier_load = _eval_x_scenarios(instance, cur_x)
    net_sc, _ = _eval_net_scenarios(instance, base_sc, cur_y)
    top_ws = np.argsort(-net_sc)[:5].tolist()

    flow_spot_vol = np.zeros(num_f, dtype=np.int64)
    flow_carriers: list[set[int]] = []
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            flow_spot_vol[fid] = int(x_nom[r_sp])
        flow_carriers.append({int(instance.route_carrier[int(r)]) for r in rs if x_nom[int(r)] > 0})

    weak_list = _find_weak_contracts(instance, x_nom, threshold_teu=200)
    mt_groups = _contract_flow_groups(instance, x_nom)
    extra_close = set(force_close_set) if force_close_set else set()

    selected: set[int] = set()

    if mode == "alliances_close_C":
        # Force CARRIER_C (m=8) fermé : 11 flux actifs + contrats faibles + gros flux SPOT + voisins !
        target = 52
        c_flows = [fid for fid in range(num_f) if mC in flow_carriers[fid]]
        selected.update(c_flows)
        c_sites = {int(instance.flow_t_dep[f]) for f in c_flows} | {
            int(instance.flow_t_arr[f]) for f in c_flows
        }

        # Libère 4–5 contrats faibles (< 200 TEU) sur les autres compagnies pour offrir des slots !
        for _rat, _vol, m, t in weak_list:
            if m == mC:
                continue
            grp = mt_groups.get((m, t), set())
            if grp and len(grp) <= 4 and len(selected | grp) <= 28:
                selected.update(grp)

        # Gros flux SPOT partageant ces sites ou absorbables par I/E/G/F/H.
        spot_cands = sorted(
            [f for f in range(num_f) if flow_spot_vol[f] > 0 and f not in selected],
            key=lambda f: (
                int(int(instance.flow_t_dep[f]) in c_sites)
                + int(int(instance.flow_t_arr[f]) in c_sites),
                int(flow_spot_vol[f]),
            ),
            reverse=True,
        )
        for fid in spot_cands[:14]:
            if len(selected) >= target - 10:
                break
            selected.add(fid)

        # Complète avec des flux voisins sur les sites de C pour faciliter le rééquilibrage.
        nb = [
            (
                int(int(instance.flow_t_dep[f]) in c_sites)
                + int(int(instance.flow_t_arr[f]) in c_sites),
                int(instance.flow_n[f]),
                f,
            )
            for f in range(num_f)
            if f not in selected
        ]
        nb.sort(reverse=True)
        for _, _, fid in nb[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name="alliances_close_C",
            free_flows=selected,
            focus_carriers={mI, mE, mG, mF, mH},
            force_close_carriers={mC} | extra_close,
            include_reuse=True,
            max_routes_per_flow=8,
            time_weight=1.3,
        )

    if mode == "alliances_hitting_set_purge":
        # Voisinage Hitting-Set sur les scénarios pire-cas EX-AEQUO (ex. sc=2,7,1,9,3) :
        # sélectionne 5–7 contrats parasites (< 200 TEU) couvrant SIMULTANÉMENT tous les
        # scénarios ex-aequo (A/J + paires complémentaires D+C, H+G), + gros SPOT + voisins !
        target = 54
        worst_net = int(net_sc.max())
        tied_sc = [
            int(sc) for sc in range(instance.num_scenarios) if int(net_sc[sc]) >= worst_net - 1_200_000
        ]
        if not tied_sc:
            tied_sc = top_ws[:5]

        # Poids d'urgence plus élevé pour les scénarios strictement ex-aequo (< 150k du max).
        sc_weights = {
            sc: (3.0 if (worst_net - int(net_sc[sc])) <= 150_000 else 1.0) for sc in tied_sc
        }
        sc_cov: dict[int, float] = {sc: 0.0 for sc in tied_sc}
        picked_contracts: list[tuple[int, int]] = []
        picked_carriers: set[int] = set()
        picked_sites: set[int] = set()

        avail_weak = [
            it
            for it in weak_list
            if it[2] not in extra_close
            and 0 < len(mt_groups.get((it[2], it[3]), set())) <= 4
        ]
        # Rotation légère sur la 1re graine pour explorer plusieurs hitting-sets distincts.
        for _step in range(7):
            best_idx = -1
            best_sc_val = -1.0
            for idx, (ratio, vol, m, t) in enumerate(avail_weak):
                if (m, t) in picked_contracts:
                    continue
                grp = mt_groups[(m, t)]
                if len(selected | grp) > 22:
                    continue
                fc = float(instance.carrier_fixed_cost[m])
                # Gain marginal pondéré par le déficit de couverture sur chaque scénario ex-aequo.
                hit_score = 0.0
                for sc in tied_sc:
                    if meta.scen_carrier_alive[sc, m]:
                        hit_score += sc_weights[sc] * fc / (1.0 + sc_cov[sc] / 250_000.0)
                if hit_score <= 0.0:
                    continue
                vol_pen = 1.0 / (1.0 + float(vol) / 60.0)
                val = hit_score * vol_pen * float(rng.uniform(0.86, 1.14))
                if val > best_sc_val:
                    best_sc_val = val
                    best_idx = idx
            if best_idx < 0:
                break
            _rat, _vol, m, t = avail_weak[best_idx]
            grp = mt_groups[(m, t)]
            selected.update(grp)
            picked_contracts.append((m, t))
            picked_carriers.add(m)
            picked_sites.add(t)
            fc = float(instance.carrier_fixed_cost[m])
            for sc in tied_sc:
                if meta.scen_carrier_alive[sc, m]:
                    sc_cov[sc] += fc

        # Ajoute les 18 plus gros flux SPOT éligibles sur les compagnies libérées (baissent TOUS les scénarios !).
        spot_ranked: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected or flow_spot_vol[fid] <= 0:
                continue
            rs = instance.flow_routes[fid]
            hit_m = sum(1 for m in picked_carriers if np.any(instance.route_carrier[rs] == m))
            hit_s = int(int(instance.flow_t_dep[fid]) in picked_sites) + int(
                int(instance.flow_t_arr[fid]) in picked_sites
            )
            sc_v = float(flow_spot_vol[fid]) * (1.0 + 0.7 * hit_m + 0.35 * hit_s) + float(rng.uniform(0.0, 90.0))
            spot_ranked.append((sc_v, fid))
        spot_ranked.sort(reverse=True)
        for _, fid in spot_ranked[:18]:
            if len(selected) >= target - 14:
                break
            selected.add(fid)

        # Ajoute des flux voisins sur les compagnies tendues (I/E/F) ou partageant les sites libérés.
        tight_m = {mI, mE, mF} | picked_carriers
        nb_ranked: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            s_hit = int(td in picked_sites) + int(ta in picked_sites)
            m_hit = len(flow_carriers[fid] & tight_m)
            if s_hit > 0 or m_hit > 0:
                sc_v = (
                    s_hit * 200_000.0
                    + m_hit * 100_000.0
                    + float(instance.flow_n[fid]) * 90.0
                    + float(rng.uniform(0.0, 70_000.0))
                )
                nb_ranked.append((sc_v, fid))
        nb_ranked.sort(reverse=True)
        for _, fid in nb_ranked[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name="alliances_hitting_set_purge",
            free_flows=selected,
            focus_carriers=picked_carriers | {mA, mI, mE, mG},
            force_close_carriers=extra_close,
            include_reuse=True,
            max_routes_per_flow=8,
            time_weight=1.35,
        )

    if mode in ("alliances_parasite_purge", "alliances_parasite_forbid"):
        # Sélectionne 4 à 6 contrats parasites (< 200 TEU) et libère TOUS leurs flux atomiquement
        # + flux voisins + gros flux SPOT éligibles sur ces mêmes compagnies !
        target = 50
        n_weak = len(weak_list)
        picked_contracts: list[tuple[int, int]] = []
        picked_carriers: set[int] = set()
        picked_sites: set[int] = set()

        if n_weak > 0:
            # Mélange contrôlé : toujours biaisé vers les pires ratios, tout en balayant les 35 contrats !
            stride = (iteration * 3) % n_weak
            if iteration % 2 == 0:
                pool = weak_list[stride:] + weak_list[:stride]
            else:
                # Regroupe 4–6 contrats faibles de 2–3 compagnies cibles pour libérer plusieurs slots d'un coup !
                by_m: dict[int, list[tuple[float, int, int, int]]] = defaultdict(list)
                for item in weak_list:
                    if item[2] not in extra_close:
                        by_m[item[2]].append(item)
                m_order = sorted(by_m.keys(), key=lambda m: len(by_m[m]), reverse=True)
                if m_order:
                    rot_m = (iteration // 2) % len(m_order)
                    m_order = m_order[rot_m:] + m_order[:rot_m]
                pool = [it for m in m_order for it in by_m[m]]

            for _rat, vol, m, t in pool:
                if m in extra_close:
                    continue
                grp = mt_groups.get((m, t), set())
                if not grp or len(grp) > 5:
                    continue
                if len(picked_contracts) >= 6:
                    break
                if len(selected | grp) <= 22:
                    selected.update(grp)
                    picked_contracts.append((m, t))
                    picked_carriers.add(m)
                    picked_sites.add(t)

        # Gros flux SPOT ayant des routes sur les compagnies dont on vient de libérer les slots !
        spot_ranked: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected or flow_spot_vol[fid] <= 0:
                continue
            rs = instance.flow_routes[fid]
            hit_m = sum(1 for m in picked_carriers if np.any(instance.route_carrier[rs] == m))
            hit_s = int(int(instance.flow_t_dep[fid]) in picked_sites) + int(
                int(instance.flow_t_arr[fid]) in picked_sites
            )
            sc_v = (
                float(flow_spot_vol[fid]) * (1.0 + 0.65 * hit_m + 0.35 * hit_s)
                + float(rng.uniform(0.0, 80.0))
            )
            spot_ranked.append((sc_v, fid))
        spot_ranked.sort(reverse=True)
        for _, fid in spot_ranked[:18]:
            if len(selected) >= target - 12:
                break
            selected.add(fid)

        # Flux voisins : flux sur les mêmes sites ou mêmes compagnies pour échanger les backups 1-TEU !
        nb_ranked: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            s_hit = int(td in picked_sites) + int(ta in picked_sites)
            m_hit = len(flow_carriers[fid] & picked_carriers)
            if s_hit > 0 or m_hit > 0:
                sc_v = (
                    s_hit * 180_000.0
                    + m_hit * 110_000.0
                    + float(instance.flow_n[fid]) * 90.0
                    + float(rng.uniform(0.0, 60_000.0))
                )
                nb_ranked.append((sc_v, fid))
        nb_ranked.sort(reverse=True)
        for _, fid in nb_ranked[: max(0, target - len(selected))]:
            selected.add(fid)

        # En mode "forbid", interdit explicitement jusqu'à 3 contrats ultra-parasites (vol <= 20 TEU).
        forbid_set: set[tuple[int, int]] = set()
        if mode == "alliances_parasite_forbid":
            mt_vol_map = {(m, t): vol for _r, vol, m, t in weak_list}
            for mt in picked_contracts:
                if mt_vol_map.get(mt, 999) <= 25 and len(forbid_set) < 3:
                    forbid_set.add(mt)

        return _SurgicalMove(
            name=mode,
            free_flows=selected,
            focus_carriers=picked_carriers | {mI, mE, mG},
            force_close_carriers=extra_close,
            forbid_contracts=forbid_set,
            include_reuse=True,
            max_routes_per_flow=8,
            time_weight=1.1,
        )

    if mode == "alliances_carrier_slot_swap":
        # Réallocation conjointe de 2 compagnies riches en petits contrats + gros flux SPOT + I.
        target = 50
        pairs = [(mD, mG), (mC, mH), (mA, mD), (mG, mH), (mE, mF), (mA, mG)]
        m1, m2 = pairs[(iteration // 3) % len(pairs)]
        pair_m = {m for m in (m1, m2) if m not in extra_close}
        if not pair_m:
            pair_m = {mG, mH}

        # Libère tous les contrats faibles (< 250 TEU) de ces 2 compagnies atomiquement.
        weak_250 = _find_weak_contracts(instance, x_nom, threshold_teu=250)
        for _rat, _vol, m, t in weak_250:
            if m in pair_m:
                grp = mt_groups.get((m, t), set())
                if grp and len(grp) <= 5 and len(selected | grp) <= 26:
                    selected.update(grp)

        # Ajoute des gros flux SPOT éligibles sur pair_m + I.
        spot_c = [
            (
                int(any(int(instance.route_carrier[int(r)]) in (pair_m | {mI}) for r in instance.flow_routes[f])),
                int(flow_spot_vol[f]),
                f,
            )
            for f in range(num_f)
            if f not in selected and flow_spot_vol[f] > 0
        ]
        spot_c.sort(reverse=True)
        for _, _, fid in spot_c[:15]:
            if len(selected) >= target - 10:
                break
            selected.add(fid)

        # Ajoute des flux des pires scénarios utilisant pair_m ou I.
        ws_cands: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            if flow_carriers[fid] & (pair_m | {mI}):
                rs = instance.flow_routes[fid]
                cw = max(float(np.dot(x_scen[ws, rs], instance.route_unit_cost[rs])) for ws in top_ws[:3])
                ws_cands.append((cw + float(rng.uniform(0.0, 50_000.0)), fid))
        ws_cands.sort(reverse=True)
        for _, fid in ws_cands[: max(0, target - len(selected))]:
            selected.add(fid)

        return _SurgicalMove(
            name=f"alliances_slot_swap_{min(pair_m)}_{max(pair_m)}",
            free_flows=selected,
            focus_carriers=pair_m | {mI},
            force_close_carriers=extra_close,
            include_reuse=True,
            max_routes_per_flow=8,
            time_weight=1.05,
        )

    # Mode alliances_worst_scen_reutil : pires scénarios + sites de réutilisation + SPOT.
    target = 48
    s0 = meta.nominal_scen_id if meta.has_nominal_scen else 0
    reut_set = set(meta.reutil_sites)
    scored: list[tuple[float, int]] = []
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        uc = instance.route_unit_cost[rs]
        c0 = int(np.dot(x_scen[s0, rs], uc))
        cw = max(int(np.dot(x_scen[ws, rs], uc)) for ws in top_ws[:4])
        r_hit = int(int(instance.flow_t_dep[fid]) in reut_set) + int(
            int(instance.flow_t_arr[fid]) in reut_set
        )
        sc_v = (
            float(cw - c0)
            + 1600.0 * float(flow_spot_vol[fid])
            + r_hit * 140_000.0
            + float(rng.uniform(0.0, 65_000.0))
        )
        scored.append((sc_v, fid))
    scored.sort(reverse=True)
    for _, fid in scored[:target]:
        selected.add(fid)

    return _SurgicalMove(
        name="alliances_worst_scen_reutil",
        free_flows=selected,
        focus_carriers={mI, mE, mG, mF},
        force_close_carriers=extra_close,
        include_reuse=True,
        max_routes_per_flow=8,
        time_weight=1.0,
    )


def _build_reliability_move(
    instance: Instance,
    meta: _InstanceMeta,
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    cname: dict[str, int],
    mode: str,
    iteration: int,
    rng: np.random.Generator,
) -> _SurgicalMove:
    """Construit un voisinage chirurgical (36–46 flux) dédié à ``reliability`` (A et D fermés)."""
    num_f = instance.num_flows
    mA = cname.get("CARRIER_A", 2)
    mD = cname.get("CARRIER_D", 5)
    mE = cname.get("CARRIER_E", 1)
    mF = cname.get("CARRIER_F", 7)
    mG = cname.get("CARRIER_G", 3)
    mI = cname.get("CARRIER_I", 6)
    keep_closed = {mA, mD}

    x_nom, x_scen, base_sc, _port_load, _carrier_load = _eval_x_scenarios(instance, cur_x)
    net_sc, _ = _eval_net_scenarios(instance, base_sc, cur_y)
    top_ws = np.argsort(-net_sc)[:6].tolist()

    flow_spot_vol = np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            flow_spot_vol[fid] = int(x_nom[r_sp])

    # Calcule la capacité réutilisable libre et la perte de réutilisation sur pires scénarios par site.
    y_nom_site: dict[int, int] = defaultdict(int)
    y_ws_loss_site: dict[int, int] = defaultdict(int)
    dis = instance.scenario_disabled
    for (r1, r2), qy in cur_y.items():
        if qy <= 0:
            continue
        t = int(instance.route_t_arr[r1])
        y_nom_site[t] += qy
        g = (int(instance.route_truck_arr_cost[r1]) + int(instance.route_truck_dep_cost[r2])) * qy
        for ws in top_ws[:4]:
            if dis[ws, r1] or dis[ws, r2]:
                y_ws_loss_site[t] += g

    weak_list = _find_weak_contracts(instance, x_nom, threshold_teu=200)
    mt_groups = _contract_flow_groups(instance, x_nom)
    reut_set = set(meta.reutil_sites)

    selected: set[int] = set()

    if mode == "rel_reutil_slack":
        # Cible prioritairement les sites réutilisables avec capacité non saturée (t=45, t=4, etc.) + faibles contrats.
        target = 44
        slack_sites = sorted(
            meta.reutil_sites,
            key=lambda t: (int(instance.site_reutil[t]) - y_nom_site[t], int(instance.site_reutil[t])),
            reverse=True,
        )
        chosen_sites = set(slack_sites[:2])
        if len(slack_sites) > 2:
            extra_idx = 2 + (iteration % max(1, len(slack_sites) - 2))
            chosen_sites.add(slack_sites[extra_idx])

        # Flux touchant ces sites (priorité aux gros flux + SPOT + ceux perdant y dans top_ws).
        site_flows: list[tuple[float, int]] = []
        for fid in range(num_f):
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            hits = int(td in chosen_sites) + int(ta in chosen_sites)
            if hits > 0:
                sc_v = (
                    hits * 220_000.0
                    + float(instance.flow_n[fid]) * 180.0
                    + float(flow_spot_vol[fid]) * 260.0
                    + float(rng.uniform(0.0, 40_000.0))
                )
                site_flows.append((sc_v, fid))
        site_flows.sort(reverse=True)
        for _, fid in site_flows[:32]:
            selected.add(fid)

        # Ajoute 2–4 contrats faibles < 200 TEU (atomique) pour libérer des slots sites.
        for _rat, _vol, m, t in weak_list:
            if m in keep_closed:
                continue
            grp = mt_groups.get((m, t), set())
            if grp and len(grp) <= 4 and len(selected | grp) <= target:
                selected.update(grp)

        return _SurgicalMove(
            name="rel_reutil_slack",
            free_flows=selected,
            focus_carriers={mE, mG, mI, mF},
            force_close_carriers=keep_closed,
            include_reuse=True,
            max_routes_per_flow=7,
            time_weight=1.15,
        )

    if mode == "rel_reutil_worst_scen":
        # Cible les sites réutilisables où la réutilisation chute le plus dans les 6 pires scénarios !
        target = 40
        loss_sites = sorted(
            meta.reutil_sites,
            key=lambda t: (y_ws_loss_site[t], int(instance.site_reutil[t])),
            reverse=True,
        )
        rot = (iteration // 2) % max(1, min(6, len(loss_sites)))
        chosen_sites = set(loss_sites[rot : rot + 3])
        if len(chosen_sites) < 3:
            chosen_sites.update(loss_sites[: 3 - len(chosen_sites)])

        reut_flows: list[tuple[float, int]] = []
        for fid in range(num_f):
            td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
            hits = int(td in chosen_sites) + int(ta in chosen_sites)
            if hits == 0:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            fails_ws = sum(1 for ws in top_ws[:4] if np.any(dis[ws, act]))
            sc_v = (
                hits * 180_000.0
                + fails_ws * 150_000.0
                + float(instance.flow_n[fid]) * 160.0
                + float(rng.uniform(0.0, 50_000.0))
            )
            reut_flows.append((sc_v, fid))
        reut_flows.sort(reverse=True)
        for _, fid in reut_flows[:32]:
            selected.add(fid)

        for _rat, _vol, m, t in weak_list:
            if m in keep_closed:
                continue
            grp = mt_groups.get((m, t), set())
            if grp and len(grp) <= 4 and len(selected | grp) <= target:
                selected.update(grp)

        return _SurgicalMove(
            name="rel_reutil_worst_scen",
            free_flows=selected,
            focus_carriers={mE, mG, mI, mF},
            force_close_carriers=keep_closed,
            include_reuse=True,
            max_routes_per_flow=8,
            time_weight=1.1,
        )

    # Mode rel_weak_contracts_reutil : purge de 4–6 contrats < 200 TEU + gros SPOT sur sites réutilisables.
    target = 44
    rot = (iteration * 2) % max(1, len(weak_list))
    ordered_weak = weak_list[rot:] + weak_list[:rot]
    for _rat, _vol, m, t in ordered_weak:
        if m in keep_closed:
            continue
        grp = mt_groups.get((m, t), set())
        if grp and len(grp) <= 4 and len(selected | grp) <= 22:
            selected.update(grp)

    sp_reut = sorted(
        [f for f in range(num_f) if f not in selected and flow_spot_vol[f] > 0],
        key=lambda f: (
            int(int(instance.flow_t_dep[f]) in reut_set)
            + int(int(instance.flow_t_arr[f]) in reut_set),
            int(flow_spot_vol[f]),
        ),
        reverse=True,
    )
    for fid in sp_reut[:14]:
        if len(selected) >= target - 8:
            break
        selected.add(fid)

    # Complète avec les plus gros flux sur les 14 sites réutilisables.
    rem_reut = [
        (float(instance.flow_n[f]) + float(rng.uniform(0.0, 120.0)), f)
        for f in range(num_f)
        if f not in selected
        and (int(instance.flow_t_dep[f]) in reut_set or int(instance.flow_t_arr[f]) in reut_set)
    ]
    rem_reut.sort(reverse=True)
    for _, fid in rem_reut[: max(0, target - len(selected))]:
        selected.add(fid)

    return _SurgicalMove(
        name="rel_weak_contracts_reutil",
        free_flows=selected,
        focus_carriers={mE, mG, mI, mF},
        force_close_carriers=keep_closed,
        include_reuse=True,
        max_routes_per_flow=8,
        time_weight=1.0,
    )


def _run_basin_probe(
    instance: Instance,
    meta: _InstanceMeta,
    manager: SolutionManager[Instance, Solution],
    base_x: dict[int, int],
    base_y: dict[tuple[int, int], int],
    probe_move: _SurgicalMove,
    descent_builder: Any,
    worst_scens: list[int],
    probe_budget: float,
    descent_passes: int,
    max_accept_gap: float,
    seed: int,
    global_best_cost: float,
    cur_cost: float,
) -> tuple[dict[int, int] | None, dict[tuple[int, int], int] | None, float, float]:
    """Teste un bassin alternatif (ex. C=ON sur strikes ou C=OFF sur alliances) + descente si prometteur."""
    t_start = time.perf_counter()
    stage1_t = min(probe_budget * 0.42, 14.0)
    st, bx, by, bcost, global_best_cost, b_dt = _solve_surgical_subproblem(
        instance=instance,
        meta=meta,
        manager=manager,
        base_x=base_x,
        base_y=base_y,
        move=probe_move,
        worst_scens=worst_scens,
        time_limit=stage1_t,
        seed=seed,
        global_best_cost=global_best_cost,
        cur_cost=cur_cost,
    )
    dt1 = time.perf_counter() - t_start
    if bx is None or by is None or not np.isfinite(bcost):
        print(
            f"  [PROBE {probe_move.name}] ÉCHEC ({st}, {dt1:.1f}s, |F|={len(probe_move.free_flows)})"
        )
        return None, None, float("inf"), global_best_cost

    gap = (bcost - global_best_cost) / max(1.0, global_best_cost)
    print(
        f"  [PROBE {probe_move.name}] Stage1 {st} ({dt1:.1f}s, build={b_dt:.2f}s, |F|={len(probe_move.free_flows)}) "
        f"-> {bcost:,.0f} ({gap*100:+.3f}%)"
    )

    if gap > max_accept_gap:
        return bx, by, bcost, global_best_cost

    # Descente intensive dans le bassin alternatif si prometteur !
    for p in range(descent_passes):
        rem = probe_budget - (time.perf_counter() - t_start)
        if rem < 4.0:
            break
        p_budget = min(11.0, rem / max(1, descent_passes - p))
        _, _, base_sc_b, _, _ = _eval_x_scenarios(instance, bx)
        net_b, _ = _eval_net_scenarios(instance, base_sc_b, by)
        ws_b = np.argsort(-net_b)[:6].tolist()
        d_move = descent_builder(bx, by, p)
        t_p = time.perf_counter()
        stp, nx, ny, ncost, global_best_cost, pdt = _solve_surgical_subproblem(
            instance=instance,
            meta=meta,
            manager=manager,
            base_x=bx,
            base_y=by,
            move=d_move,
            worst_scens=ws_b,
            time_limit=p_budget,
            seed=seed + 131 * (p + 1),
            global_best_cost=global_best_cost,
            cur_cost=bcost,
        )
        dtp = time.perf_counter() - t_p
        if nx is not None and ny is not None and ncost < bcost - 1e-9:
            gain = bcost - ncost
            bx, by, bcost = nx, ny, ncost
            star = " *** RECORD ***" if bcost <= global_best_cost + 1e-9 else ""
            print(
                f"    [PROBE-D{p+1} {d_move.name}] |F|={len(d_move.free_flows)} {stp} ({dtp:.1f}s) "
                f"GAIN -{gain:,.0f} -> {bcost:,.0f}{star}"
            )
        else:
            print(
                f"    [PROBE-D{p+1} {d_move.name}] |F|={len(d_move.free_flows)} {stp} ({dtp:.1f}s) = {bcost:,.0f}"
            )

    return bx, by, bcost, global_best_cost


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 180.0,
    seed: int = 42,
) -> None:
    """Exécute la boucle CP-SAT LNS chirurgicale (4 workers max) avec polissage HiGHS exact."""
    t_start = time.perf_counter()
    deadline = t_start + max(3.0, float(time_limit))
    rng = np.random.default_rng(seed)

    meta = _analyze_instance(instance)
    cname = _carrier_name_map(instance)
    avoidable_spot = _precompute_avoidable_spot_flows(instance)
    inst_low = instance.name.lower()

    # Phase 0 : chargement du record actuel (ou baseline si absent) + polissage y exact initial.
    best_sol, global_best_cost = manager.load_best_with_cost()
    if best_sol is None:
        baseline_solver.solve(
            instance, manager, time_limit=min(4.0, time_limit * 0.15), seed=seed
        )
        best_sol, global_best_cost = manager.load_best_with_cost()
    if best_sol is None:
        return

    cur_x = dict(best_sol.x)
    cur_y = dict(best_sol.y)
    initial_cost = global_best_cost

    # Vérifie si un polissage exact Min-Max HiGHS de y seul améliore déjà le record.
    y_init, c_init = compute_minmax_reuse(
        instance, cur_x, meta, solve_mip=True, mip_time_limit=0.6
    )
    if float(c_init) < global_best_cost - 1e-9:
        accepted, res = manager.submit(Solution(x=cur_x, y=y_init), solver_name=SOLVER_NAME)
        if accepted and res.feasible:
            cur_y = y_init
            global_best_cost = res.cost
            print(
                f"[{SOLVER_NAME}] {instance.name} | Polish y initial: "
                f"-{initial_cost - global_best_cost:,.0f} -> {global_best_cost:,.0f}"
            )

    print(
        f"[{SOLVER_NAME}] {instance.name} | init={global_best_cost:,.0f} | "
        f"budget={time_limit:.1f}s | workers={MAX_CPU_WORKERS} | whole={meta.whole_carrier_scens}"
    )

    mode_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"iters": 0.0, "gains": 0.0, "delta": 0.0, "time": 0.0}
    )

    if "strikes" in inst_low:
        schedule = (
            "strikes_spot_to_HI",
            "strikes_H_scaleup",
            "strikes_port_unblock_spot",
            "strikes_weak_contracts_reutil",
            "strikes_spot_to_HI",
            "strikes_worst_scen_coupled",
        )
        base_sub_t = 14.5 if time_limit >= 100.0 else 8.5
    elif "alliances" in inst_low:
        schedule = (
            "alliances_hitting_set_purge",
            "alliances_parasite_purge",
            "alliances_hitting_set_purge",
            "alliances_carrier_slot_swap",
            "alliances_worst_scen_reutil",
        )
        base_sub_t = 15.0 if time_limit >= 100.0 else 13.5
    else:
        schedule = (
            "rel_reutil_slack",
            "rel_reutil_worst_scen",
            "rel_weak_contracts_reutil",
        )
        base_sub_t = 12.5 if time_limit >= 70.0 else 8.0

    probe_done = False
    iteration = 0
    total_gains = 0
    probe_summary: dict[str, Any] = {}

    while True:
        rem_total = deadline - time.perf_counter()
        if rem_total < 3.0:
            break

        # Relecture systématique du record disque (coopération live avec Gurobi !).
        latest_sol, latest_cost = manager.load_best_with_cost()
        if latest_sol is not None and latest_cost < global_best_cost - 1e-9:
            print(
                f"  [SYNC] Nouveau record externe détecté: {global_best_cost:,.0f} -> {latest_cost:,.0f}"
            )
            cur_x = dict(latest_sol.x)
            cur_y = dict(latest_sol.y)
            global_best_cost = latest_cost

        _, _, base_sc, _, _ = _eval_x_scenarios(instance, cur_x)
        net_sc, _ = _eval_net_scenarios(instance, base_sc, cur_y)
        worst_scens = np.argsort(-net_sc)[:6].tolist()

        # Sonde bassin dédiée (1 seule fois, après 2 itérations d'intensification si budget suffisant) :
        # - alliances : forcer CARRIER_C (m=8) fermé + 3 passes de descente C=OFF
        # - strikes   : tester ouverture CARRIER_C (m=8) sur 50 flux + 2 passes C=ON si prometteur
        if not probe_done and iteration == 2 and rem_total >= 34.0:
            if "alliances" in inst_low:
                mC = cname.get("CARRIER_C", 8)
                c_active = any(
                    q > 0 and int(instance.route_carrier[r]) == mC for r, q in cur_x.items()
                )
                probe_done = True
                if c_active:
                    probe_move = _build_alliances_move(
                        instance, meta, cur_x, cur_y, cname, "alliances_close_C", iteration, rng
                    )
                    probe_budget = min(40.0, rem_total * 0.34)

                    def _all_c_off_desc(bx: dict[int, int], by: dict[tuple[int, int], int], p: int) -> _SurgicalMove:
                        m_name = (
                            "alliances_parasite_purge",
                            "alliances_carrier_slot_swap",
                            "alliances_worst_scen_reutil",
                        )[p % 3]
                        return _build_alliances_move(
                            instance, meta, bx, by, cname, m_name, iteration + p + 1, rng, force_close_set={mC}
                        )

                    bx, by, bcost, new_gbest = _run_basin_probe(
                        instance=instance,
                        meta=meta,
                        manager=manager,
                        base_x=cur_x,
                        base_y=cur_y,
                        probe_move=probe_move,
                        descent_builder=_all_c_off_desc,
                        worst_scens=worst_scens,
                        probe_budget=probe_budget,
                        descent_passes=3,
                        max_accept_gap=0.018,
                        seed=seed + 7001,
                        global_best_cost=global_best_cost,
                        cur_cost=global_best_cost,
                    )
                    probe_summary["alliances_close_C"] = bcost
                    if new_gbest < global_best_cost - 1e-9:
                        global_best_cost = new_gbest
                        ls, lc = manager.load_best_with_cost()
                        if ls is not None and lc <= global_best_cost + 1e-9:
                            cur_x, cur_y, global_best_cost = dict(ls.x), dict(ls.y), lc
                        total_gains += 1
                    continue

            elif "strikes" in inst_low:
                mC = cname.get("CARRIER_C", 8)
                c_active = any(
                    q > 0 and int(instance.route_carrier[r]) == mC for r, q in cur_x.items()
                )
                probe_done = True
                if not c_active:
                    probe_move = _build_strikes_move(
                        instance,
                        meta,
                        cur_x,
                        cur_y,
                        avoidable_spot,
                        cname,
                        "strikes_open_C",
                        iteration,
                        rng,
                        force_open_C=True,
                    )
                    probe_budget = min(32.0, rem_total * 0.28)

                    def _str_c_on_desc(bx: dict[int, int], by: dict[tuple[int, int], int], p: int) -> _SurgicalMove:
                        m_name = ("strikes_spot_to_HI", "strikes_weak_contracts_reutil")[p % 2]
                        mv = _build_strikes_move(
                            instance,
                            meta,
                            bx,
                            by,
                            avoidable_spot,
                            cname,
                            m_name,
                            iteration + p + 1,
                            rng,
                            force_open_C=True,
                        )
                        mv.force_open_carriers = {mC}
                        mv.focus_carriers = mv.focus_carriers | {mC}
                        return mv

                    bx, by, bcost, new_gbest = _run_basin_probe(
                        instance=instance,
                        meta=meta,
                        manager=manager,
                        base_x=cur_x,
                        base_y=cur_y,
                        probe_move=probe_move,
                        descent_builder=_str_c_on_desc,
                        worst_scens=worst_scens,
                        probe_budget=probe_budget,
                        descent_passes=2,
                        max_accept_gap=0.015,
                        seed=seed + 7009,
                        global_best_cost=global_best_cost,
                        cur_cost=global_best_cost,
                    )
                    probe_summary["strikes_open_C"] = bcost
                    if new_gbest < global_best_cost - 1e-9:
                        global_best_cost = new_gbest
                        ls, lc = manager.load_best_with_cost()
                        if ls is not None and lc <= global_best_cost + 1e-9:
                            cur_x, cur_y, global_best_cost = dict(ls.x), dict(ls.y), lc
                        total_gains += 1
                    continue

        mode = schedule[iteration % len(schedule)]
        if "strikes" in inst_low:
            move = _build_strikes_move(
                instance, meta, cur_x, cur_y, avoidable_spot, cname, mode, iteration, rng
            )
        elif "alliances" in inst_low:
            move = _build_alliances_move(
                instance, meta, cur_x, cur_y, cname, mode, iteration, rng
            )
        else:
            move = _build_reliability_move(
                instance, meta, cur_x, cur_y, cname, mode, iteration, rng
            )

        sub_budget = min(base_sub_t * move.time_weight, rem_total - 0.3)
        if sub_budget < 2.2:
            break

        prev_best = global_best_cost
        t_it = time.perf_counter()
        status, nx, ny, ncost, new_gbest, build_dt = _solve_surgical_subproblem(
            instance=instance,
            meta=meta,
            manager=manager,
            base_x=cur_x,
            base_y=cur_y,
            move=move,
            worst_scens=worst_scens,
            time_limit=sub_budget,
            seed=seed + 197 * (iteration + 1),
            global_best_cost=global_best_cost,
            cur_cost=global_best_cost,
        )
        dt_it = time.perf_counter() - t_it
        iteration += 1

        ms = mode_stats[move.name]
        ms["iters"] += 1.0
        ms["time"] += dt_it

        if new_gbest < prev_best - 1e-9:
            gain = prev_best - new_gbest
            global_best_cost = new_gbest
            total_gains += 1
            ms["gains"] += 1.0
            ms["delta"] += gain
            if nx is not None and ny is not None and ncost <= new_gbest + 1e-9:
                cur_x, cur_y = nx, ny
            else:
                ls, lc = manager.load_best_with_cost()
                if ls is not None:
                    cur_x, cur_y, global_best_cost = dict(ls.x), dict(ls.y), lc
            print(
                f"  [LNS #{iteration:02d} {move.name}] |F|={len(move.free_flows)} "
                f"{status} ({dt_it:.1f}s, build={build_dt:.2f}s) "
                f"GAIN -{gain:,.0f} -> {global_best_cost:,.0f} *** RECORD ***"
            )
        else:
            print(
                f"  [LNS #{iteration:02d} {move.name}] |F|={len(move.free_flows)} "
                f"{status} ({dt_it:.1f}s, build={build_dt:.2f}s) = {global_best_cost:,.0f}"
            )

    elapsed = time.perf_counter() - t_start
    LAST_STATS[instance.name] = {
        "initial_cost": initial_cost,
        "final_cost": global_best_cost,
        "gain": initial_cost - global_best_cost,
        "iters": iteration,
        "improving_iters": total_gains,
        "elapsed": elapsed,
        "probe_summary": probe_summary,
        "mode_stats": dict(mode_stats),
    }
    print(
        f"[{SOLVER_NAME}] Terminé {instance.name} en {elapsed:.1f}s | "
        f"record: {initial_cost:,.0f} -> {global_best_cost:,.0f} "
        f"(gain -{initial_cost - global_best_cost:,.0f}) | iters={iteration}, gains={total_gains}"
    )
