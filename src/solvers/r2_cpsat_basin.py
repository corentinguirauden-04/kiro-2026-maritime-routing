"""Solveur OR-Tools CP-SAT Multi-Basin Rewirer (Round 2 Orthogonal) pour KIRO 2026.

Conçu pour **casser le bassin courant** sans Gurobi (100 % CP-SAT + SciPy HiGHS,
<= 4 threads CPU) via un enchaînement en deux étapes par bassin :
1. **Mode Cold-Start & Radical Kick** : impose des contraintes dures de mix de
   compagnies ``w[m]``, des purges de petits contrats ``(m, t)`` et des bonus
   souples de montée en charge (guidés par le diagnostic LP : G/E sur
   ``reliability``, A/C/H sur ``strikes``, I sur ``alliances``) sur un très grand
   voisinage de 90 à 130 flux libres (45–60 % des flux) ou en cold-start complet
   sur les 213 flux (sous-réseau filtré diversifié).
2. **Descente intensive en 2 étapes dans le nouveau bassin** : accepte
   temporairement la meilleure solution du nouveau bassin même à +2–8 % du record
   global, puis enchaîne 3 à 5 passes CP-SAT LNS intensives (45–65 flux ciblant
   SPOT, ports goulots, petits contrats < 200 TEU, pires scénarios et
   réutilisation différentielle creuse) avant polissage exact Min-Max de ``y``
   via HiGHS.

Les meilleurs bassins alternatifs distincts sont archivés dans
``runs/cold_basins/r2_cpsat_basin_<instance>_<cost>.json``.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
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

SOLVER_NAME = "r2_cpsat_basin"
MAX_CPU_WORKERS = 4
COLD_BASINS_DIR = Path("runs") / "cold_basins"

# Statistiques détaillées de la dernière exécution par instance.
LAST_STATS: dict[str, dict[str, Any]] = {}


@dataclass
class _BasinRecipe:
    """Spécification d'un bassin orthogonal à explorer (kick radical ou cold-start)."""

    name: str
    is_cold_start: bool = False
    force_open: set[int] = field(default_factory=set)
    force_close: set[int] = field(default_factory=set)
    boost_target_vol: dict[int, int] = field(default_factory=dict)
    boost_weight: int = 450
    focus_carriers: set[int] = field(default_factory=set)
    forbid_contracts: set[tuple[int, int]] = field(default_factory=set)
    target_free_flows: int = 110
    stage1_ratio: float = 0.36
    max_accept_gap: float = 0.085
    keep_open_in_descent: bool = True
    keep_close_in_descent: bool = True


@dataclass
class _BasinResult:
    """Résultat complet de l'exploration et descente d'un bassin."""

    recipe_name: str
    stage1_cost: float
    final_cost: float
    x: dict[int, int]
    y: dict[tuple[int, int], int]
    active_carriers: tuple[int, ...]
    carrier_vols: dict[int, int]
    force_open: set[int]
    force_close: set[int]
    focus_carriers: set[int]


def _carrier_name_map(instance: Instance) -> dict[str, int]:
    """Construit la correspondance nom de compagnie -> identifiant entier."""
    mapping: dict[str, int] = {}
    for c in instance.data.get("carriers", []):
        mapping[str(c.get("name", ""))] = int(c["id"])
    return mapping


def _active_carrier_signature(
    instance: Instance, x_map: dict[int, int]
) -> tuple[tuple[int, ...], dict[int, int]]:
    """Retourne les compagnies régulières actives et leurs volumes nominaux."""
    spot_m = instance.spot_carrier_id
    vols: dict[int, int] = defaultdict(int)
    for r, q in x_map.items():
        if q > 0:
            m = int(instance.route_carrier[int(r)])
            vols[m] += int(q)
    active = tuple(sorted(m for m, v in vols.items() if m != spot_m and v > 0))
    return active, dict(vols)


def _solution_l1_distance(
    instance: Instance, x_a: dict[int, int], x_b: dict[int, int]
) -> float:
    """Calcule la distance L1 relative entre deux plans nominaux ``x``."""
    keys = set(x_a.keys()) | set(x_b.keys())
    diff = sum(abs(int(x_a.get(r, 0)) - int(x_b.get(r, 0))) for r in keys)
    tot = max(1, 2 * int(instance.flow_n.sum()))
    return float(diff) / float(tot)


def _find_weak_contracts(
    instance: Instance, x_nom: np.ndarray, threshold_teu: int = 200
) -> list[tuple[float, int, int, int]]:
    """Repère les contrats ``(m, t)`` faibles (< threshold_teu) triés par pire ratio fixe/TEU."""
    spot_m = instance.spot_carrier_id
    mt_vol: dict[tuple[int, int], int] = defaultdict(int)
    for r in np.flatnonzero(x_nom > 0):
        r_i = int(r)
        m = int(instance.route_carrier[r_i])
        if m == spot_m:
            continue
        q = int(x_nom[r_i])
        td = int(instance.route_t_dep[r_i])
        ta = int(instance.route_t_arr[r_i])
        mt_vol[(m, td)] += q
        if ta != td:
            mt_vol[(m, ta)] += q

    weak: list[tuple[float, int, int, int]] = []
    for (m, t), vol in mt_vol.items():
        if vol < threshold_teu:
            fc = int(instance.carrier_fixed_cost[m])
            ratio = float(fc) / float(max(1, vol))
            weak.append((ratio, vol, m, t))
    weak.sort(key=lambda it: (it[0], -it[1]), reverse=True)
    return weak


def _contract_flow_groups(
    instance: Instance, x_nom: np.ndarray
) -> dict[tuple[int, int], set[int]]:
    """Associe chaque contrat actif ``(m, t)`` à l'ensemble COMPLET des flux qui l'utilisent.

    Libérer un contrat de manière atomique (tous ses flux ensemble) est indispensable
    pour faire tomber ``fixed_e_mt[m, t]`` à False et réellement libérer un slot site !
    """
    spot_m = instance.spot_carrier_id
    groups: dict[tuple[int, int], set[int]] = defaultdict(set)
    for r in np.flatnonzero(x_nom > 0):
        ri = int(r)
        m = int(instance.route_carrier[ri])
        if m == spot_m:
            continue
        fid = int(instance.route_flow[ri])
        groups[(m, int(instance.route_t_dep[ri]))].add(fid)
        groups[(m, int(instance.route_t_arr[ri]))].add(fid)
    return groups


def _repair_x_to_spot(
    instance: Instance,
    base_x: dict[int, int],
    exclude_carriers: set[int],
    forbid_contracts: set[tuple[int, int]],
) -> dict[int, int]:
    """Répare instantanément ``base_x`` en basculant vers SPOT les routes fermées/interdites."""
    new_x: dict[int, int] = {}
    for fid in range(instance.num_flows):
        rs = instance.flow_routes[fid]
        r_sp = int(instance.flow_spot_route[fid])
        spot_add = 0
        for r in rs:
            ri = int(r)
            q = int(base_x.get(ri, 0))
            if q <= 0:
                continue
            m = int(instance.route_carrier[ri])
            td = int(instance.route_t_dep[ri])
            ta = int(instance.route_t_arr[ri])
            if m in exclude_carriers or (m, td) in forbid_contracts or (m, ta) in forbid_contracts:
                spot_add += q
            else:
                new_x[ri] = new_x.get(ri, 0) + q
        if spot_add > 0 and r_sp >= 0:
            new_x[r_sp] = new_x.get(r_sp, 0) + spot_add
    return new_x


def _build_all_spot_x(instance: Instance) -> dict[int, int]:
    """Construit la solution triviale 100 % SPOT (toujours réalisable et 100 % orthogonale)."""
    x_spot: dict[int, int] = {}
    for fid in range(instance.num_flows):
        n_f = int(instance.flow_n[fid])
        r_sp = int(instance.flow_spot_route[fid])
        if n_f > 0 and r_sp >= 0:
            x_spot[r_sp] = n_f
    return x_spot


def _build_basin_portfolio(
    instance: Instance,
    base_x: dict[int, int],
) -> list[_BasinRecipe]:
    """Construit le portefeuille de bassins orthogonaux guidé par le diagnostic LP."""
    cname = _carrier_name_map(instance)
    x_nom = np.zeros(instance.num_routes, dtype=np.int64)
    for r, q in base_x.items():
        if q > 0:
            x_nom[int(r)] = int(q)

    mA = cname.get("CARRIER_A")
    mC = cname.get("CARRIER_C")
    mD = cname.get("CARRIER_D")
    mE = cname.get("CARRIER_E")
    mG = cname.get("CARRIER_G")
    mH = cname.get("CARRIER_H")
    mI = cname.get("CARRIER_I")
    mJ = cname.get("CARRIER_J")

    inst_low = instance.name.lower()
    recipes: list[_BasinRecipe] = []

    if "strikes" in inst_low and all(x is not None for x in (mA, mC, mD, mH)):
        assert mA is not None and mC is not None and mD is not None and mH is not None
        # Sur strikes : ouvrir C, ouvrir A, ouvrir A+C et booster H vers 7 850 TEU !
        recipes.append(
            _BasinRecipe(
                name="strikes_open_C_boostH_kick",
                is_cold_start=False,
                force_open={mC},
                force_close={mA, mD},
                boost_target_vol={mH: 7850},
                boost_weight=70,
                focus_carriers={mC, mH},
                target_free_flows=102,
                stage1_ratio=0.36,
                max_accept_gap=0.06,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="strikes_open_AC_boostH_kick",
                is_cold_start=False,
                force_open={mA, mC},
                force_close={mD},
                boost_target_vol={mH: 7850},
                boost_weight=70,
                focus_carriers={mA, mC, mH},
                target_free_flows=112,
                stage1_ratio=0.38,
                max_accept_gap=0.08,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="strikes_open_A_boostH_kick",
                is_cold_start=False,
                force_open={mA},
                force_close={mC, mD},
                boost_target_vol={mH: 7850},
                boost_weight=70,
                focus_carriers={mA, mH},
                target_free_flows=104,
                stage1_ratio=0.36,
                max_accept_gap=0.08,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="strikes_radical_70pct_openC_H",
                is_cold_start=True,
                force_open={mC},
                force_close={mD},
                boost_target_vol={mH: 7850, mA: 3500},
                boost_weight=60,
                focus_carriers={mA, mC, mH},
                target_free_flows=145,
                stage1_ratio=0.40,
                max_accept_gap=0.08,
                keep_open_in_descent=False,
            )
        )

    elif "reliability" in inst_low and all(x is not None for x in (mA, mC, mD, mE, mG)):
        assert (
            mA is not None
            and mC is not None
            and mD is not None
            and mE is not None
            and mG is not None
        )
        # Priorité #1 globale : couper A/C/D (ou A/D + ouvrir C) et monter G (8500-9300) + E (11500-12000) !
        recipes.append(
            _BasinRecipe(
                name="rel_atomic_slot_GE_rewire_kick",
                is_cold_start=False,
                force_open=set(),
                force_close={mC, mD},
                boost_target_vol={mG: 9000, mE: 11800},
                boost_weight=50,
                focus_carriers={mG, mE},
                target_free_flows=112,
                stage1_ratio=0.38,
                max_accept_gap=0.04,
                keep_open_in_descent=False,
                keep_close_in_descent=False,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="rel_close_AD_openC_boostGE_kick",
                is_cold_start=False,
                force_open={mC},
                force_close={mA, mD},
                boost_target_vol={mG: 8800, mE: 11600},
                boost_weight=50,
                focus_carriers={mC, mG, mE},
                target_free_flows=108,
                stage1_ratio=0.38,
                max_accept_gap=0.06,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="rel_close_ACD_boostGE_kick",
                is_cold_start=False,
                force_open=set(),
                force_close={mA, mC, mD},
                boost_target_vol={mG: 9000, mE: 11800},
                boost_weight=50,
                focus_carriers={mG, mE},
                target_free_flows=116,
                stage1_ratio=0.36,
                max_accept_gap=0.05,
            )
        )
        if mJ is not None:
            recipes.append(
                _BasinRecipe(
                    name="rel_close_ACDJ_boostGE_kick",
                    is_cold_start=False,
                    force_open=set(),
                    force_close={mA, mC, mD, mJ},
                    boost_target_vol={mG: 9200, mE: 12000},
                    boost_weight=50,
                    focus_carriers={mG, mE},
                    target_free_flows=118,
                    stage1_ratio=0.36,
                    max_accept_gap=0.06,
                )
            )

    elif "alliances" in inst_low and all(x is not None for x in (mC, mD, mI)):
        assert mC is not None and mD is not None and mI is not None
        weak_list = _find_weak_contracts(instance, x_nom, threshold_teu=200)
        purge_6 = {(m, t) for _rat, _v, m, t in weak_list[:6]}
        # Sur alliances (whole_carrier=True, 17 sc) : réallocation atomique de slots, C=0, D=0, purge 6 petits contrats !
        recipes.append(
            _BasinRecipe(
                name="all_atomic_slot_realloc_kick",
                is_cold_start=False,
                force_open=set(),
                force_close=set(),
                boost_target_vol={mI: 28200},
                boost_weight=50,
                focus_carriers={mI},
                target_free_flows=108,
                stage1_ratio=0.38,
                max_accept_gap=0.04,
                keep_open_in_descent=False,
                keep_close_in_descent=False,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="all_close_C_boostI_kick",
                is_cold_start=False,
                force_open=set(),
                force_close={mC},
                boost_target_vol={mI: 28200},
                boost_weight=60,
                focus_carriers={mI},
                target_free_flows=112,
                stage1_ratio=0.36,
                max_accept_gap=0.06,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="all_purge_small_contracts_kick",
                is_cold_start=False,
                force_open=set(),
                force_close=set(),
                boost_target_vol={mI: 28200},
                boost_weight=60,
                focus_carriers={mI},
                forbid_contracts=purge_6,
                target_free_flows=108,
                stage1_ratio=0.36,
                max_accept_gap=0.06,
            )
        )
        recipes.append(
            _BasinRecipe(
                name="all_close_D_boostI_kick",
                is_cold_start=False,
                force_open=set(),
                force_close={mD},
                boost_target_vol={mI: 28200},
                boost_weight=60,
                focus_carriers={mI},
                target_free_flows=115,
                stage1_ratio=0.36,
                max_accept_gap=0.07,
            )
        )

    else:
        spot_m = instance.spot_carrier_id
        reg = [m for m in range(instance.num_carriers) if m != spot_m]
        active_vols: list[tuple[float, int]] = []
        dormant: list[int] = []
        for m in reg:
            rm = np.flatnonzero((instance.route_carrier == m) & (x_nom > 0))
            v = int(x_nom[rm].sum())
            if v <= 0:
                dormant.append(m)
            else:
                n_s = len(set(instance.route_t_dep[rm].tolist()) | set(instance.route_t_arr[rm].tolist()))
                ratio = float(n_s * int(instance.carrier_fixed_cost[m])) / float(max(1, v))
                active_vols.append((ratio, m))
        active_vols.sort(reverse=True)
        if dormant:
            recipes.append(
                _BasinRecipe(
                    name=f"gen_open_m{dormant[0]}_kick",
                    force_open={dormant[0]},
                    focus_carriers={dormant[0]},
                    target_free_flows=min(instance.num_flows, 100),
                )
            )
        if active_vols:
            recipes.append(
                _BasinRecipe(
                    name=f"gen_close_m{active_vols[0][1]}_kick",
                    force_close={active_vols[0][1]},
                    target_free_flows=min(instance.num_flows, 108),
                )
            )
        weak_list = _find_weak_contracts(instance, x_nom, threshold_teu=200)
        if weak_list:
            recipes.append(
                _BasinRecipe(
                    name="gen_purge_small_kick",
                    forbid_contracts={(m, t) for _, _, m, t in weak_list[:8]},
                    target_free_flows=min(instance.num_flows, 105),
                )
            )
        recipes.append(
            _BasinRecipe(
                name="gen_cold_start",
                is_cold_start=True,
                target_free_flows=instance.num_flows,
                stage1_ratio=0.42,
                max_accept_gap=0.12,
            )
        )

    return recipes


def _select_kick_free_flows(
    instance: Instance,
    base_x: dict[int, int],
    recipe: _BasinRecipe,
    rng: np.random.Generator,
) -> set[int]:
    """Sélectionne un grand voisinage chirurgical (90–130 flux) pour un kick radical."""
    num_f = instance.num_flows
    if recipe.target_free_flows >= num_f:
        return set(range(num_f))

    spot_m = instance.spot_carrier_id
    x_nom, x_scen, base_sc, port_load, carrier_load = _eval_x_scenarios(instance, base_x)
    target = min(num_f, max(90, recipe.target_free_flows))
    selected: set[int] = set()

    # 1. Flux OBLIGATOIRES : tout flux utilisant une compagnie fermée ou un contrat interdit.
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        act = rs[x_nom[rs] > 0]
        for r in act:
            r_i = int(r)
            m = int(instance.route_carrier[r_i])
            if m in recipe.force_close:
                selected.add(fid)
                break
            if recipe.forbid_contracts:
                td = int(instance.route_t_dep[r_i])
                ta = int(instance.route_t_arr[r_i])
                if (m, td) in recipe.forbid_contracts or (m, ta) in recipe.forbid_contracts:
                    selected.add(fid)
                    break

    # 2. Flux internes aux meilleurs hubs des compagnies à ouvrir ou booster.
    priority_m = recipe.force_open | set(recipe.boost_target_vol.keys()) | recipe.focus_carriers
    flow_cur_cost = np.zeros(num_f, dtype=np.int64)
    flow_spot_vol = np.zeros(num_f, dtype=np.int64)
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        flow_cur_cost[fid] = int(np.dot(x_nom[rs], instance.route_unit_cost[rs]))
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            flow_spot_vol[fid] = int(x_nom[r_sp])

    boost_candidates: list[tuple[float, int]] = []
    for m in sorted(priority_m):
        if m in recipe.force_close or m == spot_m:
            continue
        site_score = np.zeros(instance.num_sites, dtype=np.float64)
        f_gains: list[tuple[float, int, int, int]] = []
        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            rm = rs[instance.route_carrier[rs] == m]
            if rm.size == 0:
                continue
            min_uc = int(instance.route_unit_cost[rm].min())
            n_f = int(instance.flow_n[fid])
            gain = float(int(flow_cur_cost[fid]) - n_f * min_uc)
            bonus = 450.0 * n_f if flow_spot_vol[fid] > 0 else 0.0
            sc_val = gain + bonus
            if sc_val > -500.0 * n_f:
                td, ta = int(instance.flow_t_dep[fid]), int(instance.flow_t_arr[fid])
                pos_w = max(100.0 * n_f, sc_val)
                site_score[td] += pos_w
                site_score[ta] += pos_w
                f_gains.append((sc_val, fid, td, ta))

        noise = rng.uniform(0.92, 1.08, size=instance.num_sites)
        hub_k = min(instance.num_sites, int(instance.carrier_max_sites[m]) + 1)
        top_hubs = set(np.argsort(-(site_score * noise))[:hub_k].tolist())
        for sc_val, fid, td, ta in f_gains:
            in_both = int(td in top_hubs) + int(ta in top_hubs)
            if in_both == 2:
                boost_candidates.append((sc_val + 900_000.0, fid))
            elif in_both == 1:
                boost_candidates.append((sc_val + 150_000.0, fid))

    boost_candidates.sort(reverse=True)
    cap_boost = min(target - 22, len(selected) + 52)
    for _sc, fid in boost_candidates:
        if len(selected) >= cap_boost:
            break
        selected.add(fid)

    # 3. Gros flux SPOT (amortit les nouveaux contrats fixes).
    spot_order = sorted(
        [fid for fid in range(num_f) if flow_spot_vol[fid] > 0 and fid not in selected],
        key=lambda f: int(flow_spot_vol[f]),
        reverse=True,
    )
    for fid in spot_order[: max(14, (target - len(selected)) // 2)]:
        if len(selected) >= target - 16:
            break
        selected.add(fid)

    # 4. Déblocage ATOMIQUE de slots sites (contrats faibles < 250 TEU, en priorité sur focus_carriers).
    # Ajoute TOUS les flux d'un contrat (m, t) ensemble pour libérer effectivement le slot dans CP-SAT !
    weak = _find_weak_contracts(instance, x_nom, threshold_teu=250)
    mt_groups = _contract_flow_groups(instance, x_nom)
    weak_prioritized = sorted(
        weak,
        key=lambda it: (int(it[2] in priority_m), it[0], -it[1]),
        reverse=True,
    )
    for _rat, _vol, m, t in weak_prioritized:
        grp = mt_groups.get((m, t), set())
        if not grp or len(grp) > 6:
            continue
        if len(selected | grp) <= target - 8:
            selected.update(grp)

    # 5. Déblocage des ports goulots et des compagnies à fort slack (I/F/E/G).
    if len(selected) < target:
        ws = int(np.argmax(base_sc))
        port_util = np.max(port_load, axis=0) / np.maximum(1.0, instance.port_manut.astype(np.float64))
        hot_ports = set(int(p) for p in np.argsort(-port_util)[:10] if port_util[p] >= 0.72)
        c_slack = np.min(carrier_load, axis=0) - instance.carrier_min_trans_int
        relieve_scores: list[tuple[float, int]] = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            p_hits = sum(
                1
                for r in act
                if int(instance.route_p_dep[int(r)]) in hot_ports
                or int(instance.route_p_arr[int(r)]) in hot_ports
            )
            has_slack_m = any(
                int(instance.route_carrier[int(r)]) == spot_m
                or int(c_slack[int(instance.route_carrier[int(r)])]) > 1500
                for r in act
            )
            ws_cost = float(np.dot(x_scen[ws, rs], instance.route_unit_cost[rs]))
            score = (
                p_hits * 260_000.0
                + (180_000.0 if has_slack_m else 0.0)
                + ws_cost * 0.12
                + float(rng.uniform(0.0, 40_000.0))
            )
            relieve_scores.append((score, fid))
        relieve_scores.sort(reverse=True)
        for _s, fid in relieve_scores[: max(0, target - len(selected))]:
            selected.add(fid)

    return selected


def _select_basin_routes(
    instance: Instance,
    meta: _InstanceMeta,
    ref_x: dict[int, int] | None,
    free_flows: set[int],
    focus_carriers: set[int],
    exclude_carriers: set[int],
    forbid_contracts: set[tuple[int, int]],
    max_total_per_flow: int,
    is_cold_start: bool,
    rng: np.random.Generator,
) -> dict[int, list[int]]:
    """Sélectionne un sous-réseau compact (4 à 8 routes/flux) garantissant vitesse et qualité."""
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    ref_dict = ref_x or {}
    c_jitter = rng.uniform(0.95, 1.05, size=instance.num_carriers) if is_cold_start else np.ones(instance.num_carriers)

    selected: dict[int, list[int]] = {}
    for fid in free_flows:
        rs = instance.flow_routes[fid]
        keep: set[int] = set()
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            keep.add(r_sp)

        by_carrier: dict[int, list[int]] = defaultdict(list)
        for r in rs:
            ri = int(r)
            m = int(instance.route_carrier[ri])
            if m in exclude_carriers:
                continue
            if m != spot_m and forbid_contracts:
                if (m, int(instance.route_t_dep[ri])) in forbid_contracts or (
                    m,
                    int(instance.route_t_arr[ri]),
                ) in forbid_contracts:
                    continue
            if ref_dict.get(ri, 0) > 0:
                keep.add(ri)
            if m != spot_m:
                by_carrier[m].append(ri)

        ranked: list[tuple[int, float, int, list[int]]] = []
        for m, r_list in by_carrier.items():
            r_list.sort(key=lambda r: int(instance.route_unit_cost[r]))
            prio = 0 if m in focus_carriers else 1
            score = float(instance.route_unit_cost[r_list[0]]) * float(c_jitter[m])
            ranked.append((prio, score, m, r_list))
        ranked.sort(key=lambda it: (it[0], it[1]))

        for prio, _sc, m, r_list in ranked:
            if len(keep) >= max_total_per_flow and prio > 0:
                break
            keep.add(r_list[0])
            # Ajoute une 2e route sur les compagnies focus en descente ou un secours disjoint en panne partielle.
            if prio == 0 and max_total_per_flow >= 7 and len(r_list) > 1:
                keep.add(r_list[1])
            if not meta.carrier_whole_scen[m] and len(r_list) > 1:
                if prio == 0 or len(keep) < max_total_per_flow:
                    d0 = dis[:, r_list[0]]
                    if np.any(d0):
                        best_alt = -1
                        best_ov = int(np.sum(d0)) + 1
                        for r_alt in r_list[1:]:
                            ov = int(np.sum(d0 & dis[:, r_alt]))
                            if ov < best_ov:
                                best_ov = ov
                                best_alt = r_alt
                                if ov == 0:
                                    break
                        if best_alt >= 0:
                            keep.add(best_alt)

        selected[fid] = sorted(keep)
    return selected


def _build_basin_cp_model(
    instance: Instance,
    meta: _InstanceMeta,
    base_x: dict[int, int] | None,
    base_y: dict[tuple[int, int], int] | None,
    free_flows: set[int],
    cand_routes_map: dict[int, list[int]],
    include_reuse: bool,
    force_open_carriers: set[int],
    force_close_carriers: set[int],
    boost_target_vol: dict[int, int],
    boost_weight: int,
    z_upper_bound: int,
    hint_mode: str = "full",
) -> tuple[cp_model.CpModel, Any]:
    """Construit un modèle CP-SAT creux avec hint complet (y compris ``Z``) et boost souple."""
    model = cp_model.CpModel()
    num_s = instance.num_scenarios
    num_p = instance.num_ports
    num_m = instance.num_carriers
    num_t = instance.num_sites
    spot_m = instance.spot_carrier_id
    dis = instance.scenario_disabled
    s0 = meta.nominal_scen_id if meta.has_nominal_scen else 0
    use_full_hint = hint_mode == "full" and base_x is not None

    fixed_x: dict[int, int] = {}
    fixed_port_load = np.zeros((num_s, num_p), dtype=np.int64)
    fixed_carrier_load = np.zeros((num_s, num_m), dtype=np.int64)
    fixed_e_mt = np.zeros((num_s, num_m, num_t), dtype=np.bool_)
    fixed_var_cost = np.zeros(num_s, dtype=np.int64)

    if base_x is not None:
        base_x_nom, base_x_scen, _, _, _ = _eval_x_scenarios(instance, base_x)
    else:
        base_x_nom = np.zeros(instance.num_routes, dtype=np.int64)
        base_x_scen = np.zeros((num_s, instance.num_routes), dtype=np.int64)

    for fid in range(instance.num_flows):
        if fid in free_flows:
            continue
        for r in instance.flow_routes[fid]:
            r_i = int(r)
            q_nom = int(base_x_nom[r_i])
            if q_nom <= 0:
                continue
            fixed_x[r_i] = q_nom
            xs = base_x_scen[:, r_i]
            pd = int(instance.route_p_dep[r_i])
            pa = int(instance.route_p_arr[r_i])
            m = int(instance.route_carrier[r_i])
            td = int(instance.route_t_dep[r_i])
            ta = int(instance.route_t_arr[r_i])
            uc = int(instance.route_unit_cost[r_i])
            fixed_port_load[:, pd] += xs
            fixed_port_load[:, pa] += xs
            fixed_carrier_load[:, m] += xs
            fixed_var_cost += xs * uc
            pos = xs > 0
            fixed_e_mt[pos, m, td] = True
            fixed_e_mt[pos, m, ta] = True

    # 1. Variables u[r], x[r] et reroutage dédupliqué x^s[r] des flux libres.
    u_var: dict[int, cp_model.IntVar] = {}
    x_var: dict[int, cp_model.IntVar] = {}
    scen_free_xs: list[list[tuple[int, Any]]] = [[] for _ in range(num_s)]
    scen_aff_deltas: list[list[tuple[list[int], list[tuple[int, Any]]]]] = [
        [] for _ in range(num_s)
    ]
    scen_aff_count = np.zeros(num_s, dtype=np.int32)
    free_flow_list = sorted(fid for fid in free_flows if int(instance.flow_n[fid]) > 0)
    num_free_flows = len(free_flow_list)

    free_flow_routes: dict[int, list[int]] = {}
    for fid in free_flow_list:
        n_f = int(instance.flow_n[fid])
        r_set = {
            int(r)
            for r in cand_routes_map[fid]
            if int(instance.route_carrier[int(r)]) not in force_close_carriers
        }
        # Garantit l'inclusion de toutes les routes actives du hint complet.
        if use_full_hint:
            for r in instance.flow_routes[fid]:
                ri = int(r)
                if base_x_nom[ri] > 0 and int(instance.route_carrier[ri]) not in force_close_carriers:
                    r_set.add(ri)
        r_sp_fid = int(instance.flow_spot_route[fid])
        if r_sp_fid >= 0:
            r_set.add(r_sp_fid)
        r_list = sorted(r_set)
        free_flow_routes[fid] = r_list

        f_u: list[cp_model.IntVar] = []
        f_x: list[cp_model.IntVar] = []
        for r in r_list:
            uv = model.new_bool_var(f"u_{r}")
            xv = model.new_int_var(0, n_f, f"x_{r}")
            model.add(xv >= uv)
            model.add(xv <= n_f * uv)
            if use_full_hint:
                q0 = int(base_x_nom[r])
                model.add_hint(uv, 1 if q0 > 0 else 0)
                model.add_hint(xv, q0)
            u_var[r] = uv
            x_var[r] = xv
            f_u.append(uv)
            f_x.append(xv)

        sum_u = cp_model.LinearExpr.sum(f_u)
        model.add(sum_u >= 1)
        model.add(sum_u <= 2)
        model.add(cp_model.LinearExpr.sum(f_x) == n_f)

        r_arr = np.asarray(r_list, dtype=np.int64)
        sig_cache: dict[bytes, list[tuple[int, Any]]] = {}
        for sc in range(num_s):
            d_mask = dis[sc, r_arr]
            if not np.any(d_mask):
                for r in r_list:
                    scen_free_xs[sc].append((r, x_var[r]))
                continue

            scen_aff_count[sc] += 1
            key = d_mask.tobytes()
            cached = sig_cache.get(key)
            if cached is None:
                alive_r = [r_list[k] for k in range(len(r_list)) if not d_mask[k]]
                model.add(cp_model.LinearExpr.sum([u_var[r] for r in alive_r]) >= 1)
                if len(alive_r) == 1:
                    cached = [(alive_r[0], n_f)]
                else:
                    cached = []
                    xs_vars_sig: list[cp_model.IntVar] = []
                    for r in alive_r:
                        v = model.new_int_var(0, n_f, f"xs_{sc}_{r}")
                        model.add(v <= n_f * u_var[r])
                        model.add(v >= x_var[r])
                        if use_full_hint:
                            model.add_hint(v, int(base_x_scen[sc, r]))
                        cached.append((r, v))
                        xs_vars_sig.append(v)
                    model.add(cp_model.LinearExpr.sum(xs_vars_sig) == n_f)
                sig_cache[key] = cached
            scen_free_xs[sc].extend(cached)
            scen_aff_deltas[sc].append((r_list, cached))

    # 2. Contraintes de manutention des ports (Éq. 9) vectorisées.
    for sc in range(num_s):
        port_vars: dict[int, list[cp_model.IntVar]] = defaultdict(list)
        port_coeffs: dict[int, list[int]] = defaultdict(list)
        port_const: dict[int, int] = defaultdict(int)
        for r, var_or_c in scen_free_xs[sc]:
            pd = int(instance.route_p_dep[r])
            pa = int(instance.route_p_arr[r])
            if isinstance(var_or_c, int):
                port_const[pd] += var_or_c
                port_const[pa] += var_or_c
            elif pd == pa:
                port_vars[pd].append(var_or_c)
                port_coeffs[pd].append(2)
            else:
                port_vars[pd].append(var_or_c)
                port_coeffs[pd].append(1)
                port_vars[pa].append(var_or_c)
                port_coeffs[pa].append(1)
        for p, v_list in port_vars.items():
            rem_cap = int(instance.port_manut[p]) - int(fixed_port_load[sc, p]) - port_const[p]
            model.add(cp_model.LinearExpr.weighted_sum(v_list, port_coeffs[p]) <= rem_cap)

    # 3. Activation des sites e_{m,t}^s, contraintes compagnies et variables de boost souple.
    e_cache: dict[tuple[int, int, tuple[int, ...]], cp_model.IntVar] = {}
    scen_e_vars: list[list[tuple[int, cp_model.IntVar]]] = [[] for _ in range(num_s)]
    fixed_contracts_cost = np.zeros(num_s, dtype=np.int64)
    seen_max_site_cons: set[tuple[int, int, tuple[int, ...]]] = set()

    scen_carrier_vars: list[dict[int, list[cp_model.IntVar]]] = [
        defaultdict(list) for _ in range(num_s)
    ]
    scen_carrier_const: list[dict[int, int]] = [defaultdict(int) for _ in range(num_s)]
    scen_mt_routes: list[dict[tuple[int, int], list[int]]] = [
        defaultdict(list) for _ in range(num_s)
    ]

    for sc in range(num_s):
        for r, var_or_c in scen_free_xs[sc]:
            m = int(instance.route_carrier[r])
            if isinstance(var_or_c, int):
                scen_carrier_const[sc][m] += var_or_c
            else:
                scen_carrier_vars[sc][m].append(var_or_c)
            if m != spot_m:
                td = int(instance.route_t_dep[r])
                ta = int(instance.route_t_arr[r])
                if not fixed_e_mt[sc, m, td]:
                    scen_mt_routes[sc][(m, td)].append(r)
                if ta != td and not fixed_e_mt[sc, m, ta]:
                    scen_mt_routes[sc][(m, ta)].append(r)

    shared_w: dict[int, cp_model.IntVar] = {}
    shared_sites_var: dict[int, cp_model.IntVar] = {}
    for m in range(num_m):
        if m == spot_m:
            continue
        if meta.carrier_whole_scen[m] and meta.has_nominal_scen:
            if (
                fixed_carrier_load[s0, m] == 0
                and scen_carrier_const[s0].get(m, 0) == 0
                and scen_carrier_vars[s0].get(m)
            ):
                wm = model.new_bool_var(f"w_{m}")
                if use_full_hint:
                    base_m_load = int(
                        sum(base_x_nom[r] for r in u_var if int(instance.route_carrier[r]) == m)
                    )
                    model.add_hint(wm, 1 if base_m_load > 0 else 0)
                if m in force_open_carriers:
                    model.add(wm == 1)
                shared_w[m] = wm

    boost_vars: list[cp_model.IntVar] = []
    for sc in range(num_s):
        for m in range(num_m):
            v_terms = scen_carrier_vars[sc].get(m, [])
            c_term = scen_carrier_const[sc].get(m, 0)
            f_load = int(fixed_carrier_load[sc, m]) + c_term
            if m == spot_m:
                if v_terms:
                    rem = int(instance.carrier_trans[m]) - f_load
                    if rem < int(instance.flow_n.sum()):
                        model.add(cp_model.LinearExpr.sum(v_terms) <= rem)
                continue

            f_sites = int(np.sum(fixed_e_mt[sc, m]))
            fixed_contracts_cost[sc] += f_sites * int(instance.carrier_fixed_cost[m])

            m_e_vars: list[cp_model.IntVar] = []
            for t in range(num_t):
                r_mt = scen_mt_routes[sc].get((m, t))
                if not r_mt:
                    continue
                sig = tuple(sorted(set(r_mt)))
                key = (m, t, sig)
                ev = e_cache.get(key)
                if ev is None:
                    if len(sig) == 1:
                        ev = u_var[sig[0]]
                    else:
                        ev = model.new_bool_var(f"e_{m}_{t}_{len(e_cache)}")
                        model.add_max_equality(ev, [u_var[r] for r in sig])
                        if use_full_hint:
                            hint_e = 1 if any(base_x_nom[r] > 0 for r in sig) else 0
                            model.add_hint(ev, hint_e)
                    e_cache[key] = ev
                m_e_vars.append(ev)

            max_rem_sites = int(instance.carrier_max_sites[m]) - f_sites
            if meta.carrier_whole_scen[m] and meta.has_nominal_scen and m_e_vars:
                if m not in shared_sites_var:
                    sv = model.new_int_var(0, max(0, max_rem_sites), f"sites_{m}")
                    model.add(sv == cp_model.LinearExpr.sum(m_e_vars))
                    if use_full_hint:
                        used_t = {
                            t
                            for r in u_var
                            if base_x_nom[r] > 0 and int(instance.route_carrier[r]) == m
                            for t in (int(instance.route_t_dep[r]), int(instance.route_t_arr[r]))
                            if not fixed_e_mt[s0, m, t]
                        }
                        model.add_hint(sv, min(max(0, max_rem_sites), len(used_t)))
                    if m in shared_w:
                        model.add(sv <= max_rem_sites * shared_w[m])
                    shared_sites_var[m] = sv
                scen_e_vars[sc].append((m, shared_sites_var[m]))
            elif m_e_vars:
                for ev in m_e_vars:
                    scen_e_vars[sc].append((m, ev))

            if not v_terms and f_load == 0:
                continue
            max_tr = int(instance.carrier_trans[m])
            min_tr = int(instance.carrier_min_trans_int[m])
            load_expr = cp_model.LinearExpr.sum(v_terms) if v_terms else 0

            if f_load > 0:
                if f_load < min_tr:
                    model.add(load_expr >= min_tr - f_load)
                model.add(load_expr <= max_tr - f_load)
                if m_e_vars and m not in shared_sites_var:
                    ms_key = (m, f_sites, tuple(v.index for v in m_e_vars))
                    if ms_key not in seen_max_site_cons:
                        seen_max_site_cons.add(ms_key)
                        model.add(cp_model.LinearExpr.sum(m_e_vars) <= max_rem_sites)
            elif m in shared_w:
                wm = shared_w[m]
                if sc == s0:
                    model.add(load_expr >= min_tr * wm)
                model.add(load_expr <= max_tr * wm)
            else:
                wms = model.new_bool_var(f"w_{sc}_{m}")
                if use_full_hint:
                    base_sc_m = int(
                        sum(base_x_scen[sc, r] for r in u_var if int(instance.route_carrier[r]) == m)
                    )
                    model.add_hint(wms, 1 if base_sc_m > 0 else 0)
                if m in force_open_carriers and sc == s0:
                    model.add(wms == 1)
                model.add(load_expr >= min_tr * wms)
                model.add(load_expr <= max_tr * wms)
                if m_e_vars:
                    model.add(cp_model.LinearExpr.sum(m_e_vars) <= max_rem_sites * wms)

            # Bonus souple de montée en charge vers la cible LP (sans jamais casser la faisabilité !).
            if sc == s0 and boost_weight > 0 and m in boost_target_vol and v_terms:
                tgt = min(max_tr, int(boost_target_vol[m]))
                if tgt > f_load:
                    bv = model.new_int_var(0, tgt - f_load, f"boost_{m}")
                    model.add(bv <= load_expr)
                    if use_full_hint:
                        cur_free_m = int(
                            sum(base_x_nom[r] for r in u_var if int(instance.route_carrier[r]) == m)
                        )
                        model.add_hint(bv, min(tgt - f_load, cur_free_m))
                    boost_vars.append(bv)

    # 4. Réutilisation y : agrégation exacte save_m (whole_carrier) ou différentielle creuse (partiel).
    y_out_var: dict[int, cp_model.IntVar] = {}
    y_in_var: dict[int, cp_model.IntVar] = {}
    y_out_cap: dict[int, int] = {}
    y_in_cap: dict[int, int] = {}
    save_m_var: dict[int, cp_model.IntVar] = {}
    fixed_reuse_const = np.zeros(num_s, dtype=np.int64)
    y_out_hint: dict[int, int] = defaultdict(int)
    y_in_hint: dict[int, int] = defaultdict(int)
    active_reutil_sites: set[int] = set()
    base_y_dict = base_y or {}

    if include_reuse and meta.has_nominal_scen and meta.reutil_sites:
        reutil_set = set(meta.reutil_sites)
        for fid in free_flow_list:
            td = int(instance.flow_t_dep[fid])
            ta = int(instance.flow_t_arr[fid])
            if td in reutil_set:
                active_reutil_sites.add(td)
            if ta in reutil_set:
                active_reutil_sites.add(ta)

        for (r1, r2), qy in base_y_dict.items():
            if qy <= 0:
                continue
            t_site = int(instance.route_t_arr[r1])
            if t_site in active_reutil_sites:
                y_out_hint[r1] += qy
                y_in_hint[r2] += qy
            else:
                gain = (
                    int(instance.route_truck_arr_cost[r1])
                    + int(instance.route_truck_dep_cost[r2])
                ) * qy
                alive = (~dis[:, r1]) & (~dis[:, r2])
                fixed_reuse_const[alive] += gain

        if active_reutil_sites:
            arr_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
            dep_tm: dict[tuple[int, int], list[int]] = defaultdict(list)
            for r in u_var:
                m = int(instance.route_carrier[r])
                ta = int(instance.route_t_arr[r])
                td = int(instance.route_t_dep[r])
                if ta in active_reutil_sites:
                    arr_tm[(ta, m)].append(r)
                if td in active_reutil_sites:
                    dep_tm[(td, m)].append(r)
            for r in fixed_x:
                m = int(instance.route_carrier[r])
                ta = int(instance.route_t_arr[r])
                td = int(instance.route_t_dep[r])
                if ta in active_reutil_sites:
                    arr_tm[(ta, m)].append(r)
                if td in active_reutil_sites:
                    dep_tm[(td, m)].append(r)

            z_by_site: dict[int, list[cp_model.IntVar]] = defaultdict(list)
            for (t, m), a_list in arr_tm.items():
                d_list = dep_tm.get((t, m))
                if not d_list:
                    continue
                cap_t = int(instance.site_reutil[t])
                o_vars: list[cp_model.IntVar] = []
                sum_o_max = 0
                for r in a_list:
                    r_cap = (
                        min(cap_t, int(instance.flow_n[instance.route_flow[r]]))
                        if r in x_var
                        else min(cap_t, fixed_x[r])
                    )
                    v = model.new_int_var(0, r_cap, f"yo_{r}")
                    if r in x_var:
                        model.add(v <= x_var[r])
                    if use_full_hint:
                        model.add_hint(v, min(r_cap, y_out_hint.get(r, 0)))
                    y_out_var[r] = v
                    y_out_cap[r] = r_cap
                    o_vars.append(v)
                    sum_o_max += r_cap

                i_vars: list[cp_model.IntVar] = []
                sum_i_max = 0
                for r in d_list:
                    r_cap = (
                        min(cap_t, int(instance.flow_n[instance.route_flow[r]]))
                        if r in x_var
                        else min(cap_t, fixed_x[r])
                    )
                    v = model.new_int_var(0, r_cap, f"yi_{r}")
                    if r in x_var:
                        model.add(v <= x_var[r])
                    if use_full_hint:
                        model.add_hint(v, min(r_cap, y_in_hint.get(r, 0)))
                    y_in_var[r] = v
                    y_in_cap[r] = r_cap
                    i_vars.append(v)
                    sum_i_max += r_cap

                z_cap = min(cap_t, sum_o_max, sum_i_max)
                zv = model.new_int_var(0, z_cap, f"z_{t}_{m}")
                model.add(cp_model.LinearExpr.sum(o_vars) == zv)
                model.add(cp_model.LinearExpr.sum(i_vars) == zv)
                if use_full_hint:
                    z_hint_tm = sum(y_out_hint.get(r, 0) for r in a_list)
                    model.add_hint(zv, min(z_cap, z_hint_tm))
                z_by_site[t].append(zv)

            for t, z_list in z_by_site.items():
                model.add(cp_model.LinearExpr.sum(z_list) <= int(instance.site_reutil[t]))

            for m in range(num_m):
                if not meta.carrier_whole_scen[m]:
                    continue
                sv_vars: list[cp_model.IntVar] = []
                sv_coeffs: list[int] = []
                sv_max = 0
                sv_hint = 0
                for r, yv in y_out_var.items():
                    if int(instance.route_carrier[r]) == m:
                        ca = int(instance.route_truck_arr_cost[r])
                        if ca > 0:
                            sv_vars.append(yv)
                            sv_coeffs.append(ca)
                            sv_max += ca * y_out_cap[r]
                            sv_hint += ca * y_out_hint.get(r, 0)
                for r, yv in y_in_var.items():
                    if int(instance.route_carrier[r]) == m:
                        cd = int(instance.route_truck_dep_cost[r])
                        if cd > 0:
                            sv_vars.append(yv)
                            sv_coeffs.append(cd)
                            sv_max += cd * y_in_cap[r]
                            sv_hint += cd * y_in_hint.get(r, 0)
                if sv_vars:
                    sm = model.new_int_var(0, sv_max, f"save_{m}")
                    model.add(sm == cp_model.LinearExpr.weighted_sum(sv_vars, sv_coeffs))
                    if use_full_hint:
                        model.add_hint(sm, min(sv_max, sv_hint))
                    save_m_var[m] = sm
    elif base_y_dict and len(free_flows) < instance.num_flows:
        touched_sites = {int(instance.flow_t_dep[f]) for f in free_flow_list} | {
            int(instance.flow_t_arr[f]) for f in free_flow_list
        }
        for (r1, r2), qy in base_y_dict.items():
            if qy > 0 and int(instance.route_t_arr[r1]) not in touched_sites:
                gain = (
                    int(instance.route_truck_arr_cost[r1])
                    + int(instance.route_truck_dep_cost[r2])
                ) * qy
                alive = (~dis[:, r1]) & (~dis[:, r2])
                fixed_reuse_const[alive] += gain

    # Forme différentielle ultra-creuse pour la réutilisation sur pannes partielles.
    part_yo = [
        (r, yv, int(instance.route_truck_arr_cost[r]))
        for r, yv in y_out_var.items()
        if int(instance.route_carrier[r]) not in save_m_var
        and int(instance.route_truck_arr_cost[r]) > 0
    ]
    part_yi = [
        (r, yv, int(instance.route_truck_dep_cost[r]))
        for r, yv in y_in_var.items()
        if int(instance.route_carrier[r]) not in save_m_var
        and int(instance.route_truck_dep_cost[r]) > 0
    ]
    nom_part_reuse: cp_model.IntVar | None = None
    if part_yo or part_yi:
        pr_vars = [yv for _, yv, _ in part_yo] + [yv for _, yv, _ in part_yi]
        pr_coeffs = [c for _, _, c in part_yo] + [c for _, _, c in part_yi]
        pr_max = sum(c * y_out_cap[r] for r, _, c in part_yo) + sum(
            c * y_in_cap[r] for r, _, c in part_yi
        )
        nom_part_reuse = model.new_int_var(0, pr_max, "nom_part_reuse")
        model.add(nom_part_reuse == cp_model.LinearExpr.weighted_sum(pr_vars, pr_coeffs))
        if use_full_hint:
            pr_hint = sum(c * y_out_hint.get(r, 0) for r, _, c in part_yo) + sum(
                c * y_in_hint.get(r, 0) for r, _, c in part_yi
            )
            model.add_hint(nom_part_reuse, min(pr_max, pr_hint))

    # 5. Coût nominal des flux libres (forme différentielle creuse).
    use_diff_scens = {
        sc for sc in range(num_s) if num_free_flows > 0 and scen_aff_count[sc] * 2 < num_free_flows
    }
    nom_var: cp_model.IntVar | None = None
    if use_diff_scens and x_var:
        nom_v_list = list(x_var.values())
        nom_c_list = [int(instance.route_unit_cost[r]) for r in x_var]
        nom_max = sum(
            int(instance.flow_n[fid])
            * max(int(instance.route_unit_cost[r]) for r in free_flow_routes[fid])
            for fid in free_flow_list
        )
        nom_var = model.new_int_var(0, nom_max, "nom_var")
        model.add(nom_var == cp_model.LinearExpr.weighted_sum(nom_v_list, nom_c_list))
        if use_full_hint:
            nom_hint = sum(int(instance.route_unit_cost[r]) * int(base_x_nom[r]) for r in x_var)
            model.add_hint(nom_var, min(nom_max, nom_hint))

    # 6. Calcul exact du hint pour Z (crucial pour déclencher les workers LNS de CP-SAT à t=0.05s !).
    z_hint_val: int | None = None
    if use_full_hint:
        sc_hints = np.zeros(num_s, dtype=np.int64)
        for sc in range(num_s):
            free_v = sum(
                int(instance.route_unit_cost[r]) * int(base_x_scen[sc, r])
                for r, _ in scen_free_xs[sc]
            )
            e_chk = np.zeros((num_m, num_t), dtype=np.int8)
            for r in np.flatnonzero(base_x_scen[sc] > 0):
                m_r = int(instance.route_carrier[r])
                if m_r != spot_m:
                    e_chk[m_r, int(instance.route_t_dep[r])] = 1
                    e_chk[m_r, int(instance.route_t_arr[r])] = 1
            tot_fix = int(np.dot(e_chk.sum(axis=1), instance.carrier_fixed_cost))
            reuse_h = int(fixed_reuse_const[sc])
            if y_out_var:
                for r in y_out_var:
                    if not dis[sc, r]:
                        reuse_h += int(instance.route_truck_arr_cost[r]) * y_out_hint.get(r, 0)
                for r in y_in_var:
                    if not dis[sc, r]:
                        reuse_h += int(instance.route_truck_dep_cost[r]) * y_in_hint.get(r, 0)
            sc_hints[sc] = int(fixed_var_cost[sc]) + free_v + tot_fix - reuse_h
        z_hint_val = int(sc_hints.max())

    z_ub_eff = max(int(z_upper_bound), (z_hint_val + 1_000_000) if z_hint_val is not None else 1)
    z_var = model.new_int_var(0, z_ub_eff, "Z")
    if z_hint_val is not None:
        model.add_hint(z_var, z_hint_val)

    tot_part_y = len(part_yo) + len(part_yi)
    for sc in range(num_s):
        const_sc = (
            int(fixed_var_cost[sc])
            + int(fixed_contracts_cost[sc])
            - int(fixed_reuse_const[sc])
        )
        o_vars_sc: list[cp_model.IntVar] = [z_var]
        o_coeffs_sc: list[int] = [-1]

        if sc in use_diff_scens and nom_var is not None:
            o_vars_sc.append(nom_var)
            o_coeffs_sc.append(1)
            for r_list, cached in scen_aff_deltas[sc]:
                for r in r_list:
                    o_vars_sc.append(x_var[r])
                    o_coeffs_sc.append(-int(instance.route_unit_cost[r]))
                for r, var_or_c in cached:
                    uc = int(instance.route_unit_cost[r])
                    if isinstance(var_or_c, int):
                        const_sc += uc * var_or_c
                    else:
                        o_vars_sc.append(var_or_c)
                        o_coeffs_sc.append(uc)
        else:
            for r, var_or_c in scen_free_xs[sc]:
                uc = int(instance.route_unit_cost[r])
                if isinstance(var_or_c, int):
                    const_sc += uc * var_or_c
                else:
                    o_vars_sc.append(var_or_c)
                    o_coeffs_sc.append(uc)

        for m, ev in scen_e_vars[sc]:
            fc = int(instance.carrier_fixed_cost[m])
            if fc > 0:
                o_vars_sc.append(ev)
                o_coeffs_sc.append(fc)

        for m, sm in save_m_var.items():
            if meta.scen_carrier_alive[sc, m]:
                o_vars_sc.append(sm)
                o_coeffs_sc.append(-1)

        if nom_part_reuse is not None:
            dis_yo = [(yv, ca) for r, yv, ca in part_yo if dis[sc, r]]
            dis_yi = [(yv, cd) for r, yv, cd in part_yi if dis[sc, r]]
            if (len(dis_yo) + len(dis_yi)) * 2 < tot_part_y:
                o_vars_sc.append(nom_part_reuse)
                o_coeffs_sc.append(-1)
                for yv, ca in dis_yo:
                    o_vars_sc.append(yv)
                    o_coeffs_sc.append(ca)
                for yv, cd in dis_yi:
                    o_vars_sc.append(yv)
                    o_coeffs_sc.append(cd)
            else:
                for r, yv, ca in part_yo:
                    if not dis[sc, r]:
                        o_vars_sc.append(yv)
                        o_coeffs_sc.append(-ca)
                for r, yv, cd in part_yi:
                    if not dis[sc, r]:
                        o_vars_sc.append(yv)
                        o_coeffs_sc.append(-cd)

        model.add(cp_model.LinearExpr.weighted_sum(o_vars_sc, o_coeffs_sc) <= -const_sc)

    if boost_vars and boost_weight > 0:
        obj_vars = [z_var] + boost_vars
        obj_coeffs = [1] + [-int(boost_weight)] * len(boost_vars)
        model.minimize(cp_model.LinearExpr.weighted_sum(obj_vars, obj_coeffs))
    else:
        model.minimize(z_var)

    fixed_y_untouched = {
        k: v
        for k, v in base_y_dict.items()
        if v > 0 and int(instance.route_t_arr[k[0]]) not in active_reutil_sites
    }

    def extract_fn(
        value_fn: Any,
    ) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[tuple[int, int], int]]:
        x_out = dict(fixed_x)
        for r, xv in x_var.items():
            val = int(value_fn(xv))
            if val > 0:
                x_out[r] = val
        yo_out: dict[int, int] = {}
        yi_out: dict[int, int] = {}
        if meta.whole_carrier_scens and y_out_var:
            for r, yv in y_out_var.items():
                val = int(value_fn(yv))
                if val > 0:
                    yo_out[r] = val
            for r, yv in y_in_var.items():
                val = int(value_fn(yv))
                if val > 0:
                    yi_out[r] = val
        return x_out, yo_out, yi_out, fixed_y_untouched

    return model, extract_fn


def _solve_cp_subproblem(
    instance: Instance,
    meta: _InstanceMeta,
    manager: SolutionManager[Instance, Solution],
    model: cp_model.CpModel,
    extract_fn: Any,
    time_limit: float,
    seed: int,
    global_best_cost: float,
    exact_y_on_final: bool = True,
) -> tuple[str, dict[int, int] | None, dict[tuple[int, int], int] | None, float, float]:
    """Résout le modèle CP-SAT (<= 4 workers), évalue y exactement et soumet tout record global."""
    state: dict[str, Any] = {
        "local_best_cost": float("inf"),
        "local_best_x": None,
        "local_best_y": None,
        "global_best_cost": global_best_cost,
    }

    def evaluate_and_record(
        raw_sol: tuple[dict[int, int], dict[int, int], dict[int, int], dict[tuple[int, int], int]],
        solve_mip_y: bool,
    ) -> None:
        x_map, yo_map, yi_map, fixed_y_part = raw_sol
        if meta.whole_carrier_scens and (yo_map or fixed_y_part) and not solve_mip_y:
            y_map = dict(fixed_y_part)
            y_map.update(_match_marginals_to_y(instance, yo_map, yi_map))
            _, _, base_sc, _, _ = _eval_x_scenarios(instance, x_map)
            true_cost = float(_eval_y_worst_cost(instance, base_sc, y_map))
        else:
            y_map, true_cost_int = compute_minmax_reuse(
                instance,
                x_map,
                meta,
                solve_mip=solve_mip_y,
                mip_time_limit=0.35 if solve_mip_y else 0.12,
            )
            true_cost = float(true_cost_int)

        if true_cost < state["local_best_cost"] - 1e-9 or state["local_best_x"] is None:
            state["local_best_cost"] = true_cost
            state["local_best_x"] = x_map
            state["local_best_y"] = y_map

        if true_cost < state["global_best_cost"] - 1e-9:
            sol = Solution(x=x_map, y=y_map)
            accepted, res = manager.submit(sol, solver_name=SOLVER_NAME)
            if res.feasible and res.cost < state["global_best_cost"] - 1e-9:
                state["global_best_cost"] = res.cost
                state["local_best_cost"] = min(state["local_best_cost"], res.cost)
                state["local_best_x"] = x_map
                state["local_best_y"] = y_map
            elif accepted and res.feasible:
                state["global_best_cost"] = min(state["global_best_cost"], res.cost)

    class _BasinCallback(cp_model.CpSolverSolutionCallback):
        def __init__(self) -> None:
            super().__init__()
            self.last_cp_obj = float("inf")
            self.last_eval_t = 0.0

        def on_solution_callback(self) -> None:
            # Sur pannes partielles et courts sous-problèmes, évite de bloquer CP-SAT
            # avec des appels HiGHS dans le callback ; l'évaluation exacte finale suffit.
            if not meta.whole_carrier_scens and time_limit <= 9.5:
                return
            obj = float(self.objective_value)
            if obj < self.last_cp_obj - 1e-9:
                self.last_cp_obj = obj
                now = time.perf_counter()
                min_gap = 0.35 if meta.whole_carrier_scens else 2.5
                if (now - self.last_eval_t) < min_gap:
                    return
                self.last_eval_t = now
                raw = extract_fn(self.value)
                evaluate_and_record(raw, solve_mip_y=False)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.8, float(time_limit))
    solver.parameters.num_search_workers = MAX_CPU_WORKERS
    solver.parameters.random_seed = int(seed)
    solver.parameters.log_search_progress = False
    solver.parameters.repair_hint = True
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.symmetry_level = 0

    cb = _BasinCallback()
    status = solver.solve(model, cb)
    status_name = solver.status_name(status)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        final_raw = extract_fn(solver.value)
        evaluate_and_record(final_raw, solve_mip_y=exact_y_on_final)

    return (
        status_name,
        state["local_best_x"],
        state["local_best_y"],
        state["local_best_cost"],
        state["global_best_cost"],
    )


def _pick_descent_flows(
    instance: Instance,
    meta: _InstanceMeta,
    cur_x: dict[int, int],
    mode: str,
    target_size: int,
    focus_carriers: set[int],
    rng: np.random.Generator,
) -> set[int]:
    """Construit un voisinage intensif (45–65 flux) pour la descente en Étape 2."""
    num_f = instance.num_flows
    spot_m = instance.spot_carrier_id
    x_nom, x_scen, base_sc, port_load, carrier_load = _eval_x_scenarios(instance, cur_x)

    flow_spot = np.zeros(num_f, dtype=np.int64)
    flow_carriers: list[set[int]] = []
    for fid in range(num_f):
        rs = instance.flow_routes[fid]
        r_sp = int(instance.flow_spot_route[fid])
        if r_sp >= 0:
            flow_spot[fid] = int(x_nom[r_sp])
        cs = {int(instance.route_carrier[int(r)]) for r in rs if x_nom[int(r)] > 0}
        flow_carriers.append(cs)

    selected: set[int] = set()

    if mode == "spot_weak_contracts":
        # Libération ATOMIQUE des petits contrats (< 250 TEU) pour débloquer réellement les slots sites !
        weak = _find_weak_contracts(instance, x_nom, threshold_teu=250)
        mt_groups = _contract_flow_groups(instance, x_nom)
        weak_ord = sorted(
            weak,
            key=lambda it: (int(it[2] in focus_carriers), it[0]),
            reverse=True,
        )
        for _rat, _vol, m, t in weak_ord:
            grp = mt_groups.get((m, t), set())
            if not grp or len(grp) > 5:
                continue
            if len(selected | grp) <= (target_size * 3) // 5:
                selected.update(grp)
        spot_ord = sorted(
            [f for f in range(num_f) if flow_spot[f] > 0 and f not in selected],
            key=lambda f: int(flow_spot[f]),
            reverse=True,
        )
        for fid in spot_ord[: max(16, target_size // 2)]:
            if len(selected) >= target_size:
                break
            selected.add(fid)

    elif mode == "worst_scen_ports":
        top_ws = np.argsort(-base_sc)[:5]
        s0 = meta.nominal_scen_id if meta.has_nominal_scen else 0
        delta = np.zeros(num_f, dtype=np.int64)
        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            uc = instance.route_unit_cost[rs]
            c0 = int(np.dot(x_scen[s0, rs], uc))
            cw = max(int(np.dot(x_scen[int(ws), rs], uc)) for ws in top_ws)
            delta[fid] = cw - c0
        for fid in np.argsort(-delta).tolist()[: max(18, target_size // 2)]:
            selected.add(int(fid))
        ws0 = int(top_ws[0])
        p_util = port_load[ws0] / np.maximum(1.0, instance.port_manut.astype(np.float64))
        hot_p = set(int(p) for p in np.argsort(-p_util)[:6])
        port_cands = []
        for fid in range(num_f):
            if fid in selected:
                continue
            rs = instance.flow_routes[fid]
            act = rs[x_nom[rs] > 0]
            if any(
                int(instance.route_p_dep[int(r)]) in hot_p
                or int(instance.route_p_arr[int(r)]) in hot_p
                for r in act
            ):
                port_cands.append((int(instance.flow_n[fid]), fid))
        port_cands.sort(reverse=True)
        for _, fid in port_cands[: max(0, target_size - len(selected))]:
            selected.add(fid)

    elif mode == "reutil_and_carriers":
        if meta.reutil_sites:
            n_pick = min(5, len(meta.reutil_sites))
            r_weights = np.array(
                [float(instance.site_reutil[t]) for t in meta.reutil_sites], dtype=np.float64
            )
            r_weights /= r_weights.sum()
            chosen_sites = set(
                int(t)
                for t in rng.choice(meta.reutil_sites, size=n_pick, replace=False, p=r_weights)
            )
            reut_flows = [
                (int(instance.flow_n[f]), f)
                for f in range(num_f)
                if int(instance.flow_t_dep[f]) in chosen_sites
                or int(instance.flow_t_arr[f]) in chosen_sites
            ]
            reut_flows.sort(reverse=True)
            for _, fid in reut_flows[: max(20, (target_size * 2) // 3)]:
                selected.add(fid)
        ws = int(np.argmax(base_sc))
        c_ratios = [
            (float(carrier_load[ws, m]) / max(1.0, float(instance.carrier_trans[m])), m)
            for m in range(instance.num_carriers)
            if m != spot_m and np.any(carrier_load[:, m] > 0)
        ]
        c_ratios.sort(reverse=True)
        hot_m = set(focus_carriers) | {m for _, m in c_ratios[:2]}
        c_flows = [
            (int(instance.flow_n[f]) + int(flow_spot[f]), f)
            for f in range(num_f)
            if f not in selected and (flow_carriers[f] & hot_m)
        ]
        c_flows.sort(reverse=True)
        for _, fid in c_flows[: max(0, target_size - len(selected))]:
            selected.add(fid)

    else:
        ws = int(np.argmax(base_sc))
        scores = np.zeros(num_f, dtype=np.float64)
        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            ws_c = float(np.dot(x_scen[ws, rs], instance.route_unit_cost[rs]))
            scores[fid] = ws_c + 1400.0 * float(flow_spot[fid]) + 50_000.0
        scores /= scores.sum()
        picks = rng.choice(num_f, size=min(num_f, target_size), replace=False, p=scores)
        selected.update(int(f) for f in picks)

    if len(selected) < target_size:
        rem = [f for f in range(num_f) if f not in selected]
        w = np.array(
            [float(instance.flow_n[f]) + 2.0 * float(flow_spot[f]) + 50.0 for f in rem],
            dtype=np.float64,
        )
        w /= w.sum()
        need = min(len(rem), target_size - len(selected))
        for fid in rng.choice(rem, size=need, replace=False, p=w):
            selected.add(int(fid))

    return selected


def _save_cold_basin(
    manager: SolutionManager[Instance, Solution],
    instance: Instance,
    solution: Solution,
    cost: float,
    recipe_name: str,
) -> Path | None:
    """Archive un bassin alternatif valide dans ``runs/cold_basins/``."""
    try:
        COLD_BASINS_DIR.mkdir(parents=True, exist_ok=True)
        cost_int = int(round(cost))
        fname = f"{SOLVER_NAME}_{instance.name}_{cost_int}.json"
        out_path = COLD_BASINS_DIR / fname
        manager.adapter.write_solution(instance, solution, out_path)
        meta_path = COLD_BASINS_DIR / f"{SOLVER_NAME}_{instance.name}_{cost_int}.meta.json"
        active, vols = _active_carrier_signature(instance, solution.x)
        meta_path.write_text(
            json.dumps(
                {
                    "solver": SOLVER_NAME,
                    "instance": instance.name,
                    "recipe": recipe_name,
                    "cost": cost_int,
                    "active_carriers": list(active),
                    "carrier_vols": {str(k): int(v) for k, v in sorted(vols.items())},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_path
    except Exception:
        return None


def _run_descent_passes(
    instance: Instance,
    meta: _InstanceMeta,
    manager: SolutionManager[Instance, Solution],
    cur_x: dict[int, int],
    cur_y: dict[tuple[int, int], int],
    cur_cost: float,
    global_best_cost: float,
    force_open: set[int],
    force_close: set[int],
    focus_carriers: set[int],
    budget_s: float,
    deadline: float,
    n_passes: int,
    seed: int,
    rng: np.random.Generator,
    allow_unfreeze_last: bool = True,
    tag: str = "S2",
) -> tuple[dict[int, int], dict[tuple[int, int], int], float, float]:
    """Exécute ``n_passes`` passes CP-SAT LNS intensives (45–65 flux) dans un bassin."""
    modes = (
        "spot_weak_contracts",
        "worst_scen_ports",
        "reutil_and_carriers",
        "big_diversify",
    )
    pass_target_base = 42 if meta.whole_carrier_scens else 44
    t_end = min(deadline, time.perf_counter() + max(0.0, budget_s))

    for p_idx in range(n_passes):
        rem = t_end - time.perf_counter()
        if rem < 2.2:
            break
        left_passes = max(1, n_passes - p_idx)
        pass_budget = min(max(3.5, rem / left_passes), rem)

        mode = modes[p_idx % len(modes)]
        unfreeze = allow_unfreeze_last and (p_idx == n_passes - 1) and (n_passes >= 3)
        p_open = set() if unfreeze else set(force_open)
        p_close = set() if unfreeze else set(force_close)

        t_size = min(56, pass_target_base + (6 if p_idx % 2 == 1 else 0))
        free_flows = _pick_descent_flows(
            instance=instance,
            meta=meta,
            cur_x=cur_x,
            mode=mode,
            target_size=t_size,
            focus_carriers=focus_carriers,
            rng=rng,
        )
        if p_close:
            for fid in range(instance.num_flows):
                if fid in free_flows:
                    continue
                if any(
                    cur_x.get(int(r), 0) > 0 and int(instance.route_carrier[int(r)]) in p_close
                    for r in instance.flow_routes[fid]
                ):
                    free_flows.add(fid)

        # En Étape 2 : sur pannes partielles, omet y sur les 2 premières passes (3-5x plus rapide)
        # puis réactive la réutilisation différentielle creuse sur les passes de finition (<= 38 flux).
        use_reuse_pass = meta.whole_carrier_scens or (p_idx >= 2) or (mode == "reutil_and_carriers")
        eff_t_size = t_size if (meta.whole_carrier_scens or not use_reuse_pass) else min(38, t_size)
        if len(free_flows) > eff_t_size and not p_close:
            free_flows = set(sorted(free_flows)[:eff_t_size])

        t0 = time.perf_counter()
        cand_routes = _select_basin_routes(
            instance=instance,
            meta=meta,
            ref_x=cur_x,
            free_flows=free_flows,
            focus_carriers=focus_carriers,
            exclude_carriers=p_close,
            forbid_contracts=set(),
            max_total_per_flow=7 if not meta.whole_carrier_scens else 8,
            is_cold_start=False,
            rng=rng,
        )
        model, extract_fn = _build_basin_cp_model(
            instance=instance,
            meta=meta,
            base_x=cur_x,
            base_y=cur_y,
            free_flows=free_flows,
            cand_routes_map=cand_routes,
            include_reuse=use_reuse_pass,
            force_open_carriers=p_open,
            force_close_carriers=p_close,
            boost_target_vol={},
            boost_weight=0,
            z_upper_bound=int(cur_cost) + 12_000_000,
            hint_mode="full",
        )
        build_dt = time.perf_counter() - t0
        solve_t = max(1.2, pass_budget - build_dt)

        status, nx, ny, ncost, global_best_cost = _solve_cp_subproblem(
            instance=instance,
            meta=meta,
            manager=manager,
            model=model,
            extract_fn=extract_fn,
            time_limit=solve_t,
            seed=seed + 37 * (p_idx + 1),
            global_best_cost=global_best_cost,
            exact_y_on_final=True,
        )
        dt = time.perf_counter() - t0
        if nx is not None and ny is not None and ncost < cur_cost - 1e-9:
            gain = cur_cost - ncost
            cur_x, cur_y, cur_cost = nx, ny, ncost
            star = " *** RECORD ***" if cur_cost <= global_best_cost + 1e-9 else ""
            print(
                f"    [{tag} p{p_idx+1}/{n_passes} {mode}{'(free)' if unfreeze else ''}] "
                f"|F|={len(free_flows)} {status} ({dt:.1f}s) "
                f"GAIN -{gain:,.0f} -> {cur_cost:,.0f}{star}"
            )
        else:
            print(
                f"    [{tag} p{p_idx+1}/{n_passes} {mode}{'(free)' if unfreeze else ''}] "
                f"|F|={len(free_flows)} {status} ({dt:.1f}s) = {cur_cost:,.0f}"
            )

    return cur_x, cur_y, cur_cost, global_best_cost


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 180.0,
    seed: int = 42,
) -> None:
    """Explore des bassins orthogonaux par CP-SAT Multi-Basin (4 workers max) et polissage HiGHS."""
    t_start = time.perf_counter()
    deadline = t_start + max(3.0, float(time_limit))
    rng = np.random.default_rng(seed)

    meta = _analyze_instance(instance)

    # Phase 0 : chargement du record actuel (ou baseline si absent).
    best_sol, global_best_cost = manager.load_best_with_cost()
    if best_sol is None:
        baseline_solver.solve(
            instance, manager, time_limit=min(4.0, time_limit * 0.15), seed=seed
        )
        best_sol, global_best_cost = manager.load_best_with_cost()
    if best_sol is None:
        return

    base_x = dict(best_sol.x)
    base_y = dict(best_sol.y)
    base_active, _ = _active_carrier_signature(instance, base_x)
    initial_global_cost = global_best_cost

    print(
        f"[{SOLVER_NAME}] {instance.name} | init={global_best_cost:,.0f} | "
        f"actifs={list(base_active)} | budget={time_limit:.1f}s | workers={MAX_CPU_WORKERS}"
    )

    recipes = _build_basin_portfolio(instance, base_x)

    if time_limit <= 30.0:
        planned_basins = 1
        polish_reserve = 0.0
        n_descent_passes = 3
    elif time_limit <= 65.0:
        planned_basins = min(2, len(recipes))
        polish_reserve = 0.0
        n_descent_passes = 3
    elif time_limit <= 105.0:
        planned_basins = min(3, len(recipes))
        polish_reserve = min(18.0, time_limit * 0.18)
        n_descent_passes = 4
    else:
        planned_basins = min(4, len(recipes))
        polish_reserve = min(22.0, time_limit * 0.19)
        n_descent_passes = 4

    explore_deadline = deadline - polish_reserve
    basin_results: list[_BasinResult] = []
    saved_basins: list[str] = []

    for b_idx, recipe in enumerate(recipes):
        rem_explore = explore_deadline - time.perf_counter()
        if rem_explore < 5.5 or len(basin_results) >= planned_basins:
            break
        rem_slots = max(1, planned_basins - len(basin_results))
        basin_budget = rem_explore / rem_slots
        stage1_budget = max(5.5, min(16.0, basin_budget * recipe.stage1_ratio))

        latest_sol, latest_cost = manager.load_best_with_cost()
        if latest_sol is not None and latest_cost < global_best_cost - 1e-9:
            base_x = dict(latest_sol.x)
            base_y = dict(latest_sol.y)
            global_best_cost = latest_cost

        free_flows = _select_kick_free_flows(instance, base_x, recipe, rng)
        t_s1 = time.perf_counter()

        # Prépare un point d'ancrage + hint complet 100 % réalisable dès que possible !
        ref_x: dict[int, int] | None = base_x
        ref_y: dict[tuple[int, int], int] | None = base_y
        fallback_basin: tuple[dict[int, int], dict[tuple[int, int], int], float] | None = None
        s1_hint = "none"
        z_ub = int(global_best_cost * 1.22)

        if recipe.force_open:
            # Étape 1A : Mini-Opener ultra-rapide (54 flux, repair_hint=True) pour obtenir
            # en 0.3–4s un point d'entrée 100 % réalisable dans le bassin forcé ouvert !
            mini_budget = min(4.8, stage1_budget * 0.45)
            x_nom_b = np.zeros(instance.num_routes, dtype=np.int64)
            for r_id, q_id in base_x.items():
                if q_id > 0:
                    x_nom_b[int(r_id)] = int(q_id)
            scored_mini: list[tuple[int, int, int, int, int]] = []
            for fid in free_flows:
                rs = instance.flow_routes[fid]
                uses_cl = int(
                    any(
                        x_nom_b[int(r)] > 0 and int(instance.route_carrier[int(r)]) in recipe.force_close
                        for r in rs
                    )
                )
                has_fo = int(any(int(instance.route_carrier[int(r)]) in recipe.force_open for r in rs))
                r_sp = int(instance.flow_spot_route[fid])
                sp_v = int(x_nom_b[r_sp]) if r_sp >= 0 else 0
                scored_mini.append((uses_cl, has_fo, sp_v, int(instance.flow_n[fid]), fid))
            scored_mini.sort(reverse=True)
            mini_flows = {it[4] for it in scored_mini[:54]}
            for it in scored_mini:
                if it[0] == 1:
                    mini_flows.add(it[4])
            mini_routes = _select_basin_routes(
                instance=instance,
                meta=meta,
                ref_x=base_x,
                free_flows=mini_flows,
                focus_carriers=recipe.focus_carriers,
                exclude_carriers=recipe.force_close,
                forbid_contracts=recipe.forbid_contracts,
                max_total_per_flow=5,
                is_cold_start=False,
                rng=rng,
            )
            m_mini, ext_mini = _build_basin_cp_model(
                instance=instance,
                meta=meta,
                base_x=base_x,
                base_y=base_y,
                free_flows=mini_flows,
                cand_routes_map=mini_routes,
                include_reuse=meta.whole_carrier_scens,
                force_open_carriers=recipe.force_open,
                force_close_carriers=recipe.force_close,
                boost_target_vol=recipe.boost_target_vol,
                boost_weight=recipe.boost_weight,
                z_upper_bound=int(global_best_cost * 1.20),
                hint_mode="full",
            )
            st_m, mx, my, mcost, global_best_cost = _solve_cp_subproblem(
                instance=instance,
                meta=meta,
                manager=manager,
                model=m_mini,
                extract_fn=ext_mini,
                time_limit=max(1.5, mini_budget),
                seed=seed + 503 * (b_idx + 1),
                global_best_cost=global_best_cost,
                exact_y_on_final=False,
            )
            if mx is not None and my is not None and np.isfinite(mcost):
                ref_x = mx
                ref_y = my
                fallback_basin = (mx, my, mcost)
                s1_hint = "full"
                z_ub = int(mcost) + 15_000_000
                print(
                    f"  [Bassin #{b_idx+1} {recipe.name}] Mini-Opener {st_m} "
                    f"({time.perf_counter()-t_s1:.1f}s, |F|={len(mini_flows)}) -> {mcost:,.0f}"
                )
            else:
                ref_x = base_x
                ref_y = base_y
                s1_hint = "full"
                z_ub = int(global_best_cost * 1.25)
        elif recipe.force_close or recipe.forbid_contracts:
            # Réparation SPOT instantanée + Mini-Closer (52 flux, 3.8s) pour réallouer les flux fermés
            # vers des compagnies régulières dès l'entrée dans le nouveau bassin !
            rep_x = _repair_x_to_spot(
                instance, base_x, recipe.force_close, recipe.forbid_contracts
            )
            rep_y, rep_c = compute_minmax_reuse(instance, rep_x, meta, solve_mip=False)
            chk = manager.adapter.check_solution(instance, Solution(x=rep_x, y=rep_y))
            if chk.feasible:
                ref_x = rep_x
                ref_y = rep_y
                fallback_basin = (rep_x, rep_y, float(rep_c))
                s1_hint = "full"
                z_ub = int(rep_c) + 15_000_000
                # Mini-Closer 52 flux autour des flux impactés + compagnies focus.
                mini_budget = min(4.2, stage1_budget * 0.42)
                x_nom_b = np.zeros(instance.num_routes, dtype=np.int64)
                for r_id, q_id in base_x.items():
                    if q_id > 0:
                        x_nom_b[int(r_id)] = int(q_id)
                scored_mc: list[tuple[int, int, int, int]] = []
                for fid in free_flows:
                    rs = instance.flow_routes[fid]
                    touched = int(
                        any(
                            x_nom_b[int(r)] > 0
                            and (
                                int(instance.route_carrier[int(r)]) in recipe.force_close
                                or (int(instance.route_carrier[int(r)]), int(instance.route_t_dep[int(r)]))
                                in recipe.forbid_contracts
                                or (int(instance.route_carrier[int(r)]), int(instance.route_t_arr[int(r)]))
                                in recipe.forbid_contracts
                            )
                            for r in rs
                        )
                    )
                    has_foc = int(any(int(instance.route_carrier[int(r)]) in recipe.focus_carriers for r in rs))
                    scored_mc.append((touched, has_foc, int(instance.flow_n[fid]), fid))
                scored_mc.sort(reverse=True)
                mini_flows = {it[3] for it in scored_mc[:52]}
                for it in scored_mc:
                    if it[0] == 1:
                        mini_flows.add(it[3])
                mini_routes = _select_basin_routes(
                    instance=instance,
                    meta=meta,
                    ref_x=rep_x,
                    free_flows=mini_flows,
                    focus_carriers=recipe.focus_carriers,
                    exclude_carriers=recipe.force_close,
                    forbid_contracts=recipe.forbid_contracts,
                    max_total_per_flow=6,
                    is_cold_start=False,
                    rng=rng,
                )
                m_mc, ext_mc = _build_basin_cp_model(
                    instance=instance,
                    meta=meta,
                    base_x=rep_x,
                    base_y=rep_y,
                    free_flows=mini_flows,
                    cand_routes_map=mini_routes,
                    include_reuse=meta.whole_carrier_scens,
                    force_open_carriers=set(),
                    force_close_carriers=recipe.force_close,
                    boost_target_vol=recipe.boost_target_vol,
                    boost_weight=recipe.boost_weight,
                    z_upper_bound=int(rep_c) + 12_000_000,
                    hint_mode="full",
                )
                st_mc, mcx, mcy, mccost, global_best_cost = _solve_cp_subproblem(
                    instance=instance,
                    meta=meta,
                    manager=manager,
                    model=m_mc,
                    extract_fn=ext_mc,
                    time_limit=max(1.5, mini_budget),
                    seed=seed + 607 * (b_idx + 1),
                    global_best_cost=global_best_cost,
                    exact_y_on_final=False,
                )
                if mcx is not None and mcy is not None and mccost < float(rep_c):
                    ref_x = mcx
                    ref_y = mcy
                    fallback_basin = (mcx, mcy, mccost)
                    z_ub = int(mccost) + 12_000_000
                    print(
                        f"  [Bassin #{b_idx+1} {recipe.name}] Mini-Closer {st_mc} "
                        f"({time.perf_counter()-t_s1:.1f}s, |F|={len(mini_flows)}) -> {mccost:,.0f}"
                    )
        else:
            s1_hint = "full"

        max_r_s1 = 5 if (recipe.force_open or recipe.is_cold_start) else 6
        cand_routes = _select_basin_routes(
            instance=instance,
            meta=meta,
            ref_x=ref_x,
            free_flows=free_flows,
            focus_carriers=recipe.focus_carriers,
            exclude_carriers=recipe.force_close,
            forbid_contracts=recipe.forbid_contracts,
            max_total_per_flow=max_r_s1,
            is_cold_start=recipe.is_cold_start,
            rng=rng,
        )

        # En Étape 1, inclut y si whole_carrier (save_m ultra-creux) ; sinon y exact HiGHS en sortie.
        s1_include_reuse = meta.whole_carrier_scens

        t_b = time.perf_counter()
        model, extract_fn = _build_basin_cp_model(
            instance=instance,
            meta=meta,
            base_x=ref_x,
            base_y=ref_y,
            free_flows=free_flows,
            cand_routes_map=cand_routes,
            include_reuse=s1_include_reuse,
            force_open_carriers=recipe.force_open,
            force_close_carriers=recipe.force_close,
            boost_target_vol=recipe.boost_target_vol,
            boost_weight=recipe.boost_weight,
            z_upper_bound=z_ub,
            hint_mode=s1_hint,
        )
        build_dt = time.perf_counter() - t_b
        rem_s1_budget = stage1_budget - (time.perf_counter() - t_s1)
        solve_s1 = max(2.2, rem_s1_budget)

        s1_status, s1_x, s1_y, s1_cost, global_best_cost = _solve_cp_subproblem(
            instance=instance,
            meta=meta,
            manager=manager,
            model=model,
            extract_fn=extract_fn,
            time_limit=solve_s1,
            seed=seed + 1009 * (b_idx + 1),
            global_best_cost=global_best_cost,
            exact_y_on_final=True,
        )
        dt_s1 = time.perf_counter() - t_s1

        if (s1_x is None or s1_y is None or not np.isfinite(s1_cost)) and fallback_basin is not None:
            s1_x, s1_y, s1_cost = fallback_basin
            s1_status = "MINI_FALLBACK"
        elif fallback_basin is not None and fallback_basin[2] < s1_cost - 1e-9:
            s1_x, s1_y, s1_cost = fallback_basin

        if s1_x is None or s1_y is None or not np.isfinite(s1_cost):
            print(
                f"  [Bassin #{b_idx+1} {recipe.name}] Stage1 ÉCHEC ({s1_status}, {dt_s1:.1f}s, |F|={len(free_flows)})"
            )
            continue

        gap_s1 = (s1_cost - global_best_cost) / max(1.0, global_best_cost)
        act_s1, _ = _active_carrier_signature(instance, s1_x)
        print(
            f"  [Bassin #{b_idx+1} {recipe.name}] Stage1 {s1_status} ({dt_s1:.1f}s, |F|={len(free_flows)}, hint={s1_hint}) "
            f"-> {s1_cost:,.0f} ({gap_s1*100:+.2f}%) | actifs={list(act_s1)}"
        )

        # Étape 2 : descente intensive dans le nouveau bassin.
        cur_x, cur_y, cur_cost = s1_x, s1_y, s1_cost
        rem_s2 = min(explore_deadline - time.perf_counter(), max(0.0, basin_budget - dt_s1))
        if gap_s1 <= recipe.max_accept_gap and rem_s2 >= 4.0:
            desc_open = set(recipe.force_open) if recipe.keep_open_in_descent else set()
            desc_close = set(recipe.force_close) if recipe.keep_close_in_descent else set()
            # Plus de passes si le bassin démarre proche du record global.
            eff_passes = n_descent_passes if gap_s1 <= 0.045 else max(2, n_descent_passes - 1)
            cur_x, cur_y, cur_cost, global_best_cost = _run_descent_passes(
                instance=instance,
                meta=meta,
                manager=manager,
                cur_x=cur_x,
                cur_y=cur_y,
                cur_cost=cur_cost,
                global_best_cost=global_best_cost,
                force_open=desc_open,
                force_close=desc_close,
                focus_carriers=recipe.focus_carriers,
                budget_s=rem_s2,
                deadline=explore_deadline,
                n_passes=eff_passes,
                seed=seed + 2027 * (b_idx + 1),
                rng=rng,
                allow_unfreeze_last=True,
                tag=f"B{b_idx+1}",
            )
        else:
            print(
                f"    -> Stage2 ignorée (gap={gap_s1*100:+.2f}% > {recipe.max_accept_gap*100:.1f}% ou temps={rem_s2:.1f}s)"
            )

        act_f, vols_f = _active_carrier_signature(instance, cur_x)
        b_res = _BasinResult(
            recipe_name=recipe.name,
            stage1_cost=s1_cost,
            final_cost=cur_cost,
            x=cur_x,
            y=cur_y,
            active_carriers=act_f,
            carrier_vols=vols_f,
            force_open=set(recipe.force_open),
            force_close=set(recipe.force_close),
            focus_carriers=set(recipe.focus_carriers),
        )
        basin_results.append(b_res)

        l1_dist = _solution_l1_distance(instance, cur_x, base_x)
        is_distinct = (act_f != base_active) or (l1_dist >= 0.12)
        if is_distinct and cur_cost <= global_best_cost * 1.025:
            saved = _save_cold_basin(
                manager, instance, Solution(x=cur_x, y=cur_y), cur_cost, recipe.name
            )
            if saved is not None:
                saved_basins.append(str(saved))

    # Phase finale : polissage intensif sur le MEILLEUR bassin découvert durant la session.
    rem_final = deadline - time.perf_counter()
    if rem_final >= 5.0 and basin_results:
        basin_results.sort(key=lambda br: br.final_cost)
        champion = basin_results[0]
        print(
            f"  [Polish Final] Meilleur bassin='{champion.recipe_name}' "
            f"({champion.final_cost:,.0f}, reste {rem_final:.1f}s)"
        )
        px, py, pcost, global_best_cost = _run_descent_passes(
            instance=instance,
            meta=meta,
            manager=manager,
            cur_x=champion.x,
            cur_y=champion.y,
            cur_cost=champion.final_cost,
            global_best_cost=global_best_cost,
            force_open=set(),
            force_close=set(),
            focus_carriers=champion.focus_carriers,
            budget_s=rem_final - 0.5,
            deadline=deadline - 0.3,
            n_passes=max(2, int(rem_final // 5.0)),
            seed=seed + 99991,
            rng=rng,
            allow_unfreeze_last=True,
            tag="POLISH",
        )
        champion.x = px
        champion.y = py
        champion.final_cost = pcost
        champion.active_carriers, champion.carrier_vols = _active_carrier_signature(instance, px)
        l1_d = _solution_l1_distance(instance, px, base_x)
        if pcost <= global_best_cost * 1.02 and (champion.active_carriers != base_active or l1_d >= 0.12):
            saved = _save_cold_basin(
                manager,
                instance,
                Solution(x=px, y=py),
                pcost,
                f"{champion.recipe_name}_polished",
            )
            if saved is not None:
                saved_basins.append(str(saved))

    elapsed = time.perf_counter() - t_start
    LAST_STATS[instance.name] = {
        "initial_cost": initial_global_cost,
        "final_global_cost": global_best_cost,
        "elapsed": elapsed,
        "basins": [
            {
                "name": br.recipe_name,
                "stage1_cost": br.stage1_cost,
                "final_cost": br.final_cost,
                "active_carriers": list(br.active_carriers),
                "carrier_vols": br.carrier_vols,
            }
            for br in basin_results
        ],
        "saved_basins": saved_basins,
    }
    print(
        f"[{SOLVER_NAME}] Terminé {instance.name} en {elapsed:.1f}s | "
        f"record: {initial_global_cost:,.0f} -> {global_best_cost:,.0f} | "
        f"bassins explorés={len(basin_results)}, archivés={len(saved_basins)}"
    )
