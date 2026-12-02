"""Adaptateur métier du sujet KIRO 2026 : Arbitrage des routes maritimes de conteneurs.

Définit ``Instance``, ``Solution`` et ``CompetitionProblemAdapter`` avec tableaux NumPy
contigus précalculés, vérificateur exact multi-scénarios et décomposition des coûts.
"""

from dataclasses import dataclass, field
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.core.interface import CheckResult, ProblemAdapter

# Marge de sécurité numérique interne 10x plus stricte que la tolérance plateforme (1e-5).
PLATFORM_TOL: float = 1e-5
INTERNAL_TOL: float = 1e-6


def _is_strict_int(value: Any) -> bool:
    """Vérifie qu'une valeur JSON est un entier strict (exclut bool et float)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_mem_int(value: Any) -> bool:
    """Vérifie qu'une valeur en mémoire est un entier Python ou NumPy (exclut bool)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass
class Instance:
    """Instance précalculée avec tableaux NumPy contigus pour évaluation rapide."""

    name: str
    path: Path
    alpha: float
    num_ports: int
    num_sites: int
    num_carriers: int
    num_flows: int
    num_routes: int
    num_scenarios: int
    spot_carrier_id: int
    spot_port_id: int

    # Capacités et coûts des entités (tableaux contigus int64 / float64)
    port_manut: np.ndarray
    site_reutil: np.ndarray
    truck_cost: np.ndarray
    carrier_fixed_cost: np.ndarray
    carrier_trans: np.ndarray
    carrier_max_sites: np.ndarray
    carrier_min_trans: np.ndarray
    carrier_min_trans_int: np.ndarray

    # Flux (shape = num_flows)
    flow_t_dep: np.ndarray
    flow_t_arr: np.ndarray
    flow_n: np.ndarray
    flow_spot_route: np.ndarray
    flow_route_offsets: np.ndarray
    flow_route_indices: np.ndarray
    flow_routes: tuple[np.ndarray, ...]

    # Routes maritimes (shape = num_routes)
    route_flow: np.ndarray
    route_carrier: np.ndarray
    route_p_dep: np.ndarray
    route_p_arr: np.ndarray
    route_t_dep: np.ndarray
    route_t_arr: np.ndarray
    route_sea_cost: np.ndarray
    route_truck_dep_cost: np.ndarray
    route_truck_arr_cost: np.ndarray
    route_unit_cost: np.ndarray

    # Matrice d'indisponibilité par scénario : True si la route r échoue dans s (S, R)
    scenario_disabled: np.ndarray
    data: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class Solution:
    """Solution candidate : affectations aux routes ``x`` et réutilisations ``y``."""

    x: dict[int, int] = field(default_factory=dict)
    y: dict[tuple[int, int], int] = field(default_factory=dict)
    format_error: str | None = None


class CompetitionProblemAdapter(ProblemAdapter[Instance, Solution]):
    """Adaptateur concret implémentant les E/S JSON et le vérificateur exact KIRO 2026."""

    solution_extension: str = ".json"

    def __init__(self, data_dir: Path) -> None:
        """Initialise l'adaptateur avec le dossier des instances."""
        self.data_dir = Path(data_dir)

    def load_instance(self, instance_path: Path) -> Instance:
        """Charge un fichier JSON d'instance et précalcule tous les tableaux NumPy."""
        path = Path(instance_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        meta = raw["meta"]
        alpha_str = str(meta["alpha"])
        alpha = float(meta["alpha"])
        alpha_dec = Decimal(alpha_str)

        ports = raw["ports"]
        sites = raw["sites"]
        carriers = raw["carriers"]
        flows = raw["flows"]
        routes = raw["routes"]
        scenarios = raw["scenarios"]

        num_ports, num_sites = len(ports), len(sites)
        num_carriers, num_flows = len(carriers), len(flows)
        num_routes, num_scenarios = len(routes), len(scenarios)

        spot_carrier_id = next(
            (c["id"] for c in carriers if c.get("name") == "SPOT"), -1
        )
        spot_port_id = next(
            (p["id"] for p in ports if p.get("code") == "SPOT"), -1
        )

        port_manut = np.ascontiguousarray(
            [p["manut"] for p in ports], dtype=np.int64
        )
        site_reutil = np.ascontiguousarray(
            [s["reutil"] for s in sites], dtype=np.int64
        )

        truck_cost = np.full((num_sites, num_ports), -1, dtype=np.int64)
        for s in sites:
            sid = s["id"]
            for entry in s["ports"]:
                truck_cost[sid, entry["port"]] = entry["cost"]

        carrier_fixed_cost = np.ascontiguousarray(
            [c["fixed_cost"] for c in carriers], dtype=np.int64
        )
        carrier_trans = np.ascontiguousarray(
            [c["trans"] for c in carriers], dtype=np.int64
        )
        carrier_max_sites = np.ascontiguousarray(
            [c["sites"] for c in carriers], dtype=np.int64
        )

        min_trans_f = np.zeros(num_carriers, dtype=np.float64)
        min_trans_i = np.zeros(num_carriers, dtype=np.int64)
        for c in carriers:
            cid = c["id"]
            if cid != spot_carrier_id:
                exact_prod = alpha_dec * Decimal(int(c["trans"]))
                min_trans_f[cid] = float(exact_prod)
                # Borne entière exacte combinée à une garde flottante 1e-6 plus stricte que 1e-5.
                min_trans_i[cid] = max(
                    int(math.ceil(exact_prod)),
                    int(math.ceil(min_trans_f[cid] - INTERNAL_TOL)),
                )

        flow_t_dep = np.ascontiguousarray([f["t_dep"] for f in flows], dtype=np.int64)
        flow_t_arr = np.ascontiguousarray([f["t_arr"] for f in flows], dtype=np.int64)
        flow_n = np.ascontiguousarray([f["n"] for f in flows], dtype=np.int64)

        route_flow = np.ascontiguousarray([r["flow"] for r in routes], dtype=np.int64)
        route_carrier = np.ascontiguousarray(
            [r["carrier"] for r in routes], dtype=np.int64
        )
        route_p_dep = np.ascontiguousarray([r["p_dep"] for r in routes], dtype=np.int64)
        route_p_arr = np.ascontiguousarray([r["p_arr"] for r in routes], dtype=np.int64)
        route_sea_cost = np.ascontiguousarray(
            [r["cost"] for r in routes], dtype=np.int64
        )

        route_t_dep = np.ascontiguousarray(flow_t_dep[route_flow], dtype=np.int64)
        route_t_arr = np.ascontiguousarray(flow_t_arr[route_flow], dtype=np.int64)
        route_truck_dep_cost = np.ascontiguousarray(
            truck_cost[route_t_dep, route_p_dep], dtype=np.int64
        )
        route_truck_arr_cost = np.ascontiguousarray(
            truck_cost[route_t_arr, route_p_arr], dtype=np.int64
        )
        route_unit_cost = np.ascontiguousarray(
            2 * route_truck_dep_cost + route_sea_cost + 2 * route_truck_arr_cost,
            dtype=np.int64,
        )

        offsets = np.zeros(num_flows + 1, dtype=np.int64)
        flat_routes: list[int] = []
        flow_routes_list: list[np.ndarray] = []
        flow_spot_route = np.full(num_flows, -1, dtype=np.int64)
        for f in flows:
            fid = f["id"]
            r_list = f["routes"]
            arr = np.ascontiguousarray(r_list, dtype=np.int64)
            flow_routes_list.append(arr)
            flat_routes.extend(r_list)
            offsets[fid + 1] = len(flat_routes)
            for rid in r_list:
                if route_carrier[rid] == spot_carrier_id:
                    flow_spot_route[fid] = rid

        flow_route_indices = np.ascontiguousarray(flat_routes, dtype=np.int64)

        scenario_disabled = np.zeros((num_scenarios, num_routes), dtype=np.bool_)
        for sc in scenarios:
            sid = sc["id"]
            if sc["routes"]:
                scenario_disabled[sid, sc["routes"]] = True

        return Instance(
            name=str(meta.get("name", path.stem)),
            path=path,
            alpha=alpha,
            num_ports=num_ports,
            num_sites=num_sites,
            num_carriers=num_carriers,
            num_flows=num_flows,
            num_routes=num_routes,
            num_scenarios=num_scenarios,
            spot_carrier_id=spot_carrier_id,
            spot_port_id=spot_port_id,
            port_manut=port_manut,
            site_reutil=site_reutil,
            truck_cost=truck_cost,
            carrier_fixed_cost=carrier_fixed_cost,
            carrier_trans=carrier_trans,
            carrier_max_sites=carrier_max_sites,
            carrier_min_trans=min_trans_f,
            carrier_min_trans_int=min_trans_i,
            flow_t_dep=flow_t_dep,
            flow_t_arr=flow_t_arr,
            flow_n=flow_n,
            flow_spot_route=flow_spot_route,
            flow_route_offsets=offsets,
            flow_route_indices=flow_route_indices,
            flow_routes=tuple(flow_routes_list),
            route_flow=route_flow,
            route_carrier=route_carrier,
            route_p_dep=route_p_dep,
            route_p_arr=route_p_arr,
            route_t_dep=route_t_dep,
            route_t_arr=route_t_arr,
            route_sea_cost=route_sea_cost,
            route_truck_dep_cost=route_truck_dep_cost,
            route_truck_arr_cost=route_truck_arr_cost,
            route_unit_cost=route_unit_cost,
            scenario_disabled=scenario_disabled,
            data=raw,
        )

    def write_solution(
        self, instance: Instance, solution: Solution, output_path: Path
    ) -> None:
        """Sérialise la solution en JSON sans valeurs nulles ni doublons."""
        if solution.format_error is not None:
            raise ValueError(solution.format_error)

        x_items = []
        for route_id, qty in sorted(solution.x.items()):
            if not _is_mem_int(route_id) or not _is_mem_int(qty):
                raise TypeError("Les identifiants et quantités x doivent être entiers.")
            if qty == 0:
                continue
            x_items.append({"route": int(route_id), "n": int(qty)})

        y_items = []
        for (r_from, r_to), qty in sorted(solution.y.items()):
            if (
                not _is_mem_int(r_from)
                or not _is_mem_int(r_to)
                or not _is_mem_int(qty)
            ):
                raise TypeError("Les identifiants et quantités y doivent être entiers.")
            if qty == 0:
                continue
            y_items.append({"from": int(r_from), "to": int(r_to), "n": int(qty)})

        payload = {"x": x_items, "y": y_items}
        Path(output_path).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def read_solution(self, instance: Instance, solution_path: Path) -> Solution:
        """Relit un fichier JSON de solution en contrôlant strictement son format."""
        try:
            raw = json.loads(Path(solution_path).read_text(encoding="utf-8"))
        except Exception as exc:
            return Solution(format_error=f"JSON invalide : {exc}")

        if not isinstance(raw, dict) or set(raw.keys()) != {"x", "y"}:
            return Solution(format_error="La racine JSON doit contenir exactement 'x' et 'y'.")
        if not isinstance(raw["x"], list) or not isinstance(raw["y"], list):
            return Solution(format_error="'x' et 'y' doivent être des listes JSON.")

        x_map: dict[int, int] = {}
        for item in raw["x"]:
            if not isinstance(item, dict) or set(item.keys()) != {"route", "n"}:
                return Solution(format_error="Entrée 'x' mal formée.")
            r_id, qty = item["route"], item["n"]
            if not _is_strict_int(r_id) or not _is_strict_int(qty):
                return Solution(format_error="Types non entiers stricts dans 'x'.")
            if qty <= 0:
                return Solution(format_error=f"Quantité x non strictement positive : {qty}.")
            if r_id in x_map:
                return Solution(format_error=f"Route {r_id} dupliquée dans 'x'.")
            x_map[r_id] = qty

        y_map: dict[tuple[int, int], int] = {}
        for item in raw["y"]:
            if not isinstance(item, dict) or set(item.keys()) != {"from", "to", "n"}:
                return Solution(format_error="Entrée 'y' mal formée.")
            r1, r2, qty = item["from"], item["to"], item["n"]
            if not (_is_strict_int(r1) and _is_strict_int(r2) and _is_strict_int(qty)):
                return Solution(format_error="Types non entiers stricts dans 'y'.")
            if qty <= 0:
                return Solution(format_error=f"Quantité y non strictement positive : {qty}.")
            pair = (r1, r2)
            if pair in y_map:
                return Solution(format_error=f"Couple {pair} dupliqué dans 'y'.")
            y_map[pair] = qty

        return Solution(x=x_map, y=y_map)

    def _evaluate(
        self, instance: Instance, solution: Solution
    ) -> tuple[CheckResult, dict[str, float]]:
        """Vérifie toutes les contraintes sur chaque scénario et calcule le coût détaillé."""
        if solution.format_error is not None:
            return CheckResult(False, float("inf"), solution.format_error), {}

        num_r = instance.num_routes
        x_nom = np.zeros(num_r, dtype=np.int64)
        for r_id, qty in solution.x.items():
            if not _is_mem_int(r_id) or not _is_mem_int(qty):
                return CheckResult(False, float("inf"), "Type non entier dans x."), {}
            if r_id < 0 or r_id >= num_r:
                return CheckResult(False, float("inf"), f"Route hors bornes : {r_id}."), {}
            if qty < 0:
                return CheckResult(False, float("inf"), f"Quantité x négative : {qty}."), {}
            x_nom[int(r_id)] = int(qty)

        y_r1_list: list[int] = []
        y_r2_list: list[int] = []
        y_val_list: list[int] = []
        for pair, qty in solution.y.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                return CheckResult(False, float("inf"), "Clé y invalide."), {}
            r1, r2 = pair
            if not (_is_mem_int(r1) and _is_mem_int(r2) and _is_mem_int(qty)):
                return CheckResult(False, float("inf"), "Type non entier dans y."), {}
            if r1 < 0 or r1 >= num_r or r2 < 0 or r2 >= num_r:
                return CheckResult(False, float("inf"), f"Route hors bornes dans y : {pair}."), {}
            if qty < 0:
                return CheckResult(False, float("inf"), f"Quantité y négative : {qty}."), {}
            if qty == 0:
                continue
            # Contrainte 6 : compatibilité site terrestre et compagnie maritime.
            if instance.route_t_arr[r1] != instance.route_t_dep[r2]:
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Réutilisation ({r1}->{r2}) : sites incompatibles.",
                    ),
                    {},
                )
            if instance.route_carrier[r1] != instance.route_carrier[r2]:
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Réutilisation ({r1}->{r2}) : compagnies différentes.",
                    ),
                    {},
                )
            y_r1_list.append(int(r1))
            y_r2_list.append(int(r2))
            y_val_list.append(int(qty))

        # Contrainte 2 (a priori) : <= 2 routes par flux et volume nominal exact.
        num_f = instance.num_flows
        f_r1 = np.zeros(num_f, dtype=np.int64)
        f_r2 = np.zeros(num_f, dtype=np.int64)
        f_x1 = np.zeros(num_f, dtype=np.int64)
        f_x2 = np.zeros(num_f, dtype=np.int64)

        for fid in range(num_f):
            rs = instance.flow_routes[fid]
            xs = x_nom[rs]
            pos_idx = np.flatnonzero(xs > 0)
            if pos_idx.size > 2:
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Flux {fid} utilise {pos_idx.size} > 2 routes.",
                    ),
                    {},
                )
            if int(xs.sum()) != int(instance.flow_n[fid]):
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Flux {fid} : somme x = {int(xs.sum())} != {int(instance.flow_n[fid])}.",
                    ),
                    {},
                )
            if pos_idx.size >= 1:
                f_r1[fid] = rs[pos_idx[0]]
                f_x1[fid] = xs[pos_idx[0]]
                f_r2[fid] = f_r1[fid]
            if pos_idx.size == 2:
                f_r2[fid] = rs[pos_idx[1]]
                f_x2[fid] = xs[pos_idx[1]]

        # Reroutage automatique sur tous les scénarios (Section 2.c).
        num_s = instance.num_scenarios
        fail1 = instance.scenario_disabled[:, f_r1]
        fail2 = instance.scenario_disabled[:, f_r2]
        single_route = (f_x1 > 0) & (f_x2 == 0)
        two_routes = (f_x1 > 0) & (f_x2 > 0)

        bad_single = fail1 & single_route[None, :]
        if np.any(bad_single):
            sc_i, fl_i = np.argwhere(bad_single)[0]
            return (
                CheckResult(
                    False,
                    float("inf"),
                    f"Scénario {int(sc_i)} : l'unique route du flux {int(fl_i)} fait défaut.",
                ),
                {},
            )

        bad_pair = fail1 & fail2 & two_routes[None, :]
        if np.any(bad_pair):
            sc_i, fl_i = np.argwhere(bad_pair)[0]
            return (
                CheckResult(
                    False,
                    float("inf"),
                    f"Scénario {int(sc_i)} : les deux routes du flux {int(fl_i)} font défaut.",
                ),
                {},
            )

        n_mat = np.broadcast_to(instance.flow_n[None, :], (num_s, num_f))
        xs_1 = np.where(
            two_routes[None, :],
            np.where(fail1, 0, np.where(fail2, n_mat, f_x1[None, :])),
            f_x1[None, :],
        )
        xs_2 = np.where(
            two_routes[None, :],
            np.where(fail2, 0, np.where(fail1, n_mat, f_x2[None, :])),
            0,
        )

        x_scen = np.zeros((num_s, num_r), dtype=np.int64)
        mask1 = f_x1 > 0
        mask2 = f_x2 > 0
        x_scen[:, f_r1[mask1]] = xs_1[:, mask1]
        x_scen[:, f_r2[mask2]] = xs_2[:, mask2]

        has_y = len(y_val_list) > 0
        if has_y:
            y_r1 = np.asarray(y_r1_list, dtype=np.int64)
            y_r2 = np.asarray(y_r2_list, dtype=np.int64)
            y_val = np.asarray(y_val_list, dtype=np.int64)
            y_site = instance.route_t_arr[y_r1]
            y_unit_save = (
                instance.route_truck_arr_cost[y_r1] + instance.route_truck_dep_cost[y_r2]
            )
            y_alive = (~instance.scenario_disabled[:, y_r1]) & (
                ~instance.scenario_disabled[:, y_r2]
            )
            y_scen = np.where(y_alive, y_val[None, :], 0)

        act_r = np.flatnonzero(x_nom > 0)
        act_carrier = instance.route_carrier[act_r]
        act_p_dep = instance.route_p_dep[act_r]
        act_p_arr = instance.route_p_arr[act_r]
        act_t_dep = instance.route_t_dep[act_r]
        act_t_arr = instance.route_t_arr[act_r]
        act_sea = instance.route_sea_cost[act_r]
        act_truck_one_way = (
            instance.route_truck_dep_cost[act_r] + instance.route_truck_arr_cost[act_r]
        )

        worst_cost = -1
        worst_breakdown: dict[str, float] = {}

        for sc in range(num_s):
            xs_full = x_scen[sc]
            if has_y:
                ys = y_scen[sc]
                # Contrainte 1 (Éq. 7) : cohérence des réutilisations avec x^s.
                y_out = np.bincount(y_r1, weights=ys, minlength=num_r)
                if np.any(y_out > xs_full):
                    bad_r = int(np.flatnonzero(y_out > xs_full)[0])
                    return (
                        CheckResult(
                            False,
                            float("inf"),
                            f"Scénario {sc} : réutilisation sortante > x sur route {bad_r}.",
                        ),
                        {},
                    )
                y_in = np.bincount(y_r2, weights=ys, minlength=num_r)
                if np.any(y_in > xs_full):
                    bad_r = int(np.flatnonzero(y_in > xs_full)[0])
                    return (
                        CheckResult(
                            False,
                            float("inf"),
                            f"Scénario {sc} : réutilisation entrante > x sur route {bad_r}.",
                        ),
                        {},
                    )
                # Contrainte 3 (Éq. 8) : capacité de réutilisation des sites terrestres.
                site_load = np.bincount(y_site, weights=ys, minlength=instance.num_sites)
                if np.any(site_load > instance.site_reutil):
                    bad_t = int(np.flatnonzero(site_load > instance.site_reutil)[0])
                    return (
                        CheckResult(
                            False,
                            float("inf"),
                            f"Scénario {sc} : capacité reutil dépassée au site {bad_t}.",
                        ),
                        {},
                    )
                reuse_saving = int(np.dot(ys, y_unit_save))
            else:
                reuse_saving = 0

            xs_act = xs_full[act_r]

            # Contrainte 4 (Éq. 9) : capacité de manutention des ports (départs + arrivées).
            port_load = np.bincount(
                act_p_dep, weights=xs_act, minlength=instance.num_ports
            ) + np.bincount(
                act_p_arr, weights=xs_act, minlength=instance.num_ports
            )
            if np.any(port_load > instance.port_manut):
                bad_p = int(np.flatnonzero(port_load > instance.port_manut)[0])
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Scénario {sc} : capacité manut dépassée au port {bad_p}.",
                    ),
                    {},
                )

            # Contrainte 5 : capacités max, seuil min alpha*trans(m) et nombre max de sites.
            carrier_load = np.bincount(
                act_carrier, weights=xs_act, minlength=instance.num_carriers
            )
            if np.any(carrier_load > instance.carrier_trans):
                bad_m = int(np.flatnonzero(carrier_load > instance.carrier_trans)[0])
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Scénario {sc} : capacité trans dépassée pour compagnie {bad_m}.",
                    ),
                    {},
                )

            under_min = (carrier_load > 0) & (
                carrier_load < instance.carrier_min_trans_int
            )
            if np.any(under_min):
                bad_m = int(np.flatnonzero(under_min)[0])
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Scénario {sc} : volume compagnie {bad_m} sous le seuil alpha*trans.",
                    ),
                    {},
                )

            pos = xs_act > 0
            e_mt = np.zeros((instance.num_carriers, instance.num_sites), dtype=np.int8)
            e_mt[act_carrier[pos], act_t_dep[pos]] = 1
            e_mt[act_carrier[pos], act_t_arr[pos]] = 1
            sites_used = e_mt.sum(axis=1)
            if np.any(sites_used > instance.carrier_max_sites):
                bad_m = int(np.flatnonzero(sites_used > instance.carrier_max_sites)[0])
                return (
                    CheckResult(
                        False,
                        float("inf"),
                        f"Scénario {sc} : nombre max de sites dépassé pour compagnie {bad_m}.",
                    ),
                    {},
                )

            sea_cost = int(np.dot(xs_act, act_sea))
            truck_loaded = int(np.dot(xs_act, act_truck_one_way))
            truck_empty_net = truck_loaded - reuse_saving
            fixed_contracts = int(np.dot(sites_used, instance.carrier_fixed_cost))
            total_sc = sea_cost + truck_loaded + truck_empty_net + fixed_contracts

            if total_sc > worst_cost:
                worst_cost = total_sc
                worst_breakdown = {
                    "maritime": float(sea_cost),
                    "routier_plein": float(truck_loaded),
                    "routier_vide": float(truck_empty_net),
                    "contrats_fixes": float(fixed_contracts),
                }

        return CheckResult(True, float(worst_cost)), worst_breakdown

    def check_solution(self, instance: Instance, solution: Solution) -> CheckResult:
        """Vérifie toutes les contraintes et renvoie le coût pire-cas sur les scénarios."""
        result, _ = self._evaluate(instance, solution)
        return result

    def cost_breakdown(
        self, instance: Instance, solution: Solution
    ) -> dict[str, float]:
        """Décompose le coût du scénario pire-cas en 4 composantes additives exactes."""
        result, breakdown = self._evaluate(instance, solution)
        if not result.feasible:
            return {"total": float("inf")}
        return breakdown


def build_adapter(data_dir: Path) -> CompetitionProblemAdapter:
    """Fabrique appelée par les scripts CLI du dépôt."""
    return CompetitionProblemAdapter(data_dir=data_dir)


def list_instance_paths(data_dir: Path) -> list[Path]:
    """Renvoie la liste triée des fichiers d'instances JSON présents dans ``data_dir``."""
    data_path = Path(data_dir)
    if not data_path.exists():
        return []
    return sorted(
        path
        for path in data_path.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".json"
        and not path.name.startswith(".")
    )
