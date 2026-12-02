"""Tests unitaires du vérificateur exact, des E/S et des contraintes dures KIRO 2026."""

import json
from pathlib import Path
import tempfile
import unittest
from typing import Any

from src.problem.adapter import (
    CompetitionProblemAdapter,
    Instance,
    Solution,
    build_adapter,
    list_instance_paths,
)


def _make_tiny_payload(scenarios: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Construit une instance de référence 'tiny' complète inspirée des Figures 1 à 3."""
    if scenarios is None:
        scenarios = [
            {"id": 0, "routes": []},
            {"id": 1, "routes": [0]},
            {"id": 2, "routes": [3]},
        ]
    return {
        "meta": {
            "name": "tiny",
            "alpha": 0.20,
            "units": {"volume": "TEU", "cost": "USD per TEU"},
            "sizes": {
                "ports": 4,
                "sites": 3,
                "carriers": 3,
                "flows": 2,
                "routes": 6,
                "scenarios": len(scenarios),
            },
            "description": "Instance jouet de référence pour tests unitaires exacts.",
        },
        "ports": [
            {"id": 0, "code": "P0", "name": "Port 0", "manut": 150, "loc": {"lat": 0.0, "lon": 0.0}},
            {"id": 1, "code": "P1", "name": "Port 1", "manut": 250, "loc": {"lat": 1.0, "lon": 1.0}},
            {"id": 2, "code": "P2", "name": "Port 2", "manut": 100, "loc": {"lat": 2.0, "lon": 2.0}},
            {"id": 3, "code": "SPOT", "name": "SPOT (port virtuel)", "manut": 1000, "loc": {"lat": 0.0, "lon": 0.0}},
        ],
        "sites": [
            {
                "id": 0,
                "name": "SITE_0",
                "loc": {"lat": 0.0, "lon": 0.0},
                "reutil": 50,
                "ports": [{"port": 0, "cost": 40}, {"port": 1, "cost": 70}, {"port": 3, "cost": 100}],
            },
            {
                "id": 1,
                "name": "SITE_1",
                "loc": {"lat": 1.0, "lon": 1.0},
                "reutil": 60,
                "ports": [{"port": 0, "cost": 80}, {"port": 1, "cost": 60}, {"port": 3, "cost": 100}],
            },
            {
                "id": 2,
                "name": "SITE_2",
                "loc": {"lat": 2.0, "lon": 2.0},
                "reutil": 50,
                "ports": [{"port": 2, "cost": 50}, {"port": 3, "cost": 100}],
            },
        ],
        "carriers": [
            {"id": 0, "name": "CARRIER_0", "fixed_cost": 1000, "trans": 200, "sites": 3},
            {"id": 1, "name": "CARRIER_1", "fixed_cost": 800, "trans": 150, "sites": 2},
            {"id": 2, "name": "SPOT", "fixed_cost": 0, "trans": 500, "sites": 3},
        ],
        "flows": [
            {"id": 0, "t_dep": 0, "t_arr": 1, "n": 100, "routes": [0, 1, 2, 5]},
            {"id": 1, "t_dep": 1, "t_arr": 2, "n": 80, "routes": [3, 4]},
        ],
        "routes": [
            {"id": 0, "flow": 0, "carrier": 0, "p_dep": 0, "p_arr": 1, "cost": 500},
            {"id": 1, "flow": 0, "carrier": 1, "p_dep": 0, "p_arr": 1, "cost": 600},
            {"id": 2, "flow": 0, "carrier": 2, "p_dep": 3, "p_arr": 3, "cost": 2000},
            {"id": 3, "flow": 1, "carrier": 0, "p_dep": 1, "p_arr": 2, "cost": 400},
            {"id": 4, "flow": 1, "carrier": 2, "p_dep": 3, "p_arr": 3, "cost": 2000},
            {"id": 5, "flow": 0, "carrier": 0, "p_dep": 1, "p_arr": 0, "cost": 550},
        ],
        "scenarios": scenarios,
    }


class TestProblemAdapter(unittest.TestCase):
    """Vérifie le calcul exact des coûts, l'aller-retour JSON et chaque contrainte dure."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.adapter = CompetitionProblemAdapter(self.tmp_dir)
        self.tiny_path = self.tmp_dir / "tiny.json"
        self.tiny_path.write_text(
            json.dumps(_make_tiny_payload()), encoding="utf-8"
        )
        self.tiny: Instance = self.adapter.load_instance(self.tiny_path)
        self.valid_sol = Solution(
            x={0: 60, 1: 40, 3: 70, 4: 10},
            y={(0, 3): 50},
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _load_custom_tiny(self, payload: dict[str, Any]) -> Instance:
        path = self.tmp_dir / "custom_tiny.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return self.adapter.load_instance(path)

    def test_exact_cost_and_breakdown_on_tiny_nominal_and_worst_case(self) -> None:
        """(a) Vérifie au centime près le coût nominal (avec réutilisation) et pire-cas."""
        # Scénario nominal seul -> coût exact = 140 000 USD.
        nom_inst = self._load_custom_tiny(
            _make_tiny_payload(scenarios=[{"id": 0, "routes": []}])
        )
        res_nom = self.adapter.check_solution(nom_inst, self.valid_sol)
        self.assertTrue(res_nom.feasible, res_nom.message)
        self.assertAlmostEqual(res_nom.cost, 140000.0, places=6)
        bd_nom = self.adapter.cost_breakdown(nom_inst, self.valid_sol)
        self.assertAlmostEqual(sum(bd_nom.values()), res_nom.cost, places=6)
        self.assertAlmostEqual(bd_nom["routier_plein"] - bd_nom["routier_vide"], 6000.0)
        self.assertAlmostEqual(bd_nom["contrats_fixes"], 4600.0)

        # Avec les 3 scénarios : max(140000, 151000, 269600) = 269 600 USD.
        res_all = self.adapter.check_solution(self.tiny, self.valid_sol)
        self.assertTrue(res_all.feasible, res_all.message)
        self.assertAlmostEqual(res_all.cost, 269600.0, places=6)
        bd_all = self.adapter.cost_breakdown(self.tiny, self.valid_sol)
        self.assertAlmostEqual(sum(bd_all.values()), res_all.cost, places=6)
        self.assertEqual(
            bd_all,
            {
                "maritime": 214000.0,
                "routier_plein": 26000.0,
                "routier_vide": 26000.0,
                "contrats_fixes": 3600.0,
            },
        )

    def test_real_instances_loading_and_pure_spot_exact_cost(self) -> None:
        """Vérifie le chargement de data/ et le coût analytique exact de la solution SPOT."""
        data_dir = Path("data")
        paths = list_instance_paths(data_dir)
        if not paths:
            self.skipTest("Official competition instances (data/*.json) are excluded from the public repository.")
        self.assertEqual([p.stem for p in paths], ["alliances", "reliability", "strikes"])

        real_adapter = build_adapter(data_dir)
        inst = real_adapter.load_instance(data_dir / "alliances.json")
        self.assertTrue(inst.port_manut.flags["C_CONTIGUOUS"])
        self.assertTrue(inst.route_unit_cost.flags["C_CONTIGUOUS"])

        spot_sol = Solution(
            x={int(inst.flow_spot_route[f]): int(inst.flow_n[f]) for f in range(inst.num_flows)},
            y={},
        )
        res = real_adapter.check_solution(inst, spot_sol)
        self.assertTrue(res.feasible, res.message)
        self.assertAlmostEqual(res.cost, 515357081.0, places=6)
        bd = real_adapter.cost_breakdown(inst, spot_sol)
        self.assertAlmostEqual(sum(bd.values()), res.cost, places=6)

    def test_disk_roundtrip_and_strict_json_format(self) -> None:
        """(b) Vérifie write_solution -> read_solution -> check_solution et le format JSON."""
        out_path = self.tmp_dir / "sol_tiny.json"
        sol_with_zero = Solution(
            x={0: 60, 1: 40, 2: 0, 3: 70, 4: 10},
            y={(0, 3): 50, (0, 0): 0},
        )
        self.adapter.write_solution(self.tiny, sol_with_zero, out_path)

        raw_json = json.loads(out_path.read_text(encoding="utf-8"))
        # Aucune valeur nulle ne doit figurer dans le JSON sérialisé.
        self.assertEqual([item["route"] for item in raw_json["x"]], [0, 1, 3, 4])
        self.assertEqual(len(raw_json["y"]), 1)

        reloaded = self.adapter.read_solution(self.tiny, out_path)
        res = self.adapter.check_solution(self.tiny, reloaded)
        self.assertTrue(res.feasible, res.message)
        self.assertAlmostEqual(res.cost, 269600.0, places=6)

        # Vérifie le rejet des violations de format JSON (zéro explicite, doublon, booléen, float).
        bad_payloads = [
            {"x": [{"route": 0, "n": 0}], "y": []},
            {"x": [{"route": 0, "n": 60}, {"route": 0, "n": 40}], "y": []},
            {"x": [{"route": 0, "n": True}], "y": []},
            {"x": [{"route": 0, "n": 60.0}], "y": []},
            {
                "x": [{"route": 0, "n": 60}, {"route": 1, "n": 40}, {"route": 3, "n": 70}, {"route": 4, "n": 10}],
                "y": [{"from": 0, "to": 3, "n": 10}, {"from": 0, "to": 3, "n": 10}],
            },
        ]
        for idx, bad in enumerate(bad_payloads):
            bad_path = self.tmp_dir / f"bad_{idx}.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            bad_sol = self.adapter.read_solution(self.tiny, bad_path)
            self.assertFalse(self.adapter.check_solution(self.tiny, bad_sol).feasible)

    def test_reject_negative_or_out_of_bounds_decisions(self) -> None:
        """(c.1) Rejette quantités négatives et identifiants de routes hors bornes."""
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: -10, 1: 110, 3: 70, 4: 10})
            ).feasible
        )
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 60, 1: 40, 3: 70, 4: 10}, y={(0, 3): -1})
            ).feasible
        )
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={99: 100, 3: 70, 4: 10})
            ).feasible
        )

    def test_reject_reuse_exceeding_route_flow(self) -> None:
        """(c.1 Eq.7) Rejette une réutilisation sortante ou entrante supérieure à x_r."""
        # Sortante : y_{0->3} = 61 > x_0 = 60 (reutil(t1) relevé pour isoler Eq. 7).
        payload = _make_tiny_payload()
        payload["sites"][1]["reutil"] = 500
        inst = self._load_custom_tiny(payload)
        self.assertFalse(
            self.adapter.check_solution(
                inst, Solution(x={0: 60, 1: 40, 3: 70, 4: 10}, y={(0, 3): 61})
            ).feasible
        )
        # Entrante : y_{0->3} = 71 > x_3 = 70 (avec x_0 = 80).
        self.assertFalse(
            self.adapter.check_solution(
                inst, Solution(x={0: 80, 1: 20, 3: 70, 4: 10}, y={(0, 3): 71})
            ).feasible
        )

    def test_reject_flow_cardinality_volume_and_rerouting_failures(self) -> None:
        """(c.2 & 2.c) Rejette > 2 routes par flux, somme != n_f et défaut sans secours."""
        # 3 routes actives pour le flux 0 : r0, r1, r2.
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 50, 1: 40, 2: 10, 3: 70, 4: 10})
            ).feasible
        )
        # Volume nominal incomplet sur le flux 0 (90 != 100).
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 50, 1: 40, 3: 70, 4: 10})
            ).feasible
        )
        # Route unique r0 qui échoue dans le scénario 1.
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 100, 3: 70, 4: 10})
            ).feasible
        )
        # Deux routes r0 et r1 qui échouent simultanément dans un scénario.
        payload = _make_tiny_payload(
            scenarios=[{"id": 0, "routes": []}, {"id": 1, "routes": [0, 1]}]
        )
        inst_both_fail = self._load_custom_tiny(payload)
        self.assertFalse(
            self.adapter.check_solution(inst_both_fail, self.valid_sol).feasible
        )

    def test_reject_site_reutil_and_port_manut_violations(self) -> None:
        """(c.3 & c.4) Rejette le dépassement de reutil(t) et de manut(p) (dont boucles)."""
        # reutil(t1) = 60, on tente y_{0->3} = 65 avec x_0 = 70, x_3 = 70.
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 70, 1: 30, 3: 70, 4: 10}, y={(0, 3): 65})
            ).feasible
        )
        # Port manut(p1) abaissé à 160 : en nominal p1 traite 100 (arr f0) + 70 (dep f1) = 170 > 160.
        payload_port = _make_tiny_payload()
        payload_port["ports"][1]["manut"] = 160
        inst_port = self._load_custom_tiny(payload_port)
        self.assertFalse(
            self.adapter.check_solution(inst_port, self.valid_sol).feasible
        )
        # Double comptage départ+arrivée sur port identique (SPOT p3 : 80 dep + 80 arr = 160 > 150).
        payload_spot = _make_tiny_payload()
        payload_spot["ports"][3]["manut"] = 150
        inst_spot = self._load_custom_tiny(payload_spot)
        self.assertFalse(
            self.adapter.check_solution(inst_spot, self.valid_sol).feasible
        )

    def test_reject_carrier_trans_sites_and_min_alpha_violations(self) -> None:
        """(c.5) Rejette trans(m), sites(m), seuil alpha*trans(m) et vérifie l'exemption SPOT."""
        # Dépassement de trans(m1) après reroutage dans le scénario 1 (x^1[r1] = 100 > 95).
        p_trans = _make_tiny_payload()
        p_trans["carriers"][1]["trans"] = 95
        self.assertFalse(
            self.adapter.check_solution(
                self._load_custom_tiny(p_trans), self.valid_sol
            ).feasible
        )

        # Dépassement de sites(m0) : m0 touche {t0, t1, t2} = 3 sites > sites(m0)=2.
        p_sites = _make_tiny_payload()
        p_sites["carriers"][0]["sites"] = 2
        self.assertFalse(
            self.adapter.check_solution(
                self._load_custom_tiny(p_sites), self.valid_sol
            ).feasible
        )

        # Violation du seuil minimal alpha*trans(m1) = 0.20 * 150 = 30 (ici x[r1] = 29 < 30).
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 71, 1: 29, 3: 70, 4: 10})
            ).feasible
        )

        # Violation du seuil alpha*trans(m0) UNIQUEMENT après défaillance partielle (scénario 2 : x^2[r0]=35 < 40).
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 35, 1: 65, 3: 70, 4: 10})
            ).feasible
        )

        # Marge de sécurité numérique 1e-6 : alpha*trans = 0.20000005 * 100 = 20.000005 -> rejette 20 !
        p_margin = _make_tiny_payload(scenarios=[{"id": 0, "routes": []}])
        p_margin["meta"]["alpha"] = 0.20000005
        p_margin["carriers"][1]["trans"] = 100
        self.assertFalse(
            self.adapter.check_solution(
                self._load_custom_tiny(p_margin),
                Solution(x={0: 80, 1: 20, 3: 70, 4: 10}),
            ).feasible
        )

        # SPOT est bien exempté de alpha*trans(SPOT) = 0.20 * 500 = 100 (ici SPOT transporte 10 TEU).
        self.assertTrue(self.adapter.check_solution(self.tiny, self.valid_sol).feasible)

    def test_reject_incompatible_reuse_site_or_carrier(self) -> None:
        """(c.6) Rejette y > 0 si t_arr(f1) != t_dep(f2) ou si m_{r1} != m_{r2}."""
        # Compagnies différentes : r1 (m1) -> r3 (m0) au site t1.
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 60, 1: 40, 3: 70, 4: 10}, y={(1, 3): 10})
            ).feasible
        )
        # Sites différents : r3 arrive en t2 != t_dep(f0) = t0 (même compagnie m0).
        self.assertFalse(
            self.adapter.check_solution(
                self.tiny, Solution(x={0: 60, 1: 40, 3: 70, 4: 10}, y={(3, 0): 10})
            ).feasible
        )


if __name__ == "__main__":
    unittest.main()
