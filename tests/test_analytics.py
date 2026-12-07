"""Automated tests for analytics engine and Streamlit application."""

from __future__ import annotations

import pathlib
import unittest

import pandas as pd

from analytics import (
    ScenarioInputs,
    compute_kpis,
    generate_management_insights,
    load_and_validate_csv,
    prioritize_interventions,
    simulate_scenario,
    solve_goal_seek,
    summarize_by_dimension,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestAnalyticsEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orders_bytes = (ROOT / "orders.csv").read_bytes()
        cls.df, cls.dq = load_and_validate_csv(cls.orders_bytes)

    def test_orders_cleaning_and_reconciliation(self) -> None:
        self.assertEqual(self.dq.raw_rows, 30000)
        self.assertEqual(self.dq.clean_rows, 30000)
        self.assertEqual(self.dq.standardized_cities, 529)
        self.assertNotIn("Bangalore", set(self.df["City"].unique()))
        self.assertLessEqual(self.dq.reconciliation_max_diff_inr, 0.01)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_and_validate_csv(b"")

        with self.assertRaises(ValueError):
            load_and_validate_csv(b"Order_ID,City\n")

        invalid_bytes = (ROOT / "orders_invalid.csv").read_bytes()
        with self.assertRaises(ValueError) as ctx:
            load_and_validate_csv(invalid_bytes)
        self.assertIn("Units", str(ctx.exception))

    def test_differently_named_compatible_csv(self) -> None:
        test_bytes = (ROOT / "orders_test.csv").read_bytes()
        t_df, t_dq = load_and_validate_csv(test_bytes)
        self.assertEqual(t_dq.clean_rows, 5000)
        self.assertLessEqual(t_dq.reconciliation_max_diff_inr, 0.01)

    def test_neutral_scenario_reproduces_baseline(self) -> None:
        base = compute_kpis(self.df)
        sim = simulate_scenario(self.df, ScenarioInputs())
        for key in (
            "orders",
            "billed_net_sales",
            "realized_net_sales",
            "product_cost",
            "delivery_cost",
            "return_handling_cost",
            "contribution_profit",
            "margin_realized_pct",
            "margin_billed_pct",
            "return_rate_pct",
        ):
            self.assertAlmostEqual(base[key], sim[key], places=6)

    def test_empty_slice_handling(self) -> None:
        empty_df = self.df.iloc[0:0]
        kpis = compute_kpis(empty_df)
        self.assertEqual(kpis["orders"], 0)
        self.assertEqual(kpis["contribution_profit"], 0.0)
        insights = generate_management_insights(empty_df)
        self.assertIn("No orders match", insights[0])
        self.assertTrue(summarize_by_dimension(empty_df, "Campaign").empty)

    def test_non_hardcoded_insights_on_modified_dataset(self) -> None:
        mod = self.df.head(200).copy()
        mod["City"] = "Testopia"
        mod["Campaign"] = "CustomPromo"
        mod["Category"] = "CustomCat"
        mod["Product"] = "WidgetX"
        csv_bytes = mod.to_csv(index=False).encode("utf-8")
        m_df, _ = load_and_validate_csv(csv_bytes)
        insights_text = "\n".join(generate_management_insights(m_df))
        self.assertIn("CustomCat", insights_text)
        self.assertIn("WidgetX", insights_text)
        self.assertNotIn("MegaFest", insights_text)

    def test_goal_seek_statuses(self) -> None:
        base = compute_kpis(self.df)

        # Already met
        met = solve_goal_seek(self.df, "margin", base["margin_realized_pct"] - 1.0, 5.0, 20.0, 5.0, 10.0)
        self.assertEqual(met["status"], "already_met")

        # Feasible target
        feas = solve_goal_seek(self.df, "margin", base["margin_realized_pct"] + 4.0, 10.0, 30.0, 5.0, 10.0)
        self.assertEqual(feas["status"], "feasible")
        self.assertGreaterEqual(
            feas["projected_kpis"]["margin_realized_pct"],
            base["margin_realized_pct"] + 4.0 - 1e-4,
        )

        # Proven unattainable
        unatt = solve_goal_seek(self.df, "margin", 75.0, 2.0, 5.0, 1.0, 2.0)
        self.assertEqual(unatt["status"], "proven_unattainable")

    def test_prioritize_interventions(self) -> None:
        plan = prioritize_interventions(self.df)
        self.assertEqual(len(plan), 5)
        self.assertTrue((plan["Est_Profit_Gain_INR"] >= 0).all())


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_upload_gate_renders_without_error(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception)
        info_texts = " ".join(el.value for el in at.info)
        self.assertIn("Classroom & Privacy Notice", info_texts)


if __name__ == "__main__":
    unittest.main()
