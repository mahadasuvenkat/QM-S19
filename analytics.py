"""Core analytics, validation, financial reconciliation, scenario, and goal-seeking engine."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "madras": "Chennai",
}


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of validation and cleaning steps applied in memory."""

    raw_rows: int
    clean_rows: int
    dropped_invalid_rows: int
    duplicate_order_ids: int
    standardized_cities: int
    trimmed_text_cells: int
    missing_ratings: int
    invalid_dates_dropped: int
    reconciliation_max_diff_inr: float


@dataclass(frozen=True)
class ScenarioInputs:
    """Decision levers for what-if simulation (all default to 0 / no change)."""

    discount_cap_pct: float = 100.0
    discount_reduction_pp: float = 0.0
    return_reduction_pct: float = 0.0
    unit_cost_change_pct: float = 0.0
    delivery_cost_change_pct: float = 0.0
    late_delivery_reduction_pct: float = 0.0
    volume_elasticity_per_10pp_disc: float = 0.0


def load_and_validate_csv(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Parse, validate, and clean an uploaded CSV in server memory."""
    if not file_bytes:
        raise ValueError("The uploaded file is empty. Please upload a valid CSV file with order data.")

    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse the uploaded file as a valid CSV: {exc}") from exc

    if raw_df.empty:
        raise ValueError("The uploaded CSV contains headers but no data rows.")

    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Please upload a compatible e-commerce orders CSV."
        )

    df = raw_df.copy()
    raw_rows = len(df)

    # Trim whitespace in text columns and track how many cells were cleaned.
    trimmed_cells = 0
    text_cols = [
        "Order_ID",
        "City",
        "Category",
        "Product",
        "Sales_Channel",
        "Campaign",
        "Returned",
        "Return_Reason",
    ]
    for col in text_cols:
        non_null = df[col].notna()
        original = df.loc[non_null, col].astype(str)
        stripped = original.str.strip()
        trimmed_cells += int((original != stripped).sum())
        df.loc[non_null, col] = stripped

    # Standardize known city aliases (e.g., Bangalore -> Bengaluru).
    city_lower = df["City"].fillna("").str.lower()
    mapped_city = city_lower.map(CITY_ALIASES)
    standardized_cities = int((mapped_city.notna() & (df["City"] != mapped_city)).sum())
    df["City"] = np.where(mapped_city.notna(), mapped_city, df["City"])

    # Parse dates and coerce numeric columns.
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = int(df["Order_Date"].isna().sum())

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalize Returned flag.
    ret_norm = df["Returned"].fillna("No").str.strip().str.lower()
    invalid_ret = ~ret_norm.isin(["yes", "no", "true", "false", "1", "0"])
    df["Is_Returned"] = ret_norm.isin(["yes", "true", "1"])
    df["Returned"] = np.where(df["Is_Returned"], "Yes", "No")

    # Drop rows missing critical fields required for financial calculation.
    critical_cols = [
        "Order_ID",
        "Order_Date",
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
        "Contribution_Profit_INR",
    ]
    valid_mask = (~df[critical_cols].isna().any(axis=1)) & (~invalid_ret) & (df["Units"] > 0)
    df = df.loc[valid_mask].copy()

    if df.empty:
        raise ValueError(
            "No valid order rows remain after validating dates, quantities, and financial columns."
        )

    dropped_invalid_rows = raw_rows - len(df)
    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())
    if duplicate_order_ids > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()

    # Derived financial & operational columns.
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Realized_Net_Sales_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Product_Cost_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Recomputed_Profit_INR"] = (
        df["Realized_Net_Sales_INR"]
        - df["Product_Cost_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    reconciliation_max_diff = float(
        (df["Contribution_Profit_INR"] - df["Recomputed_Profit_INR"]).abs().max()
    )

    df["Is_Late"] = df["Actual_Delivery_Hours"] > df["Promised_Delivery_Hours"]
    df["Delivery_Delay_Hours"] = np.maximum(
        0.0, df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )
    df["Return_Reason"] = np.where(
        df["Is_Returned"],
        df["Return_Reason"].fillna("Unspecified").replace("", "Unspecified"),
        "Not Returned",
    )

    missing_ratings = int(df["Customer_Rating"].isna().sum())

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        dropped_invalid_rows=dropped_invalid_rows,
        duplicate_order_ids=duplicate_order_ids,
        standardized_cities=standardized_cities,
        trimmed_text_cells=trimmed_cells,
        missing_ratings=missing_ratings,
        invalid_dates_dropped=invalid_dates,
        reconciliation_max_diff_inr=reconciliation_max_diff,
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute reconciled financial and operational KPIs for a dataframe slice."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "billed_net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_net_sales": 0.0,
            "product_cost": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_realized_pct": 0.0,
            "margin_billed_pct": 0.0,
            "avg_discount_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0,
            "late_delivery_rate_pct": 0.0,
            "on_time_delivery_rate_pct": 0.0,
            "avg_rating": np.nan,
            "rated_orders": 0,
            "avg_order_value": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    billed_net_sales = float(df["Net_Sales_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    realized_net_sales = float(df["Realized_Net_Sales_INR"].sum())
    product_cost = float(df["Product_Cost_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    contribution_profit = float(df["Contribution_Profit_INR"].sum())

    margin_realized_pct = (
        (contribution_profit / realized_net_sales * 100.0) if realized_net_sales > 0 else 0.0
    )
    margin_billed_pct = (
        (contribution_profit / billed_net_sales * 100.0) if billed_net_sales > 0 else 0.0
    )
    late_rate = float(df["Is_Late"].mean() * 100.0)
    rated_count = int(df["Customer_Rating"].notna().sum())

    return {
        "orders": int(len(df)),
        "units": int(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "billed_net_sales": billed_net_sales,
        "refunded_sales": refunded_sales,
        "realized_net_sales": realized_net_sales,
        "product_cost": product_cost,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": contribution_profit,
        "margin_realized_pct": margin_realized_pct,
        "margin_billed_pct": margin_billed_pct,
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "returned_orders": int(df["Is_Returned"].sum()),
        "late_delivery_rate_pct": late_rate,
        "on_time_delivery_rate_pct": 100.0 - late_rate,
        "avg_rating": float(df["Customer_Rating"].mean()) if rated_count > 0 else np.nan,
        "rated_orders": rated_count,
        "avg_order_value": billed_net_sales / len(df),
    }


def summarize_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by any categorical dimension."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(dimension, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Billed_Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
            Product_Cost_INR=("Product_Cost_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    grouped["Realized_Margin_Pct"] = np.where(
        grouped["Realized_Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Net_Sales_INR"] * 100.0,
        0.0,
    )
    grouped["Billed_Margin_Pct"] = np.where(
        grouped["Billed_Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Billed_Net_Sales_INR"] * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[str]:
    """Generate dynamic, data-driven managerial insights without hard-coded names or values."""
    if df.empty:
        return ["No orders match the current filter selection."]

    kpis = compute_kpis(df)
    insights: list[str] = []

    # 1. Overall profitability & return drag.
    returned_df = df.loc[df["Is_Returned"]]
    if not returned_df.empty:
        ret_loss = float(-returned_df["Contribution_Profit_INR"].sum())
        ret_sales = float(returned_df["Net_Sales_INR"].sum())
        insights.append(
            f"**Returns are a major profit drag**: {kpis['returned_orders']:,} returned orders "
            f"({kpis['return_rate_pct']:.1f}% of orders) forfeited INR {ret_sales:,.0f} in billed net sales "
            f"and generated INR {ret_loss:,.0f} in direct net losses (product cost, delivery, and return handling)."
        )

    # 2. Campaign profitability spread.
    camp_df = summarize_by_dimension(df, "Campaign")
    if len(camp_df) >= 2:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        insights.append(
            f"**Campaign performance varies sharply**: `{worst_camp['Campaign']}` contributed "
            f"INR {worst_camp['Contribution_Profit_INR']:,.0f} ({worst_camp['Realized_Margin_Pct']:.1f}% realized margin, "
            f"{worst_camp['Avg_Discount_Pct']:.1f}% avg discount, {worst_camp['Return_Rate_Pct']:.1f}% return rate), "
            f"compared with `{best_camp['Campaign']}` at INR {best_camp['Contribution_Profit_INR']:,.0f} "
            f"({best_camp['Realized_Margin_Pct']:.1f}% realized margin)."
        )

    # 3. Category & Product hotspots.
    cat_df = summarize_by_dimension(df, "Category")
    if not cat_df.empty:
        highest_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        lowest_margin_cat = cat_df.sort_values("Realized_Margin_Pct", ascending=True).iloc[0]
        insights.append(
            f"**Category divergence**: `{lowest_margin_cat['Category']}` has the lowest realized margin "
            f"({lowest_margin_cat['Realized_Margin_Pct']:.1f}%), while `{highest_ret_cat['Category']}` has the "
            f"highest return rate ({highest_ret_cat['Return_Rate_Pct']:.1f}%)."
        )

    prod_df = summarize_by_dimension(df, "Product")
    if not prod_df.empty:
        worst_prod = prod_df.iloc[0]
        best_prod = prod_df.iloc[-1]
        insights.append(
            f"**Product spread**: `{worst_prod['Product']}` is the lowest-profit product "
            f"(INR {worst_prod['Contribution_Profit_INR']:,.0f}, {worst_prod['Realized_Margin_Pct']:.1f}% margin), "
            f"whereas `{best_prod['Product']}` leads at INR {best_prod['Contribution_Profit_INR']:,.0f} "
            f"({best_prod['Realized_Margin_Pct']:.1f}% margin)."
        )

    # 4. Channel & Delivery SLA impact.
    chan_df = summarize_by_dimension(df, "Sales_Channel")
    if len(chan_df) >= 2:
        low_chan = chan_df.sort_values("Realized_Margin_Pct", ascending=True).iloc[0]
        high_chan = chan_df.sort_values("Realized_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            f"**Channel margin gap**: `{low_chan['Sales_Channel']}` earns {low_chan['Realized_Margin_Pct']:.1f}% "
            f"realized margin (avg discount {low_chan['Avg_Discount_Pct']:.1f}%), trailing "
            f"`{high_chan['Sales_Channel']}` at {high_chan['Realized_Margin_Pct']:.1f}%."
        )

    late_df = df.loc[df["Is_Late"]]
    ontime_df = df.loc[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = float(late_df["Customer_Rating"].mean())
        ontime_rat = float(ontime_df["Customer_Rating"].mean())
        insights.append(
            f"**Delivery delays coincide with lower satisfaction and higher returns**: "
            f"{kpis['late_delivery_rate_pct']:.1f}% of orders arrived late; late orders averaged "
            f"{late_rat:.2f}/5 rating and {late_ret:.1f}% returns vs {ontime_rat:.2f}/5 and {ontime_ret:.1f}% "
            f"for on-time orders (associational, not proven causal)."
        )

    return insights


def simulate_scenario(df: pd.DataFrame, inputs: ScenarioInputs) -> dict[str, Any]:
    """Simulate a what-if scenario on df, preserving exact baseline when inputs are neutral."""
    if df.empty:
        return compute_kpis(df)

    is_neutral = (
        inputs.discount_cap_pct >= 100.0
        and abs(inputs.discount_reduction_pp) < 1e-12
        and abs(inputs.return_reduction_pct) < 1e-12
        and abs(inputs.unit_cost_change_pct) < 1e-12
        and abs(inputs.delivery_cost_change_pct) < 1e-12
        and abs(inputs.late_delivery_reduction_pct) < 1e-12
        and abs(inputs.volume_elasticity_per_10pp_disc) < 1e-12
    )
    if is_neutral:
        return compute_kpis(df)

    orig_disc = df["Discount_Pct"].to_numpy(dtype=float)
    new_disc = np.minimum(orig_disc, inputs.discount_cap_pct)
    new_disc = np.clip(new_disc - inputs.discount_reduction_pp, 0.0, 100.0)

    # Preserve exact Net_Sales_INR where discount was unchanged; otherwise recompute from Gross_Sales_INR.
    disc_changed = np.abs(new_disc - orig_disc) > 1e-9
    gross_sales = df["Gross_Sales_INR"].to_numpy(dtype=float)
    orig_net_sales = df["Net_Sales_INR"].to_numpy(dtype=float)
    base_new_net = np.where(disc_changed, gross_sales * (1.0 - new_disc / 100.0), orig_net_sales)

    # Optional volume elasticity assumption when average discount drops.
    disc_drop_pp = orig_disc - new_disc
    if abs(inputs.volume_elasticity_per_10pp_disc) > 1e-12:
        vol_factor = np.maximum(
            0.1, 1.0 - (disc_drop_pp / 10.0) * (inputs.volume_elasticity_per_10pp_disc / 100.0)
        )
    else:
        vol_factor = np.ones_like(orig_disc)

    new_gross_sales = gross_sales * vol_factor
    new_billed_net = base_new_net * vol_factor

    # Return rate reduction applies proportionally to originally returned orders.
    ret_keep_frac = np.clip(1.0 - inputs.return_reduction_pct / 100.0, 0.0, 1.0)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    eff_ret_prob = np.where(is_ret, ret_keep_frac, 0.0)

    realized_net = new_billed_net * (1.0 - eff_ret_prob)
    refunded_sales = new_billed_net * eff_ret_prob

    cogs_factor = max(0.0, 1.0 + inputs.unit_cost_change_pct / 100.0)
    deliv_factor = max(0.0, 1.0 + inputs.delivery_cost_change_pct / 100.0)

    new_cogs = df["Product_Cost_INR"].to_numpy(dtype=float) * vol_factor * cogs_factor
    new_delivery = df["Delivery_Cost_INR"].to_numpy(dtype=float) * vol_factor * deliv_factor
    new_return_handling = (
        df["Return_Handling_Cost_INR"].to_numpy(dtype=float) * vol_factor * ret_keep_frac
    )

    new_profit = realized_net - new_cogs - new_delivery - new_return_handling

    total_realized = float(realized_net.sum())
    total_billed = float(new_billed_net.sum())
    total_profit = float(new_profit.sum())
    total_orders = float(vol_factor.sum())
    expected_returns = float((eff_ret_prob * vol_factor).sum())

    late_keep_frac = np.clip(1.0 - inputs.late_delivery_reduction_pct / 100.0, 0.0, 1.0)
    orig_late_rate = float(df["Is_Late"].mean() * 100.0)
    new_late_rate = orig_late_rate * late_keep_frac

    return {
        "orders": int(round(total_orders)),
        "units": int(round(float((df["Units"].to_numpy(dtype=float) * vol_factor).sum()))),
        "gross_sales": float(new_gross_sales.sum()),
        "discount_amount": float(new_gross_sales.sum() - total_billed),
        "billed_net_sales": total_billed,
        "refunded_sales": float(refunded_sales.sum()),
        "realized_net_sales": total_realized,
        "product_cost": float(new_cogs.sum()),
        "delivery_cost": float(new_delivery.sum()),
        "return_handling_cost": float(new_return_handling.sum()),
        "contribution_profit": total_profit,
        "margin_realized_pct": (total_profit / total_realized * 100.0) if total_realized > 0 else 0.0,
        "margin_billed_pct": (total_profit / total_billed * 100.0) if total_billed > 0 else 0.0,
        "avg_discount_pct": float(np.average(new_disc, weights=vol_factor)) if total_orders > 0 else 0.0,
        "return_rate_pct": (expected_returns / total_orders * 100.0) if total_orders > 0 else 0.0,
        "returned_orders": int(round(expected_returns)),
        "late_delivery_rate_pct": new_late_rate,
        "on_time_delivery_rate_pct": 100.0 - new_late_rate,
        "avg_rating": float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else np.nan,
        "rated_orders": int(df["Customer_Rating"].notna().sum()),
        "avg_order_value": (total_billed / total_orders) if total_orders > 0 else 0.0,
    }


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    max_discount_reduction_pp: float,
    max_return_reduction_pct: float,
    max_unit_cost_reduction_pct: float,
    max_delivery_cost_reduction_pct: float,
    volume_elasticity_per_10pp_disc: float = 0.0,
) -> dict[str, Any]:
    """Find a feasible intervention mix to reach target profit or realized margin.

    Distinguishes:
    - 'already_met': baseline already meets/exceeds the target.
    - 'feasible': found a balanced combination within the bounds.
    - 'proven_unattainable': even maximal bounds cannot reach the target.
    - 'not_found': upper bound exceeds target or elasticity makes response non-monotonic,
      and grid/bisection search did not locate a valid crossing.
    """
    baseline = compute_kpis(df)
    metric_key = "contribution_profit" if target_metric == "profit" else "margin_realized_pct"
    baseline_val = float(baseline[metric_key])

    if baseline_val >= target_value - 1e-6:
        return {
            "status": "already_met",
            "message": "The current baseline already meets or exceeds the specified target.",
            "recommended_inputs": ScenarioInputs(),
            "projected_kpis": baseline,
            "max_possible_kpis": baseline,
        }

    def eval_at_fraction(frac: float) -> tuple[ScenarioInputs, dict[str, Any]]:
        inp = ScenarioInputs(
            discount_reduction_pp=frac * max_discount_reduction_pp,
            return_reduction_pct=frac * max_return_reduction_pct,
            unit_cost_change_pct=-frac * max_unit_cost_reduction_pct,
            delivery_cost_change_pct=-frac * max_delivery_cost_reduction_pct,
            volume_elasticity_per_10pp_disc=volume_elasticity_per_10pp_disc,
        )
        return inp, simulate_scenario(df, inp)

    max_inp, max_kpis = eval_at_fraction(1.0)
    max_val = float(max_kpis[metric_key])

    # When volume elasticity is 0, profit and margin are monotonically non-decreasing
    # in all four reduction levers; thus max_val < target proves unattainability.
    if max_val < target_value - 1e-6:
        if abs(volume_elasticity_per_10pp_disc) < 1e-12:
            return {
                "status": "proven_unattainable",
                "message": (
                    f"Target is proven unattainable within the selected limits: even applying the "
                    f"maximum allowed reductions yields {max_val:,.2f} vs target {target_value:,.2f}."
                ),
                "recommended_inputs": max_inp,
                "projected_kpis": max_kpis,
                "max_possible_kpis": max_kpis,
            }
        # With non-zero elasticity, check a coarse grid along frac in [0, 1].
        best_frac = 1.0
        best_val = max_val
        best_inp = max_inp
        best_kpis = max_kpis
        for frac in np.linspace(0.0, 1.0, 21):
            c_inp, c_kpis = eval_at_fraction(float(frac))
            c_val = float(c_kpis[metric_key])
            if c_val >= target_value - 1e-6:
                return {
                    "status": "feasible",
                    "message": "Found a feasible combination of interventions within the specified limits.",
                    "recommended_inputs": c_inp,
                    "projected_kpis": c_kpis,
                    "max_possible_kpis": max_kpis,
                }
            if c_val > best_val:
                best_val = c_val
                best_frac = float(frac)
                best_inp = c_inp
                best_kpis = c_kpis
        return {
            "status": "not_found",
            "message": (
                f"Search did not find a solution reaching {target_value:,.2f} under the assumed "
                f"volume elasticity (best found: {best_val:,.2f} at {best_frac * 100:.0f}% of limits)."
            ),
            "recommended_inputs": best_inp,
            "projected_kpis": best_kpis,
            "max_possible_kpis": max_kpis,
        }

    # Bisection on frac in [0, 1] to find the minimal proportional effort.
    lo, hi = 0.0, 1.0
    best_inp, best_kpis = max_inp, max_kpis
    for _ in range(30):
        mid = (lo + hi) / 2.0
        m_inp, m_kpis = eval_at_fraction(mid)
        if float(m_kpis[metric_key]) >= target_value:
            best_inp, best_kpis = m_inp, m_kpis
            hi = mid
        else:
            lo = mid

    return {
        "status": "feasible",
        "message": "Found a feasible, minimal-effort combination of interventions within the specified limits.",
        "recommended_inputs": best_inp,
        "projected_kpis": best_kpis,
        "max_possible_kpis": max_kpis,
    }


def prioritize_interventions(df: pd.DataFrame) -> pd.DataFrame:
    """Rank concrete management interventions by estimated profit impact on the active data."""
    if df.empty:
        return pd.DataFrame()

    baseline = compute_kpis(df)
    base_profit = baseline["contribution_profit"]

    candidates = [
        (
            "Cap maximum discount at 25%",
            "Pricing & Promotions",
            "Medium (Pricing policy)",
            ScenarioInputs(discount_cap_pct=25.0),
        ),
        (
            "Reduce return rate by 25% (sizing, quality & packaging)",
            "Returns & Quality",
            "Medium-High (Operations)",
            ScenarioInputs(return_reduction_pct=25.0),
        ),
        (
            "Reduce average discount by 5 percentage points",
            "Pricing & Promotions",
            "Low-Medium (Promo guardrails)",
            ScenarioInputs(discount_reduction_pp=5.0),
        ),
        (
            "Negotiate 5% lower unit product cost (COGS)",
            "Sourcing & Procurement",
            "High (Supplier renegotiation)",
            ScenarioInputs(unit_cost_change_pct=-5.0),
        ),
        (
            "Reduce delivery cost per order by 10%",
            "Logistics",
            "Medium (Carrier optimization)",
            ScenarioInputs(delivery_cost_change_pct=-10.0),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, lever_area, effort, sim_in in candidates:
        sim = simulate_scenario(df, sim_in)
        delta_profit = sim["contribution_profit"] - base_profit
        rows.append(
            {
                "Intervention": name,
                "Area": lever_area,
                "Estimated_Effort": effort,
                "Est_Profit_Gain_INR": delta_profit,
                "New_Profit_INR": sim["contribution_profit"],
                "New_Realized_Margin_Pct": sim["margin_realized_pct"],
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("Est_Profit_Gain_INR", ascending=False)
        .reset_index(drop=True)
    )
