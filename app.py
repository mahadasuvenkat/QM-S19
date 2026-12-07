"""Interactive E-Commerce Profitability Decision-Support Application."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    ScenarioInputs,
    compute_kpis,
    generate_management_insights,
    load_and_validate_csv,
    prioritize_interventions,
    simulate_scenario,
    solve_goal_seek,
    summarize_by_dimension,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_upload_state() -> None:
    """Clear all session-specific uploaded data and derived filter state."""
    for key in list(st.session_state.keys()):
        if key.startswith("data_") or key.startswith("filter_"):
            del st.session_state[key]


def _format_inr(val: float) -> str:
    return f"₹{val:,.0f}"


def _build_waterfall(kpis: dict[str, Any], title: str) -> go.Figure:
    """Create a financial reconciliation waterfall from Gross Sales to Contribution Profit."""
    labels = [
        "Gross Sales",
        "Discounts",
        "Billed Net Sales",
        "Refunds (Returns)",
        "Realized Net Sales",
        "Product Cost (COGS)",
        "Delivery Cost",
        "Return Handling",
        "Contribution Profit",
    ]
    measures = [
        "absolute",
        "relative",
        "total",
        "relative",
        "total",
        "relative",
        "relative",
        "relative",
        "total",
    ]
    values = [
        kpis["gross_sales"],
        -kpis["discount_amount"],
        0.0,
        -kpis["refunded_sales"],
        0.0,
        -kpis["product_cost"],
        -kpis["delivery_cost"],
        -kpis["return_handling_cost"],
        0.0,
    ]
    text = [
        _format_inr(kpis["gross_sales"]),
        _format_inr(-kpis["discount_amount"]),
        _format_inr(kpis["billed_net_sales"]),
        _format_inr(-kpis["refunded_sales"]),
        _format_inr(kpis["realized_net_sales"]),
        _format_inr(-kpis["product_cost"]),
        _format_inr(-kpis["delivery_cost"]),
        _format_inr(-kpis["return_handling_cost"]),
        _format_inr(kpis["contribution_profit"]),
    ]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=text,
            textposition="outside",
            connector={"line": {"color": "rgba(120,120,120,0.4)"}},
            increasing={"marker": {"color": "#2E7D32"}},
            decreasing={"marker": {"color": "#C62828"}},
            totals={"marker": {"color": "#1565C0"}},
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Amount (INR)",
        height=430,
        margin=dict(t=55, b=35, l=20, r=20),
        showlegend=False,
    )
    return fig


def _render_upload_gate() -> None:
    """Display privacy notice and clear upload instructions when no file is loaded."""
    st.title("📊 E-Commerce Profitability Decision Support")
    st.info(
        "**Classroom & Privacy Notice:** This is a public classroom decision-support application. "
        "Please do **not** upload confidential, proprietary, or personal customer data. "
        "Uploaded files are processed strictly in server memory for your current session only and are "
        "not saved to disk, shared across sessions, or sent to external services."
    )
    st.markdown(
        """
        ### Getting Started
        Upload an e-commerce orders CSV file using the **Upload Orders CSV** control in the sidebar
        (any compatible filename is accepted).

        **Required Columns:**
        """
    )
    st.code(", ".join(REQUIRED_COLUMNS), language="text")


def _render_sidebar_upload_and_filters(
    raw_df: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Handle session-scoped CSV upload and interactive segment filters."""
    with st.sidebar:
        st.header("1. Upload Dataset")
        uploaded = st.file_uploader(
            "Upload Orders CSV",
            type=["csv"],
            help="Processed in memory for this session only. Removing or replacing clears session data.",
        )

        if uploaded is None:
            _clear_upload_state()
            return None

        file_bytes = uploaded.getvalue()
        file_sig = hashlib.sha256(file_bytes).hexdigest()

        if st.session_state.get("data_sig") != file_sig:
            _clear_upload_state()
            try:
                clean_df, dq_report = load_and_validate_csv(file_bytes)
            except ValueError as err:
                st.error(f"Upload validation failed: {err}")
                return None

            st.session_state["data_sig"] = file_sig
            st.session_state["data_df"] = clean_df
            st.session_state["data_dq"] = dq_report
            st.session_state["data_filename"] = uploaded.name

        df: pd.DataFrame = st.session_state["data_df"]
        st.success(f"Loaded `{st.session_state['data_filename']}` ({len(df):,} valid orders)")

        st.divider()
        st.header("2. Segment Filters")
        if st.button("Reset All Filters", use_container_width=True):
            for key in list(st.session_state.keys()):
                if key.startswith("filter_"):
                    del st.session_state[key]
            st.rerun()

        min_date = df["Order_Date"].min().date()
        max_date = df["Order_Date"].max().date()
        date_range = st.date_input(
            "Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="filter_date_range",
        )

        cities = sorted(df["City"].dropna().unique().tolist())
        sel_cities = st.multiselect("City", cities, default=cities, key="filter_cities")

        categories = sorted(df["Category"].dropna().unique().tolist())
        sel_categories = st.multiselect(
            "Category", categories, default=categories, key="filter_categories"
        )

        avail_products = sorted(
            df.loc[df["Category"].isin(sel_categories), "Product"].dropna().unique().tolist()
        )
        sel_products = st.multiselect(
            "Product", avail_products, default=avail_products, key="filter_products"
        )

        channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
        sel_channels = st.multiselect(
            "Sales Channel", channels, default=channels, key="filter_channels"
        )

        campaigns = sorted(df["Campaign"].dropna().unique().tolist())
        sel_campaigns = st.multiselect(
            "Campaign", campaigns, default=campaigns, key="filter_campaigns"
        )

        ret_filter = st.radio(
            "Return Status",
            options=["All", "Not Returned Only", "Returned Only"],
            index=0,
            key="filter_returned",
        )
        deliv_filter = st.radio(
            "Delivery SLA Status",
            options=["All", "On-Time Only", "Late Only"],
            index=0,
            key="filter_delivery",
        )

    # Apply filters.
    mask = pd.Series(True, index=df.index)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask &= (df["Order_Date"] >= start_d) & (df["Order_Date"] <= end_d)
    elif not isinstance(date_range, (tuple, list)):
        single_d = pd.Timestamp(date_range)
        mask &= df["Order_Date"] == single_d

    mask &= df["City"].isin(sel_cities)
    mask &= df["Category"].isin(sel_categories)
    mask &= df["Product"].isin(sel_products)
    mask &= df["Sales_Channel"].isin(sel_channels)
    mask &= df["Campaign"].isin(sel_campaigns)

    if ret_filter == "Not Returned Only":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    if deliv_filter == "On-Time Only":
        mask &= ~df["Is_Late"]
    elif deliv_filter == "Late Only":
        mask &= df["Is_Late"]

    return df.loc[mask].copy()


def _render_overview_tab(df: pd.DataFrame, kpis: dict[str, Any]) -> None:
    """Tab 1: KPIs, Financial Reconciliation, Trends, and Management Insights."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Billed Net Sales", _format_inr(kpis["billed_net_sales"]), f"{kpis['orders']:,} orders")
    c2.metric(
        "Realized Net Sales",
        _format_inr(kpis["realized_net_sales"]),
        f"-{_format_inr(kpis['refunded_sales'])} refunded",
        delta_color="off",
    )
    c3.metric(
        "Contribution Profit",
        _format_inr(kpis["contribution_profit"]),
        f"{kpis['margin_realized_pct']:.1f}% realized margin",
    )
    c4.metric(
        "Return Rate",
        f"{kpis['return_rate_pct']:.1f}%",
        f"{kpis['returned_orders']:,} returned orders",
        delta_color="off",
    )
    rating_str = f"{kpis['avg_rating']:.2f} / 5" if not np.isnan(kpis["avg_rating"]) else "N/A"
    c5.metric(
        "On-Time Delivery / Rating",
        f"{kpis['on_time_delivery_rate_pct']:.1f}%",
        f"Avg rating: {rating_str}",
        delta_color="off",
    )

    with st.expander("Financial Definitions & Margin Formula (Click to inspect)", expanded=False):
        st.markdown(
            f"""
            - **Gross Sales (`Gross_Sales_INR`)**: `Units × List_Price_INR` = **{_format_inr(kpis['gross_sales'])}**
            - **Billed Net Sales (`Net_Sales_INR`)**: Gross Sales minus promotional discounts (**{_format_inr(kpis['discount_amount'])}**) = **{_format_inr(kpis['billed_net_sales'])}**
            - **Realized Net Sales**: Billed Net Sales on **non-returned** orders only (returned orders forfeit revenue upon refund) = **{_format_inr(kpis['realized_net_sales'])}**
            - **Contribution Profit (`Contribution_Profit_INR`)**: `Realized Net Sales − (Units × Unit_Cost_INR) − Delivery_Cost_INR − Return_Handling_Cost_INR` = **{_format_inr(kpis['contribution_profit'])}**
            - **Profit Margin Denominators**:
              - **Realized Net Sales Margin** (primary): `Contribution Profit / Realized Net Sales` = **{kpis['margin_realized_pct']:.2f}%**
              - **Billed Net Sales Margin** (reference): `Contribution Profit / Billed Net Sales` = **{kpis['margin_billed_pct']:.2f}%**
            """
        )

    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.plotly_chart(
            _build_waterfall(kpis, "Financial Reconciliation: Gross Sales to Contribution Profit"),
            use_container_width=True,
        )
    with col_right:
        daily = (
            df.groupby("Order_Date", as_index=False)
            .agg(
                Realized_Net_Sales=("Realized_Net_Sales_INR", "sum"),
                Contribution_Profit=("Contribution_Profit_INR", "sum"),
            )
            .sort_values("Order_Date")
        )
        daily["Realized_Margin_Pct"] = np.where(
            daily["Realized_Net_Sales"] > 0,
            daily["Contribution_Profit"] / daily["Realized_Net_Sales"] * 100.0,
            0.0,
        )
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Bar(
                x=daily["Order_Date"],
                y=daily["Realized_Net_Sales"],
                name="Realized Net Sales (INR)",
                marker_color="rgba(21, 101, 192, 0.35)",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily["Order_Date"],
                y=daily["Contribution_Profit"],
                name="Contribution Profit (INR)",
                mode="lines+markers",
                line=dict(color="#2E7D32", width=2),
            )
        )
        fig_trend.update_layout(
            title="Daily Realized Sales vs Contribution Profit",
            yaxis_title="INR",
            height=430,
            margin=dict(t=55, b=35, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("Management Insights")
    for bullet in generate_management_insights(df):
        st.markdown(f"- {bullet}")


def _render_drivers_tab(df: pd.DataFrame) -> None:
    """Tab 2: Segment Breakdowns & Diagnostic Relationships."""
    dim = st.selectbox(
        "Analyze Profitability by Dimension",
        options=["Campaign", "Category", "Product", "Sales_Channel", "City"],
        index=0,
    )
    seg_df = summarize_by_dimension(df, dim)

    c1, c2 = st.columns(2)
    with c1:
        fig_prof = px.bar(
            seg_df,
            x="Contribution_Profit_INR",
            y=dim,
            orientation="h",
            color="Realized_Margin_Pct",
            color_continuous_scale="RdYlGn",
            title=f"Contribution Profit & Realized Margin % by {dim}",
            labels={"Contribution_Profit_INR": "Contribution Profit (INR)", "Realized_Margin_Pct": "Margin %"},
        )
        fig_prof.update_layout(height=400, margin=dict(t=50, b=30, l=20, r=20))
        st.plotly_chart(fig_prof, use_container_width=True)

    with c2:
        fig_disc_ret = px.scatter(
            seg_df,
            x="Avg_Discount_Pct",
            y="Return_Rate_Pct",
            size="Billed_Net_Sales_INR",
            color="Realized_Margin_Pct",
            color_continuous_scale="RdYlGn",
            text=dim,
            title=f"Discount % vs Return Rate % by {dim} (bubble size = Billed Net Sales)",
            labels={"Avg_Discount_Pct": "Avg Discount %", "Return_Rate_Pct": "Return Rate %"},
        )
        fig_disc_ret.update_traces(textposition="top center")
        fig_disc_ret.update_layout(height=400, margin=dict(t=50, b=30, l=20, r=20))
        st.plotly_chart(fig_disc_ret, use_container_width=True)

    display_cols = [
        dim,
        "Orders",
        "Billed_Net_Sales_INR",
        "Realized_Net_Sales_INR",
        "Contribution_Profit_INR",
        "Realized_Margin_Pct",
        "Avg_Discount_Pct",
        "Return_Rate_Pct",
        "Late_Delivery_Pct",
        "Avg_Rating",
    ]
    st.dataframe(
        seg_df[display_cols].style.format(
            {
                "Orders": "{:,}",
                "Billed_Net_Sales_INR": "₹{:,.0f}",
                "Realized_Net_Sales_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Realized_Margin_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Late_Delivery_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    d1, d2 = st.columns(2)
    with d1:
        ret_only = df.loc[df["Is_Returned"]]
        if not ret_only.empty:
            reason_df = (
                ret_only.groupby("Return_Reason", as_index=False)
                .agg(
                    Returned_Orders=("Order_ID", "count"),
                    Net_Loss_INR=("Contribution_Profit_INR", lambda s: float(-s.sum())),
                )
                .sort_values("Net_Loss_INR", ascending=True)
            )
            fig_reason = px.bar(
                reason_df,
                x="Net_Loss_INR",
                y="Return_Reason",
                orientation="h",
                title="Direct Profit Loss (INR) by Return Reason",
                labels={"Net_Loss_INR": "Direct Loss (INR)", "Return_Reason": "Return Reason"},
                color_discrete_sequence=["#C62828"],
            )
            fig_reason.update_layout(height=360, margin=dict(t=50, b=30, l=20, r=20))
            st.plotly_chart(fig_reason, use_container_width=True)
        else:
            st.info("No returned orders in the current filtered segment.")

    with d2:
        sla_df = (
            df.assign(SLA_Status=np.where(df["Is_Late"], "Late Delivery", "On-Time Delivery"))
            .groupby("SLA_Status", as_index=False)
            .agg(
                Orders=("Order_ID", "count"),
                Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
                Avg_Rating=("Customer_Rating", "mean"),
                Realized_Net_Sales=("Realized_Net_Sales_INR", "sum"),
                Profit=("Contribution_Profit_INR", "sum"),
            )
        )
        sla_df["Realized_Margin_Pct"] = np.where(
            sla_df["Realized_Net_Sales"] > 0,
            sla_df["Profit"] / sla_df["Realized_Net_Sales"] * 100.0,
            0.0,
        )
        fig_sla = px.bar(
            sla_df,
            x="SLA_Status",
            y=["Return_Rate_Pct", "Realized_Margin_Pct"],
            barmode="group",
            title="Delivery SLA: Return Rate % & Realized Margin %",
            labels={"value": "Percentage (%)", "variable": "Metric"},
        )
        fig_sla.update_layout(height=360, margin=dict(t=50, b=30, l=20, r=20))
        st.plotly_chart(fig_sla, use_container_width=True)


def _render_whatif_tab(df: pd.DataFrame, baseline_kpis: dict[str, Any]) -> None:
    """Tab 3: What-If Simulation, Sensitivity Heatmap, and Goal Seeking."""
    st.caption(
        "**Model Assumptions & Scope:** Scenarios are evaluated on the currently filtered segment. "
        "Historical correlations (such as late deliveries vs. returns) are not treated as automatic "
        "causal gains—return and cost levers must be adjusted explicitly to avoid double-counting. "
        "Projected results are estimates, not guaranteed outcomes."
    )

    col_ctrl, col_out = st.columns([1.0, 1.4])
    with col_ctrl:
        st.subheader("Decision Levers")
        disc_cap = st.slider(
            "Maximum Discount Cap (%)",
            min_value=10.0,
            max_value=100.0,
            value=100.0,
            step=2.5,
            help="100% means no cap is applied.",
        )
        disc_cut = st.slider(
            "Additional Across-the-Board Discount Cut (percentage points)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.5,
        )
        ret_cut = st.slider(
            "Return Rate Reduction (% relative)",
            min_value=0.0,
            max_value=60.0,
            value=0.0,
            step=2.5,
            help="Recovers net sales and avoids return handling cost on prevented returns.",
        )
        cogs_chg = st.slider(
            "Unit Cost (COGS) Change (%)",
            min_value=-15.0,
            max_value=10.0,
            value=0.0,
            step=0.5,
        )
        deliv_chg = st.slider(
            "Delivery Cost per Order Change (%)",
            min_value=-25.0,
            max_value=15.0,
            value=0.0,
            step=1.0,
        )
        late_cut = st.slider(
            "Late Delivery Reduction (% relative)",
            min_value=0.0,
            max_value=60.0,
            value=0.0,
            step=5.0,
            help="Tracks SLA improvement; does not automatically alter returns unless you set Return Reduction.",
        )
        elasticity = st.slider(
            "Volume Elasticity Assumption (% order loss per 10 pp discount cut)",
            min_value=0.0,
            max_value=15.0,
            value=0.0,
            step=1.0,
            help="0% assumes unchanged order volume when discounts are reduced.",
        )

    sim_inputs = ScenarioInputs(
        discount_cap_pct=disc_cap,
        discount_reduction_pp=disc_cut,
        return_reduction_pct=ret_cut,
        unit_cost_change_pct=cogs_chg,
        delivery_cost_change_pct=deliv_chg,
        late_delivery_reduction_pct=late_cut,
        volume_elasticity_per_10pp_disc=elasticity,
    )
    sim_kpis = simulate_scenario(df, sim_inputs)

    with col_out:
        st.subheader("Baseline (Actual) vs. Scenario (Hypothetical)")
        m1, m2, m3 = st.columns(3)
        profit_delta = sim_kpis["contribution_profit"] - baseline_kpis["contribution_profit"]
        margin_delta = sim_kpis["margin_realized_pct"] - baseline_kpis["margin_realized_pct"]
        sales_delta = sim_kpis["realized_net_sales"] - baseline_kpis["realized_net_sales"]

        m1.metric(
            "Projected Contribution Profit",
            _format_inr(sim_kpis["contribution_profit"]),
            f"{'+' if profit_delta >= 0 else ''}{_format_inr(profit_delta)} vs baseline",
        )
        m2.metric(
            "Projected Realized Margin",
            f"{sim_kpis['margin_realized_pct']:.2f}%",
            f"{margin_delta:+.2f} pp vs baseline",
        )
        m3.metric(
            "Projected Realized Net Sales",
            _format_inr(sim_kpis["realized_net_sales"]),
            f"{'+' if sales_delta >= 0 else ''}{_format_inr(sales_delta)} vs baseline",
        )

        comp_rows = [
            ("Billed Net Sales (INR)", baseline_kpis["billed_net_sales"], sim_kpis["billed_net_sales"], "inr"),
            ("Realized Net Sales (INR)", baseline_kpis["realized_net_sales"], sim_kpis["realized_net_sales"], "inr"),
            ("Product Cost / COGS (INR)", baseline_kpis["product_cost"], sim_kpis["product_cost"], "inr"),
            ("Delivery Cost (INR)", baseline_kpis["delivery_cost"], sim_kpis["delivery_cost"], "inr"),
            ("Return Handling Cost (INR)", baseline_kpis["return_handling_cost"], sim_kpis["return_handling_cost"], "inr"),
            ("Contribution Profit (INR)", baseline_kpis["contribution_profit"], sim_kpis["contribution_profit"], "inr"),
            ("Realized Margin (%)", baseline_kpis["margin_realized_pct"], sim_kpis["margin_realized_pct"], "pct"),
            ("Billed Margin (%)", baseline_kpis["margin_billed_pct"], sim_kpis["margin_billed_pct"], "pct"),
            ("Avg Discount (%)", baseline_kpis["avg_discount_pct"], sim_kpis["avg_discount_pct"], "pct"),
            ("Return Rate (%)", baseline_kpis["return_rate_pct"], sim_kpis["return_rate_pct"], "pct"),
            ("Late Delivery Rate (%)", baseline_kpis["late_delivery_rate_pct"], sim_kpis["late_delivery_rate_pct"], "pct"),
        ]
        comp_df = pd.DataFrame(
            [
                {
                    "Metric": name,
                    "Actual_Baseline": f"₹{b:,.0f}" if fmt == "inr" else f"{b:.2f}%",
                    "Hypothetical_Scenario": f"₹{s:,.0f}" if fmt == "inr" else f"{s:.2f}%",
                    "Change": f"{'+' if (s - b) >= 0 else ''}₹{s - b:,.0f}" if fmt == "inr" else f"{s - b:+.2f} pp",
                }
                for name, b, s, fmt in comp_rows
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2D Sensitivity: Discount Cap vs. Return Rate Reduction")
    caps = [20.0, 25.0, 30.0, 35.0, 100.0]
    ret_cuts = [0.0, 15.0, 30.0, 45.0]
    z_matrix = []
    for rc in ret_cuts:
        row_vals = []
        for cap in caps:
            s_res = simulate_scenario(
                df,
                ScenarioInputs(
                    discount_cap_pct=cap,
                    return_reduction_pct=rc,
                    volume_elasticity_per_10pp_disc=elasticity,
                ),
            )
            row_vals.append(round(s_res["margin_realized_pct"], 2))
        z_matrix.append(row_vals)

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=[f"Cap {int(c)}%" if c < 100 else "No Cap" for c in caps],
            y=[f"-{int(r)}% Returns" for r in ret_cuts],
            colorscale="RdYlGn",
            text=z_matrix,
            texttemplate="%{text:.1f}%",
            colorbar=dict(title="Realized Margin %"),
        )
    )
    fig_heat.update_layout(
        title="Projected Realized Margin (%) Across Discount Cap & Return Reduction Combinations",
        height=320,
        margin=dict(t=50, b=30, l=20, r=20),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    st.divider()
    st.subheader("Goal-Seeking Solver")
    g1, g2 = st.columns([1.0, 1.3])
    with g1:
        target_type = st.radio(
            "Target Metric",
            options=["Realized Profit Margin (%)", "Contribution Profit (INR)"],
            horizontal=True,
        )
        if target_type == "Realized Profit Margin (%)":
            default_target = round(min(45.0, baseline_kpis["margin_realized_pct"] + 5.0), 1)
            target_val = st.number_input(
                "Target Realized Margin (%)",
                min_value=-50.0,
                max_value=80.0,
                value=float(default_target),
                step=0.5,
            )
            metric_code = "margin"
        else:
            default_prof = round(baseline_kpis["contribution_profit"] * 1.25, -3)
            target_val = st.number_input(
                "Target Contribution Profit (INR)",
                value=float(default_prof),
                step=100000.0,
            )
            metric_code = "profit"

        max_disc_pp = st.slider("Max Discount Reduction Allowed (pp)", 0.0, 20.0, 8.0, 0.5)
        max_ret_pct = st.slider("Max Return Rate Reduction Allowed (%)", 0.0, 60.0, 30.0, 2.5)
        max_cogs_pct = st.slider("Max Unit Cost Reduction Allowed (%)", 0.0, 15.0, 5.0, 0.5)
        max_deliv_pct = st.slider("Max Delivery Cost Reduction Allowed (%)", 0.0, 25.0, 10.0, 1.0)

    with g2:
        gs_result = solve_goal_seek(
            df=df,
            target_metric=metric_code,
            target_value=float(target_val),
            max_discount_reduction_pp=max_disc_pp,
            max_return_reduction_pct=max_ret_pct,
            max_unit_cost_reduction_pct=max_cogs_pct,
            max_delivery_cost_reduction_pct=max_deliv_pct,
            volume_elasticity_per_10pp_disc=elasticity,
        )
        status = gs_result["status"]
        if status in ("already_met", "feasible"):
            st.success(gs_result["message"])
        elif status == "proven_unattainable":
            st.error(gs_result["message"])
        else:
            st.warning(gs_result["message"])

        rec: ScenarioInputs = gs_result["recommended_inputs"]
        proj = gs_result["projected_kpis"]
        st.markdown(
            f"""
            **Recommended / Evaluated Lever Mix:**
            - Discount Cut: **-{rec.discount_reduction_pp:.2f} pp**
            - Return Rate Reduction: **-{rec.return_reduction_pct:.1f}%**
            - Unit Cost (COGS) Change: **{rec.unit_cost_change_pct:+.2f}%**
            - Delivery Cost Change: **{rec.delivery_cost_change_pct:+.2f}%**

            **Resulting Projected Performance:**
            - Contribution Profit: **{_format_inr(proj['contribution_profit'])}**
            - Realized Net Sales Margin: **{proj['margin_realized_pct']:.2f}%**
            """
        )


def _render_action_and_quality_tab(df: pd.DataFrame) -> None:
    """Tab 4: Prioritized Managerial Interventions & Data Quality Audit."""
    st.subheader("Prioritized Managerial Interventions (Hypothetical Estimates)")
    st.caption(
        "Each single-lever estimate below is computed on the currently filtered dataset. "
        "Because levers interact, combined gains are not simply additive—use Tab 3 to test combined scenarios."
    )
    plan_df = prioritize_interventions(df)
    fig_plan = px.bar(
        plan_df,
        x="Est_Profit_Gain_INR",
        y="Intervention",
        orientation="h",
        color="Area",
        title="Estimated Single-Lever Contribution Profit Gain (INR)",
        labels={"Est_Profit_Gain_INR": "Estimated Profit Gain (INR)"},
    )
    fig_plan.update_layout(height=360, margin=dict(t=50, b=30, l=20, r=20))
    st.plotly_chart(fig_plan, use_container_width=True)

    st.dataframe(
        plan_df.style.format(
            {
                "Est_Profit_Gain_INR": "₹{:,.0f}",
                "New_Profit_INR": "₹{:,.0f}",
                "New_Realized_Margin_Pct": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Data Quality & Cleaning Audit (In-Memory)")
    dq = st.session_state.get("data_dq")
    if dq is not None:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw Rows", f"{dq.raw_rows:,}")
        q2.metric("Valid Clean Rows", f"{dq.clean_rows:,}")
        q3.metric("Standardized City Names", f"{dq.standardized_cities:,}")
        q4.metric("Max Profit Reconciliation Diff", f"₹{dq.reconciliation_max_diff_inr:.4f}")
        st.markdown(
            f"- Dropped invalid/unparseable rows: **{dq.dropped_invalid_rows:,}** (invalid dates: {dq.invalid_dates_dropped:,})\n"
            f"- Duplicate `Order_ID` rows removed: **{dq.duplicate_order_ids:,}**\n"
            f"- Trimmed whitespace cells: **{dq.trimmed_text_cells:,}**\n"
            f"- Missing `Customer_Rating` values (excluded from rating averages, rows retained): **{dq.missing_ratings:,}**"
        )


def main() -> None:
    filtered_df = _render_sidebar_upload_and_filters(st.session_state.get("data_df"))
    if filtered_df is None:
        _render_upload_gate()
        return

    st.title("📊 E-Commerce Profitability Decision Support")
    st.caption(
        "Public classroom tool — session-only in-memory processing. "
        "Do not upload confidential or personal data."
    )

    if filtered_df.empty:
        st.warning(
            "No orders match the current sidebar filters. "
            "Adjust your filters or click **Reset All Filters** in the sidebar."
        )
        return

    kpis = compute_kpis(filtered_df)
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview & Insights",
            "Profitability Drivers & Segments",
            "What-If & Goal Seeking",
            "Action Plan & Data Quality",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df, kpis)
    with tab2:
        _render_drivers_tab(filtered_df)
    with tab3:
        _render_whatif_tab(filtered_df, kpis)
    with tab4:
        _render_action_and_quality_tab(filtered_df)


if __name__ == "__main__":
    main()
