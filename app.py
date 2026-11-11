"""Illustrative robo-advisor. Not personalized financial advice."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import (
    MONTE_CARLO_BEST_PERCENTILE,
    MONTE_CARLO_MEDIAN_PERCENTILE,
    MONTE_CARLO_PATHS,
    MONTE_CARLO_SEED,
    MONTE_CARLO_VOLATILITY,
    MONTE_CARLO_WORST_PERCENTILE,
    blend_cash_reserve,
    calculate_risk_score,
    get_asset_allocation,
    house_cash_reserve,
    run_monte_carlo,
    run_wealth_projection,
)

ASSET_ORDER = ["US Equities", "Int'l Equities", "Bonds", "Cash/Short-Term"]
ASSET_COLORS = {
    "US Equities": "#1f4e79",
    "Int'l Equities": "#2e86ab",
    "Bonds": "#6c9a8b",
    "Cash/Short-Term": "#c4a35a",
}

# Fixed nominal inputs used only to choose the rates passed into the engine.
ILLUSTRATIVE_ASSET_RETURN = {
    "US Equities": 0.070,
    "Int'l Equities": 0.065,
    "Bonds": 0.035,
    "Cash/Short-Term": 0.020,
}
INFLATION_RATE = 0.025
# Pre-retirement living-cost sketch. Retirement replaces this with the dollar spending target.
PRE_RETIREMENT_SPENDING = 0.04

GOAL_TO_ENGINE = {
    "Retirement": "retirement",
    "House": "house",
    "College": "education",
}

InputValue = int | float | str | bool

DEFAULTS: dict[str, InputValue] = {
    "age": 35,
    "current_assets": 50_000,
    "annual_income": 85_000,
    "present_savings_rate": 15,
    "savings_growth_rate": 0,
    "inflation_percent": 2.5,
    "life_expectancy": 95,
    "desired_retirement_spending": 60_000,
    "retirement_drawdown": 4,
    "two_goal": False,
    "house_timeline": 2,
    "retirement_timeline": 30,
    "goal_type": "Retirement",
    "goal_timeline": 30,
    "pre_retirement_risk": 3,
    "post_retirement_risk": 2,
}

# Pre-retirement risk stays 3. Post-retirement risk defaults to 2.
# Life expectancy 95. Desired retirement spending is the dollar target.
# The drawdown percent stays on the sidebar and is not added to that target.
PRESETS: dict[str, dict[str, InputValue]] = {
    "30-year-old saver": {
        "age": 30,
        "current_assets": 10_000,
        "annual_income": 80_000,
        "present_savings_rate": 15,
        "savings_growth_rate": 0,
        "inflation_percent": 2.5,
        "life_expectancy": 95,
        "desired_retirement_spending": 60_000,
        "retirement_drawdown": 4,
        "two_goal": True,
        "house_timeline": 2,
        "retirement_timeline": 30,
        "goal_type": "Retirement",
        "goal_timeline": 30,
        "pre_retirement_risk": 3,
        "post_retirement_risk": 2,
    },
    "55-year-old retirement investor": {
        "age": 55,
        "current_assets": 200_000,
        "annual_income": 120_000,
        "present_savings_rate": 20,
        "savings_growth_rate": 0,
        "inflation_percent": 2.5,
        "life_expectancy": 95,
        "desired_retirement_spending": 80_000,
        "retirement_drawdown": 4,
        "two_goal": False,
        "house_timeline": 2,
        "retirement_timeline": 10,
        "goal_type": "Retirement",
        "goal_timeline": 10,
        "pre_retirement_risk": 3,
        "post_retirement_risk": 2,
    },
    "70-year-old retiree": {
        "age": 70,
        "current_assets": 2_000_000,
        "annual_income": 0,
        "present_savings_rate": 0,
        "savings_growth_rate": 0,
        "inflation_percent": 2.5,
        "life_expectancy": 95,
        "desired_retirement_spending": 80_000,
        "retirement_drawdown": 4,
        "two_goal": False,
        "house_timeline": 2,
        "retirement_timeline": 0,
        "goal_type": "Retirement",
        "goal_timeline": 0,
        "pre_retirement_risk": 3,
        "post_retirement_risk": 2,
    },
}

PRESET_NOTES = {
    "30-year-old saver": (
        "House in 2 years and retirement in 30 years. Savings rate 15%. "
        "Charts run to life expectancy."
    ),
    "55-year-old retirement investor": (
        "Retirement in 10 years, savings rate 20%. Charts run to life expectancy."
    ),
    "70-year-old retiree": (
        "Already retired. Desired spending of $80,000 a year is the target. "
        "The 4% drawdown is separate and is not added to that amount."
    ),
}


def apply_preset(name: str) -> None:
    for key, value in PRESETS[name].items():
        st.session_state[key] = value


def illustrative_return(weights: dict[str, float]) -> float:
    return float(sum(weights[name] * ILLUSTRATIVE_ASSET_RETURN[name] for name in ASSET_ORDER))


def money(value: float) -> str:
    return f"${value:,.0f}"


def projection_years(age: int, life_expectancy: int) -> int:
    """Years on the chart: life expectancy minus age, and at least one year."""
    return max(1, int(life_expectancy) - int(age))


def years_until_retirement(inputs: dict[str, InputValue]) -> int | None:
    """Years of saving before retirement spending. None when the goal is not retirement."""
    if inputs["two_goal"]:
        return int(inputs["retirement_timeline"])
    if inputs["goal_type"] == "Retirement":
        return int(inputs["goal_timeline"])
    return None


def retirement_start_year(years_until: int | None, horizon: int) -> int | None:
    """First projection year that uses retirement spending, if it falls on the chart."""
    if years_until is None:
        return None
    first = 1 if years_until <= 0 else years_until
    if first > horizon:
        return None
    return first


def allocation_horizon(inputs: dict[str, InputValue], horizon: int) -> int:
    """Horizon passed to the risk score. Already-retired uses the years still on the chart."""
    if inputs["two_goal"]:
        years = int(inputs["retirement_timeline"])
        return horizon if years <= 0 else years
    if inputs["goal_type"] == "Retirement" and int(inputs["goal_timeline"]) <= 0:
        return horizon
    return max(0, int(inputs["goal_timeline"]))


def build_plan(inputs: dict[str, InputValue]) -> dict[str, object]:
    age = int(inputs["age"])
    life = int(inputs["life_expectancy"])
    horizon = projection_years(age, life)
    risk_horizon = allocation_horizon(inputs, horizon)
    years_until = years_until_retirement(inputs)
    retire_year = retirement_start_year(years_until, horizon)
    retirement_age = None if years_until is None else age + max(0, years_until)
    risk_score = calculate_risk_score(age, int(inputs["pre_retirement_risk"]), risk_horizon)
    drawdown = int(inputs["retirement_drawdown"]) / 100
    desired_spending = int(inputs["desired_retirement_spending"])
    savings_rate = int(inputs["present_savings_rate"]) / 100
    inflation_rate = float(inputs["inflation_percent"]) / 100
    savings_growth = int(inputs["savings_growth_rate"]) / 100
    pre_retirement_spending = PRE_RETIREMENT_SPENDING * float(inputs["current_assets"])

    house_year: int | None = None
    house_purchase = 0.0
    reserve = 0.0
    if inputs["two_goal"]:
        retirement_weights = get_asset_allocation(risk_score, "retirement")
        house_year = int(inputs["house_timeline"])
        reserve, house_purchase = house_cash_reserve(
            inputs["current_assets"],
            inputs["annual_income"],
            savings_rate,
            house_year,
        )
        assets = float(inputs["current_assets"])
        if assets > 0 and reserve > 0:
            weights = blend_cash_reserve(retirement_weights, reserve / assets)
        else:
            weights = retirement_weights
    else:
        weights = get_asset_allocation(risk_score, GOAL_TO_ENGINE[str(inputs["goal_type"])])

    post_age = age if retirement_age is None else retirement_age
    post_horizon = max(0, life - post_age)
    # The post-retirement control is the allocation score itself, so 2 stays
    # the conservative mix and 5 stays the aggressive mix.
    post_score = int(inputs["post_retirement_risk"])
    post_weights = get_asset_allocation(post_score, "retirement")
    pre_return = illustrative_return(weights)
    post_return = illustrative_return(post_weights)

    extra = None
    if house_year is not None and house_purchase > 0 and house_year <= horizon:
        extra = {house_year: house_purchase}

    projection_kwargs = {
        "current_assets": inputs["current_assets"],
        "annual_income": inputs["annual_income"],
        "savings_rate": savings_rate,
        "return_rate": pre_return,
        "retirement_return_rate": post_return if retire_year is not None else None,
        "inflation_rate": inflation_rate,
        "savings_growth_rate": savings_growth,
        "years": horizon,
        "annual_spending": pre_retirement_spending,
        "age": age,
        "extra_outflows": extra,
        "retirement_year": retire_year,
        "retirement_drawdown": drawdown if retire_year is not None else None,
        "retirement_spending": desired_spending if retire_year is not None else None,
    }
    frame = run_wealth_projection(**projection_kwargs)
    scenarios = run_monte_carlo(**projection_kwargs)
    return {
        "weights": weights,
        "post_weights": post_weights,
        "risk_score": risk_score,
        "post_risk_score": post_score,
        "risk_horizon": risk_horizon,
        "post_horizon": post_horizon,
        "post_age": post_age,
        "frame": frame,
        "scenarios": scenarios,
        "return_rate": pre_return,
        "post_return_rate": post_return,
        "pre_retirement_spending": pre_retirement_spending,
        "projection_years": horizon,
        "life_expectancy": life,
        "retirement_age": retirement_age,
        "house_year": house_year if extra else None,
        "house_purchase": house_purchase if inputs["two_goal"] else 0.0,
        "reserve_dollars": reserve if inputs["two_goal"] else 0.0,
        "two_goal": bool(inputs["two_goal"]),
        "drawdown_percent": int(inputs["retirement_drawdown"]),
        "desired_retirement_spending": desired_spending,
        "retirement_confidence": float(scenarios.attrs["retirement_confidence"]),
        "confidence_covers_retirement": bool(scenarios.attrs["confidence_covers_retirement"]),
        "inflation_percent": float(inputs["inflation_percent"]),
        "savings_growth_percent": int(inputs["savings_growth_rate"]),
    }


def render_sidebar() -> dict[str, InputValue]:
    st.sidebar.header("Example cases")
    st.sidebar.caption("Each button fills the inputs below. You can edit any of them afterward.")
    for name in PRESETS:
        st.sidebar.button(
            name,
            key=f"preset_{name}",
            on_click=apply_preset,
            args=(name,),
            width="stretch",
        )
        st.sidebar.caption(PRESET_NOTES[name])

    st.sidebar.header("Demographics")
    age = st.sidebar.slider(
        "Age",
        min_value=18,
        max_value=100,
        help="Starting age. The charts run from this age through life expectancy.",
        key="age",
    )
    life_expectancy = st.sidebar.number_input(
        "Life expectancy",
        min_value=70,
        max_value=100,
        step=1,
        help="Years plotted = life expectancy − current age, and at least 1. Both charts end at this age.",
        key="life_expectancy",
    )
    current_assets = st.sidebar.number_input(
        "Current assets ($)",
        min_value=0,
        max_value=50_000_000,
        step=1_000,
        help="Starting portfolio value.",
        key="current_assets",
    )
    annual_income = st.sidebar.number_input(
        "Expected income ($)",
        min_value=0,
        max_value=5_000_000,
        step=1_000,
        help="Nominal annual income. A drawdown appears when spending exceeds this.",
        key="annual_income",
    )
    present_savings_rate = st.sidebar.slider(
        "Present savings rate (%)",
        min_value=0,
        max_value=100,
        help="Percent of income saved before retirement. Passed to the projection as a fraction.",
        key="present_savings_rate",
    )
    savings_growth_rate = st.sidebar.slider(
        "Savings growth rate (%)",
        min_value=0,
        max_value=10,
        step=1,
        help="Grows the dollar contribution each year. The savings-rate percentage stays fixed.",
        key="savings_growth_rate",
    )
    st.sidebar.caption(
        "The savings rate stays fixed. Until retirement the dollar contribution is savings_dollars_t = savings_dollars_0 × (1 + growth)^(t − 1). Growth stops at retirement."
    )
    inflation_percent = st.sidebar.slider(
        "Inflation (spending growth %)",
        min_value=0.0,
        max_value=10.0,
        step=0.1,
        format="%.1f%%",
        help="Spending-growth assumption. Pre-retirement spending and retirement withdrawals rise by this rate each year.",
        key="inflation_percent",
    )

    st.sidebar.header("Goals & Horizon")
    two_goal = st.sidebar.checkbox(
        "House and retirement goals",
        help="Holds a cash reserve for the house and invests the rest for retirement. The charts still run to life expectancy.",
        key="two_goal",
    )
    if two_goal:
        st.sidebar.markdown("**Goal 1: House**")
        house_timeline = st.sidebar.slider(
            "House timeline (years)",
            min_value=1,
            max_value=30,
            help="When the house purchase leaves the portfolio.",
            key="house_timeline",
        )
        st.sidebar.markdown("**Goal 2: Retirement**")
        retirement_timeline = st.sidebar.slider(
            "Retirement timeline (years)",
            min_value=0,
            max_value=60,
            help="Years from now until retirement. 0 means already retired. Withdrawals then continue to life expectancy.",
            key="retirement_timeline",
        )
        goal_type = str(st.session_state["goal_type"])
        goal_timeline = int(st.session_state["goal_timeline"])
    else:
        goal_type = st.sidebar.selectbox(
            "Goal type",
            options=["Retirement", "House", "College"],
            help="Retirement uses the retirement glide path. House alone is the short-horizon cash goal. College uses the education glide path.",
            key="goal_type",
        )
        timeline_label = "Years until retirement" if goal_type == "Retirement" else "Goal timeline (years)"
        goal_timeline = st.sidebar.slider(
            timeline_label,
            min_value=0,
            max_value=50,
            help="For retirement, 0 means already retired. This does not set the chart length; the charts run to life expectancy.",
            key="goal_timeline",
        )
        house_timeline = int(st.session_state["house_timeline"])
        retirement_timeline = int(st.session_state["retirement_timeline"])

    desired_retirement_spending = st.sidebar.number_input(
        "Desired retirement spending ($/year)",
        min_value=0,
        max_value=1_000_000,
        step=1_000,
        help="Dollar amount withdrawn in the first year of retirement, then grown with inflation. This is the spending target.",
        key="desired_retirement_spending",
    )
    retirement_drawdown = st.sidebar.number_input(
        "Retirement drawdown (%)",
        min_value=0,
        max_value=10,
        step=1,
        help="Separate from desired retirement spending. The projection does not add this percent on top of the dollar target.",
        key="retirement_drawdown",
    )
    st.sidebar.caption(
        "Desired retirement spending is the dollar target. The drawdown percent is separate and is not added to that amount."
    )

    st.sidebar.header("Risk Tolerance")
    pre_retirement_risk = st.sidebar.slider(
        "Pre-retirement risk",
        min_value=1,
        max_value=5,
        help="1 is the lowest tolerance for loss and 5 is the highest. Shapes the mix from now until retirement, with your current age and the pre-retirement horizon.",
        key="pre_retirement_risk",
    )
    post_retirement_risk = st.sidebar.slider(
        "Post-retirement risk",
        min_value=1,
        max_value=5,
        help="1 is the conservative mix and 5 is the aggressive mix. Applied at retirement and held through life expectancy. Default is 2.",
        key="post_retirement_risk",
    )

    return {
        "age": int(age),
        "current_assets": int(current_assets),
        "annual_income": int(annual_income),
        "present_savings_rate": int(present_savings_rate),
        "savings_growth_rate": int(savings_growth_rate),
        "inflation_percent": float(inflation_percent),
        "life_expectancy": int(life_expectancy),
        "desired_retirement_spending": int(desired_retirement_spending),
        "retirement_drawdown": int(retirement_drawdown),
        "two_goal": bool(two_goal),
        "house_timeline": int(house_timeline),
        "retirement_timeline": int(retirement_timeline),
        "goal_type": str(goal_type),
        "goal_timeline": int(goal_timeline),
        "pre_retirement_risk": int(pre_retirement_risk),
        "post_retirement_risk": int(post_retirement_risk),
    }


def _axis_end(frame: pd.DataFrame, life_expectancy: int) -> int:
    last_age = int(frame["Age"].iloc[-1])
    return max(last_age, int(life_expectancy))


def _scenario_chart(scenarios: pd.DataFrame, start_age: int, axis_end: int) -> go.Figure:
    series = (
        ("Worst", f"Worst ({MONTE_CARLO_WORST_PERCENTILE}th percentile)", "#b85c38"),
        ("Median", f"Median ({MONTE_CARLO_MEDIAN_PERCENTILE}th percentile)", "#1f4e79"),
        ("Best", f"Best ({MONTE_CARLO_BEST_PERCENTILE}th percentile)", "#2e86ab"),
    )
    fig = go.Figure()
    for column, label, color in series:
        fig.add_trace(
            go.Scatter(
                x=scenarios["Age"],
                y=scenarios[column],
                name=label,
                mode="lines",
                line=dict(color=color, width=2.5),
                hovertemplate=f"{label}<br>Age %{{x}}<br>Portfolio %{{y:$,.0f}}<extra></extra>",
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Monte Carlo scenarios",
        xaxis_title="Age",
        yaxis_title="Portfolio value",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        xaxis_range=[start_age, axis_end],
        legend_title_text="",
        margin=dict(t=50, b=40, l=70, r=20),
    )
    return fig


def _mark_age(fig: go.Figure, age: int, label: str, color: str) -> None:
    fig.add_vline(
        x=age,
        line_dash="dot",
        line_color=color,
        annotation_text=label,
        annotation_position="top",
    )


def _allocation_donut(weights: dict[str, float], title: str) -> go.Figure:
    labels = [name for name in ASSET_ORDER if weights[name] > 0]
    values = [weights[name] for name in labels]
    donut = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.58,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[ASSET_COLORS[name] for name in labels]),
            textinfo="label+percent",
            hovertemplate="%{label}<br>%{percent}<extra></extra>",
        )
    )
    donut.update_layout(
        template="plotly_white",
        showlegend=True,
        legend_title_text="",
        margin=dict(t=40, b=10, l=10, r=10),
        title=title,
    )
    return donut


def _weight_table(weights: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Asset": ASSET_ORDER,
            "Weight": [f"{weights[name]:.1%}" for name in ASSET_ORDER],
        }
    )


def _mix_heading(title: str, caption: str) -> None:
    """Keep both donuts on one line by giving the text above them the same height."""
    st.markdown(
        (
            "<div style='min-height: 8.5rem; color: var(--text-color, CanvasText)'>"
            f"<p style='font-weight: 600; margin: 0 0 0.35rem 0; color: inherit'>{html.escape(title)}</p>"
            "<p style='margin: 0; min-height: 5.6rem; line-height: 1.4; "
            "color: color-mix(in srgb, var(--text-color, currentColor) 82%, transparent); "
            "font-size: 0.875rem'>"
            f"{html.escape(caption)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _portfolio_at_age(frame: pd.DataFrame, age: int) -> float | None:
    rows = frame.loc[frame["Age"] == age, "Portfolio Value"]
    if rows.empty:
        return None
    return float(rows.iloc[0])


def render_summary(plan: dict[str, object]) -> None:
    """Headline numbers above the mix pies. Streamlit metrics follow the theme."""
    frame = plan["frame"]
    scenarios = plan["scenarios"]
    assert isinstance(frame, pd.DataFrame)
    assert isinstance(scenarios, pd.DataFrame)
    life = int(plan["life_expectancy"])
    end_age = int(frame["Age"].iloc[-1])
    at_life = float(frame["Portfolio Value"].iloc[-1])
    median_at_end = float(scenarios["Median"].iloc[-1])
    retirement_age = plan["retirement_age"]
    if isinstance(retirement_age, int):
        age_text = str(retirement_age)
        at_retirement = _portfolio_at_age(frame, retirement_age)
        retirement_text = money(at_retirement) if at_retirement is not None else "—"
    else:
        age_text = "—"
        retirement_text = "—"
    end_name = "life expectancy" if end_age == life else f"age {end_age}"

    with st.container(border=True):
        st.markdown("**Summary**")
        age_col, nest_col, end_col, median_col = st.columns(4)
        age_col.metric("Retirement age", age_text)
        nest_col.metric("Portfolio at retirement", retirement_text)
        end_col.metric(f"Portfolio at {end_name}", money(at_life))
        median_col.metric("Median outcome", money(median_at_end))
        confidence = float(plan["retirement_confidence"])
        st.metric("Retirement confidence", f"{confidence * 100:.0f}%")
        if plan["confidence_covers_retirement"]:
            rule = (
                "Confidence is the percent of simulated paths whose balance stays at or above zero "
                "at every age from retirement through life expectancy after the desired spending is withdrawn."
            )
        else:
            rule = (
                "Confidence is the percent of simulated paths that still have a positive balance at life expectancy."
            )
        st.caption(rule)
        st.caption(
            "Illustrative, not a forecast. Retirement age and both portfolio figures "
            f"come from the illustrated projection. Median outcome is the {MONTE_CARLO_MEDIAN_PERCENTILE}th "
            f"percentile of {MONTE_CARLO_PATHS} Monte Carlo paths at {end_name}."
        )


def render_allocation(inputs: dict[str, InputValue], plan: dict[str, object]) -> None:
    weights = plan["weights"]
    post_weights = plan["post_weights"]
    assert isinstance(weights, dict)
    assert isinstance(post_weights, dict)
    st.subheader("Recommended mix")
    pre_col, post_col = st.columns(2, vertical_alignment="top")
    with pre_col:
        _mix_heading(
            "Pre-retirement",
            (
                f"Risk score {plan['risk_score']} of 5, from pre-retirement risk "
                f"{inputs['pre_retirement_risk']}, age {inputs['age']}, and a "
                f"{plan['risk_horizon']}-year horizon. Held until retirement."
            ),
        )
        st.plotly_chart(_allocation_donut(weights, "Pre-retirement mix"), width="stretch")
        st.dataframe(_weight_table(weights), hide_index=True, width="stretch")
        if plan["two_goal"]:
            st.caption(
                "Illustrative, not advice: the house purchase is "
                f"{inputs['house_timeline']} years of savings ({money(float(plan['house_purchase']))}), "
                f"at most half of today's assets ({money(float(plan['reserve_dollars']))}) is held in cash, "
                "and the rest follows the retirement mix."
            )
        elif weights["Cash/Short-Term"] == 1.0:
            st.caption("House is a short-horizon goal, so this mix is 100% Cash/Short-Term.")
    with post_col:
        _mix_heading(
            "Post-retirement",
            (
                f"Allocation score {plan['post_risk_score']} of 5, the post-retirement risk you chose. "
                "Held from retirement age through life expectancy. "
                "The house cash reserve is not in this mix."
            ),
        )
        st.plotly_chart(_allocation_donut(post_weights, "Post-retirement mix"), width="stretch")
        st.dataframe(_weight_table(post_weights), hide_index=True, width="stretch")


def render_projection(inputs: dict[str, InputValue], plan: dict[str, object]) -> None:
    frame = plan["frame"]
    assert isinstance(frame, pd.DataFrame)
    present = int(inputs["present_savings_rate"])
    inflation_percent = float(plan["inflation_percent"])
    life = int(plan["life_expectancy"])
    years = int(plan["projection_years"])
    axis_end = _axis_end(frame, life)
    start_age = int(frame["Age"].iloc[0])

    st.subheader("Wealth projection")
    st.markdown(
        f"Pre-retirement return **{float(plan['return_rate']):.1%}**, "
        f"post-retirement return **{float(plan['post_return_rate']):.1%}**, "
        f"spending growth **{inflation_percent:.1f}%**, "
        f"retirement spending target **{money(float(plan['desired_retirement_spending']))}** a year. "
        f"The {plan['drawdown_percent']}% drawdown is separate and is not added to that amount."
    )
    if plan["retirement_age"] is None:
        reach = f"Both charts run from age {start_age} through {axis_end} ({years} years)."
    else:
        reach = (
            f"Both charts run from age {start_age} through {axis_end} ({years} years), "
            f"not only to retirement age {plan['retirement_age']}. "
            "Retirement spending starts at that age and continues through life expectancy."
        )
    st.caption(
        f"{reach} Contributions use the present savings rate ({present}%)."
    )

    ages = frame["Age"]
    portfolio = frame["Portfolio Value"]
    cashflows = frame["Contributions/Drawdowns"]
    house_year = plan["house_year"]
    bar_colors = []
    for year, cashflow in zip(frame["Year"], cashflows):
        if house_year is not None and int(year) == int(house_year):
            bar_colors.append("#c4a35a")
        elif cashflow >= 0:
            bar_colors.append("#6c9a8b")
        else:
            bar_colors.append("#b85c38")

    value_chart = go.Figure()
    value_chart.add_trace(
        go.Scatter(
            x=ages,
            y=portfolio,
            name="Portfolio value",
            mode="lines",
            fill="tozeroy",
            line=dict(color="#1f4e79", width=2.5),
            fillcolor="rgba(31, 78, 121, 0.18)",
            hovertemplate="Age %{x}<br>Portfolio %{y:$,.0f}<extra></extra>",
        )
    )
    value_chart.update_layout(
        template="plotly_white",
        title="Portfolio value over time",
        xaxis_title="Age",
        yaxis_title="Portfolio value",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        xaxis_range=[start_age, axis_end],
        showlegend=False,
        margin=dict(t=50, b=40, l=70, r=20),
    )

    flow_chart = go.Figure()
    flow_chart.add_trace(
        go.Bar(
            x=ages,
            y=cashflows,
            name="Contribution / drawdown",
            marker_color=bar_colors,
            hovertemplate="Age %{x}<br>Cash flow %{y:$,.0f}<extra></extra>",
        )
    )
    flow_chart.update_layout(
        template="plotly_white",
        title="Contributions and drawdowns",
        xaxis_title="Age",
        yaxis_title="Contribution / drawdown",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        yaxis_zeroline=True,
        xaxis_range=[start_age - 0.6, axis_end + 0.6],
        showlegend=False,
        margin=dict(t=50, b=40, l=70, r=20),
    )

    retirement_age = plan["retirement_age"]
    if isinstance(retirement_age, int) and start_age < retirement_age <= axis_end:
        _mark_age(value_chart, retirement_age, "Retirement", "#6c9a8b")
        _mark_age(flow_chart, retirement_age, "Retirement", "#6c9a8b")
    if house_year is not None:
        house_age = start_age + int(house_year)
        if start_age < house_age <= axis_end:
            _mark_age(value_chart, house_age, "House", "#c4a35a")
            _mark_age(flow_chart, house_age, "House", "#c4a35a")

    st.plotly_chart(value_chart, width="stretch")
    st.plotly_chart(flow_chart, width="stretch")

    scenarios = plan["scenarios"]
    assert isinstance(scenarios, pd.DataFrame)
    scenario_chart = _scenario_chart(scenarios, start_age, axis_end)
    if isinstance(retirement_age, int) and start_age < retirement_age <= axis_end:
        _mark_age(scenario_chart, retirement_age, "Retirement", "#6c9a8b")
    if house_year is not None:
        house_age = start_age + int(house_year)
        if start_age < house_age <= axis_end:
            _mark_age(scenario_chart, house_age, "House", "#c4a35a")
    st.plotly_chart(scenario_chart, width="stretch")
    st.caption(
        "Illustrative, not a forecast. "
        f"{MONTE_CARLO_PATHS} paths add normal noise with a {MONTE_CARLO_VOLATILITY:.0%} "
        "standard deviation around the same returns, and each year's return stays at or above -100%. "
        f"Worst, median, and best are the {MONTE_CARLO_WORST_PERCENTILE}th, "
        f"{MONTE_CARLO_MEDIAN_PERCENTILE}th, and {MONTE_CARLO_BEST_PERCENTILE}th percentiles "
        f"across paths at each age. Seed {MONTE_CARLO_SEED} keeps the same inputs on the same paths."
    )

    ending = float(portfolio.iloc[-1])
    notes = [f"Ending portfolio value at age {axis_end}: {money(ending)}."]
    if house_year is not None and float(plan["house_purchase"]) > 0:
        notes.append(
            f"The gold bar at age {start_age + int(house_year)} is the house outflow of "
            f"{money(float(plan['house_purchase']))}."
        )
    notes.append(
        "Green bars are contributions and rust bars are drawdowns. "
        f"Before retirement, spending starts at {money(float(plan['pre_retirement_spending']))} "
        f"({PRE_RETIREMENT_SPENDING:.0%} of today's assets) and savings continue. "
        f"From retirement age through life expectancy, the portfolio withdraws "
        f"{money(float(plan['desired_retirement_spending']))} in the first retirement year, then inflated, "
        "and that withdrawal is not offset by income. "
        f"The {plan['drawdown_percent']}% drawdown is not added to that dollar target."
    )
    st.caption(" ".join(notes))

    with st.expander("Assumptions behind the rates"):
        blend = ", ".join(
            f"{name} {ILLUSTRATIVE_ASSET_RETURN[name]:.1%}" for name in ASSET_ORDER
        )
        st.markdown(
            f"""
- **Return.** Pre-retirement {float(plan["return_rate"]):.1%} until retirement age, then post-retirement {float(plan["post_return_rate"]):.1%}. Both are blends of these constant nominal rates: {blend}.
- **Inflation.** {inflation_percent:.1f}% spending growth. Pre-retirement spending and retirement withdrawals rise by this rate each year.
- **Life expectancy.** Charts plot {years} years, from age {start_age} through {axis_end}.
- **Before retirement.** Spending starts at {PRE_RETIREMENT_SPENDING:.0%} of today's assets. The savings rate stays at {present}% of income. Only the dollar contribution grows {plan["savings_growth_percent"]}% a year.
- **Retirement spending.** The dollar target, {money(float(plan["desired_retirement_spending"]))} in the first retirement year, then inflated through life expectancy. The {plan["drawdown_percent"]}% drawdown is separate and is not added to that amount. Savings growth stops at retirement. Income does not offset those withdrawals.
- **Monte Carlo.** {MONTE_CARLO_PATHS} paths add normal noise with a {MONTE_CARLO_VOLATILITY:.0%} standard deviation around those returns. Worst, median, and best are the {MONTE_CARLO_WORST_PERCENTILE}th, {MONTE_CARLO_MEDIAN_PERCENTILE}th, and {MONTE_CARLO_BEST_PERCENTILE}th percentiles at each age. Seed {MONTE_CARLO_SEED}. Illustrative, not a forecast.
            """
        )


def main() -> None:
    st.set_page_config(page_title="Plan for the Future", layout="wide")
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.title("Plan for the Future")
    st.subheader("An illustrative planning tool for saving, investing, and retirement spending")
    st.caption(
        "Disclaimer: Classroom-style illustration with made-up returns and a simplified "
        "savings rule. It is not financial, investment, tax, or retirement advice, and it is not a forecast."
    )

    inputs = render_sidebar()
    plan = build_plan(inputs)
    render_summary(plan)
    render_allocation(inputs, plan)
    render_projection(inputs, plan)


if __name__ == "__main__":
    main()
