"""Allocation and wealth-projection helpers.

Illustrative only: not a recommendation to buy or sell any investment.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Display order is the allocation contract. Weights always cover these keys.
_BUCKETS: tuple[str, ...] = (
    "US Equities",
    "Int'l Equities",
    "Bonds",
    "Cash/Short-Term",
)

# Illustrative nominal returns used to blend a portfolio's expected return.
# Bonds stay at 3.5% and cash at 2%, the previous documented assumptions.
ILLUSTRATIVE_ASSET_RETURN: dict[str, float] = {
    "US Equities": 0.10,
    "Int'l Equities": 0.07,
    "Bonds": 0.035,
    "Cash/Short-Term": 0.020,
}

# Integer percents. Each row sums to 100. Score 1 is the old conservative
# mix and score 10 is the old aggressive mix. Scores 2–9 are the straight
# line between those two. The largest bucket absorbs float residual so the
# returned weights sum to exactly 1.0.
_GLIDE_PERCENT: dict[int, tuple[int, int, int, int]] = {
    1: (15, 5, 60, 20),
    2: (20, 7, 55, 18),
    3: (25, 9, 50, 16),
    4: (30, 12, 45, 13),
    5: (35, 14, 40, 11),
    6: (40, 16, 35, 9),
    7: (45, 18, 30, 7),
    8: (50, 21, 25, 4),
    9: (55, 23, 20, 2),
    10: (60, 25, 15, 0),
}

# Goals whose horizon is under 3 years. Any of these is 100% cash,
# regardless of the risk score. Names are matched after normalization
# (case, spaces, hyphens, and underscores ignored).
_SHORT_HORIZON_GOALS: frozenset[str] = frozenset(
    {
        "house_purchase",
        "home_purchase",
        "house",
        "home",
        "down_payment",
        "emergency_fund",
        "short_term",
    }
)

# Longer goals use the risk-score glide path.
_LONG_HORIZON_GOALS: frozenset[str] = frozenset(
    {
        "retirement",
        "education",
        "wealth",
        "general",
    }
)

# Old 1–5 labels, stretched onto 1–10: 1 + (old - 1) * 9 / 4.
_ATTITUDE_LABELS: dict[str, float] = {
    "very conservative": 1.0,
    "conservative": 3.25,
    "moderately conservative": 3.25,
    "low": 3.25,
    "moderate": 5.5,
    "balanced": 5.5,
    "medium": 5.5,
    "aggressive": 7.75,
    "moderately aggressive": 7.75,
    "high": 7.75,
    "very aggressive": 10.0,
}


def _as_float(name: str, value: object) -> float:
    """Coerce a real number, rejecting bools, strings, and non-finite values."""
    if isinstance(value, bool) or isinstance(value, str) or value is None:
        raise ValueError(f"{name} must be a real number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _as_int(name: str, value: object, *, minimum: int) -> int:
    number = _as_float(name, value)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer >= {minimum}")
    whole = int(number)
    if whole < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return whole


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _round_half_up(value: float) -> int:
    """Round ties away from zero. Inputs here are in [1, 10]."""
    return int(math.floor(value + 0.5))


def _normalize_token(text: str) -> str:
    collapsed = " ".join(text.strip().lower().replace("_", " ").replace("-", " ").split())
    return collapsed


def _attitude_component(risk_attitude: object) -> float:
    """Map a 1–10 number or a documented label onto the attitude component."""
    if isinstance(risk_attitude, str):
        label = _normalize_token(risk_attitude)
        if label in _ATTITUDE_LABELS:
            return _ATTITUDE_LABELS[label]
        try:
            number = float(label)
        except ValueError:
            known = "very conservative, conservative, moderate, aggressive, very aggressive"
            raise ValueError(
                "risk_attitude must be a number from 1 to 10 "
                f"or one of: {known}"
            ) from None
        if not math.isfinite(number):
            raise ValueError("risk_attitude must be finite")
    else:
        number = _as_float("risk_attitude", risk_attitude)
    if number < 1.0 or number > 10.0:
        raise ValueError("risk_attitude must be from 1 (lowest) to 10 (highest)")
    return number


def _normalize_goal(goal_type: object) -> str:
    if not isinstance(goal_type, str):
        raise ValueError("goal_type must be a string")
    token = _normalize_token(goal_type).replace(" ", "_")
    if not token:
        raise ValueError("goal_type must be a non-empty string")
    return token


def _weights_from_percents(percents: tuple[int, int, int, int]) -> dict[str, float]:
    """Turn integer percents into bucket weights that sum to exactly 1.0.

    Percents must be non-negative and sum to 100. The largest bucket absorbs
    the binary rounding residual (twice, if needed) so ``sum(weights) == 1.0``.
    A table that cannot be made to sum to 1 raises ValueError.
    """
    if len(percents) != len(_BUCKETS) or sum(percents) != 100 or any(p < 0 for p in percents):
        raise ValueError("allocation weights must sum to 1.0")
    weights = [pct / 100.0 for pct in percents]
    anchor = max(range(len(weights)), key=lambda i: weights[i])
    weights[anchor] = 0.0
    weights[anchor] = 1.0 - sum(weights)
    weights[anchor] += 1.0 - sum(weights)
    total = float(sum(weights))
    if total != 1.0 or any(weight < 0.0 for weight in weights):
        raise ValueError(f"allocation weights must sum to 1.0 (got {total})")
    return dict(zip(_BUCKETS, weights))


def calculate_risk_score(age, risk_attitude, investment_horizon) -> int:
    """Return a risk score from 1 (Conservative) to 10 (Aggressive).

    ``risk_attitude`` is a number from 1 to 10 (1 = lowest tolerance, 10 =
    highest; values such as 5.5 are allowed) or a label stretched from the
    old 1–5 scale: very conservative (1), conservative (3.25), moderate
    (5.5), aggressive (7.75), very aggressive (10). Case, hyphens, and
    underscores do not matter. Aliases: low (3.25), balanced or medium
    (5.5), high (7.75), moderately conservative (3.25), moderately
    aggressive (7.75). A numeric string on the same 1–10 scale is accepted.

    Three components, each on a 1–10 scale, are averaged, rounded half up,
    and clamped to 1–10. Younger age, a higher risk attitude, and a longer
    horizon each raise the result. The 1–10 components are the old 1–5
    components stretched with ``1 + (old - 1) * 9 / 4``.

    - Age: 10 at age 30 or younger, then down to 1 at age 70.
    - Risk attitude: the 1–10 scale above.
    - Horizon: 1 at 0 years, rising to 10 at 20 years or more.

    ``age`` and ``investment_horizon`` are years and must be finite and >= 0.
    """
    age_years = _as_float("age", age)
    horizon_years = _as_float("investment_horizon", investment_horizon)
    if age_years < 0:
        raise ValueError("age must be >= 0")
    if horizon_years < 0:
        raise ValueError("investment_horizon must be >= 0")

    age_score = _clamp(10.0 - (age_years - 30.0) * 9.0 / 40.0, 1.0, 10.0)
    horizon_score = _clamp(1.0 + horizon_years * 9.0 / 20.0, 1.0, 10.0)
    attitude_score = _attitude_component(risk_attitude)
    raw = (age_score + horizon_score + attitude_score) / 3.0
    return int(_clamp(float(_round_half_up(raw)), 1.0, 10.0))


def get_asset_allocation(risk_score, goal_type) -> dict:
    """Map a risk score and a goal to weights that sum to 1.0.

    Buckets, in order: US Equities, Int'l Equities, Bonds, Cash/Short-Term.
    Cash/Short-Term is short-term Treasuries.

    Short-horizon goals (implied horizon under 3 years) ignore ``risk_score``
    and return 100% Cash/Short-Term. Those ``goal_type`` values are:

    - house_purchase (also "house purchase", "house")
    - home_purchase (also "home")
    - down_payment
    - emergency_fund
    - short_term

    Longer goals use a glide path from conservative (score 1: 20% equities,
    80% bonds and cash) to aggressive (score 10: 85% equities, 15% bonds,
    no cash). Scores between those ends are the straight line from the old
    1–5 glide:

    - retirement
    - education
    - wealth
    - general

    Matching ignores case, spaces, hyphens, and underscores. ``risk_score``
    must be an integer from 1 to 10. A short-horizon goal does not use it to
    set the mix. Any other ``goal_type`` raises ValueError. Weights that do
    not sum to 1.0 raise ValueError.
    """
    goal = _normalize_goal(goal_type)
    if goal not in _SHORT_HORIZON_GOALS and goal not in _LONG_HORIZON_GOALS:
        short = ", ".join(sorted(_SHORT_HORIZON_GOALS))
        long = ", ".join(sorted(_LONG_HORIZON_GOALS))
        raise ValueError(
            "goal_type must be a short-horizon goal "
            f"({short}) or a long-horizon goal ({long})"
        )

    score = _as_float("risk_score", risk_score)
    if not score.is_integer():
        raise ValueError("risk_score must be an integer from 1 to 10")
    score_int = int(score)
    if score_int not in _GLIDE_PERCENT:
        raise ValueError("risk_score must be an integer from 1 to 10")
    if goal in _SHORT_HORIZON_GOALS:
        return _weights_from_percents((0, 0, 0, 100))
    return _weights_from_percents(_GLIDE_PERCENT[score_int])


def house_cash_reserve(current_assets, annual_income, savings_rate, house_years) -> tuple[float, float]:
    """Return ``(reserve_dollars, purchase_dollars)`` for a near-term house.

    The purchase is ``house_years`` of planned savings
    (``savings_rate * annual_income``). The reserve is that purchase held
    in cash today, capped at half of ``current_assets``, so the house goal
    does not force the rest of the portfolio into cash.
    """
    assets = _as_float("current_assets", current_assets)
    income = _as_float("annual_income", annual_income)
    rate = _as_float("savings_rate", savings_rate)
    years = _as_int("house_years", house_years, minimum=1)
    if assets < 0:
        raise ValueError("current_assets must be >= 0")
    if income < 0:
        raise ValueError("annual_income must be >= 0")
    if rate < 0.0 or rate > 1.0:
        raise ValueError("savings_rate must be a fraction from 0 to 1")
    purchase = rate * income * years
    reserve = min(assets * 0.5, purchase)
    return float(reserve), float(purchase)


def blend_cash_reserve(weights, reserve_fraction) -> dict:
    """Scale a mix down and hold ``reserve_fraction`` in Cash/Short-Term.

    ``reserve_fraction`` is in ``[0, 1)``. A value of 1 would replace the
    whole portfolio with cash and is rejected. The result sums to 1.0.
    """
    fraction = _as_float("reserve_fraction", reserve_fraction)
    if fraction < 0.0 or fraction >= 1.0:
        raise ValueError("reserve_fraction must be from 0 up to but not including 1")
    missing = [name for name in _BUCKETS if name not in weights]
    if missing:
        raise ValueError("weights must include every allocation bucket")
    invest = 1.0 - fraction
    blended = {name: invest * float(weights[name]) for name in _BUCKETS}
    blended["Cash/Short-Term"] += fraction
    blended["Cash/Short-Term"] += 1.0 - sum(blended.values())
    total = float(sum(blended.values()))
    if total != 1.0 or any(value < -1e-12 for value in blended.values()):
        raise ValueError(f"allocation weights must sum to 1.0 (got {total})")
    if blended["Cash/Short-Term"] < 0.0:
        blended["Cash/Short-Term"] = 0.0
    return blended


def run_wealth_projection(
    current_assets,
    annual_income,
    savings_rate,
    return_rate,
    inflation_rate,
    years,
    annual_spending,
    age=35,
    extra_outflows=None,
    retirement_year=None,
    retirement_drawdown=None,
    savings_growth_rate=0.0,
    retirement_return_rate=None,
    retirement_spending=None,
) -> pd.DataFrame:
    """Project accumulation and decumulation year by year.

    The frame has one row for year 0 plus one row per projected year, so
    ``len(frame) == years + 1``. Columns, in order: Year, Age, Portfolio
    Value, Contributions/Drawdowns.

    Year 0 is the starting point: Portfolio Value is ``current_assets``,
    Contributions/Drawdowns is 0, and Age is ``age`` (default 35). Each
    later row is an end-of-year result and Age is one year older.

    Income stays nominal. Before retirement, spending in year t is
    ``annual_spending * (1 + inflation_rate) ** (t - 1)``. The savings-rate
    percentage stays fixed. ``savings_0 = savings_rate * annual_income``
    is the starting dollar contribution, and while still saving
    ``savings_t = savings_0 * (1 + savings_growth_rate) ** (t - 1)``.
    A 1% growth rate raises that dollar amount, not the percentage.
    ``savings_growth_rate`` defaults to 0, which keeps the contribution flat.

    When income covers that year's spending, the contribution is planned
    savings, capped by the income left after spending. When inflation-grown
    spending exceeds income, it also exceeds savings, and the shortfall is
    a drawdown (a negative Contributions/Drawdowns).

    ``retirement_year``, when set, is the first year (1..years) of
    retirement spending. If ``retirement_spending`` is set, that dollar
    amount is the withdrawal target and the drawdown percent is not added
    to it. Otherwise the base is ``retirement_drawdown`` times the
    portfolio at the start of that year (the balance saved up to retirement
    age). That dollar amount is withdrawn in the retirement year and then
    inflated each following year through the end of the projection.
    The withdrawal comes out of the portfolio and is not offset by income.
    Planned savings, and savings growth, stop once retirement spending
    starts. If ``retirement_year`` is past ``years``, retirement simply
    does not fall inside this projection. Omit the retirement arguments for
    the original path.

    ``retirement_return_rate``, when set with a retirement year inside the
    projection, replaces ``return_rate`` from that year through the end.
    Omit it to keep one return for the whole path.

    ``Portfolio_t = Portfolio_{t-1} * (1 + return_rate) + cashflow_t``.
    The cash flow is applied at year-end and does not earn that year's
    return. A negative Portfolio Value means the illustrated plan ran out
    of money. ``years`` must be an integer >= 1. ``current_assets``,
    ``annual_income``, and ``annual_spending`` must be >= 0.

    ``extra_outflows`` maps a year in ``1..years`` to an additional
    withdrawal that year (positive dollars). It is applied with the other
    year-end cash flow, so a house purchase can show up without changing
    the savings rule. Omit it for the original projection.
    """
    assets = _as_float("current_assets", current_assets)
    income = _as_float("annual_income", annual_income)
    save_rate = _as_float("savings_rate", savings_rate)
    growth = _as_float("return_rate", return_rate)
    inflation = _as_float("inflation_rate", inflation_rate)
    spend = _as_float("annual_spending", annual_spending)
    start_age = _as_float("age", age)
    n_years = _as_int("years", years, minimum=1)

    if assets < 0:
        raise ValueError("current_assets must be >= 0")
    if income < 0:
        raise ValueError("annual_income must be >= 0")
    if spend < 0:
        raise ValueError("annual_spending must be >= 0")
    if start_age < 0:
        raise ValueError("age must be >= 0")
    if save_rate < 0.0 or save_rate > 1.0:
        raise ValueError("savings_rate must be a fraction from 0 to 1")
    if growth < -1.0:
        raise ValueError("return_rate must be >= -1")
    if inflation < -1.0:
        raise ValueError("inflation_rate must be >= -1")
    savings_growth = _as_float("savings_growth_rate", savings_growth_rate)
    if savings_growth < -1.0:
        raise ValueError("savings_growth_rate must be >= -1")

    outflows: dict[int, float] = {}
    if extra_outflows is not None:
        try:
            pairs = extra_outflows.items()
        except AttributeError as exc:
            raise ValueError("extra_outflows must map years to dollar amounts") from exc
        for year, amount in pairs:
            year_num = _as_int("extra_outflows year", year, minimum=1)
            dollars = _as_float("extra_outflows amount", amount)
            if dollars < 0.0:
                raise ValueError("extra_outflows amounts must be >= 0")
            if year_num > n_years:
                raise ValueError("extra_outflows year must fall within the projection")
            outflows[year_num] = dollars

    retire_at: int | None = None
    draw_rate = 0.0
    if retirement_year is not None:
        retire_at = _as_int("retirement_year", retirement_year, minimum=1)
        if retire_at > n_years:
            retire_at = None
        else:
            draw_rate = _as_float(
                "retirement_drawdown",
                0.0 if retirement_drawdown is None else retirement_drawdown,
            )
            if draw_rate < 0.0 or draw_rate > 1.0:
                raise ValueError("retirement_drawdown must be a fraction from 0 to 1")

    spending_target: float | None = None
    if retirement_spending is not None:
        spending_target = _as_float("retirement_spending", retirement_spending)
        if spending_target < 0.0:
            raise ValueError("retirement_spending must be >= 0")

    retirement_growth: float | None = None
    if retire_at is not None and retirement_return_rate is not None:
        retirement_growth = _as_float("retirement_return_rate", retirement_return_rate)
        if retirement_growth < -1.0:
            raise ValueError("retirement_return_rate must be >= -1")

    savings_0 = save_rate * income
    portfolio = assets
    values = [portfolio]
    cashflows = [0.0]

    retirement_base: float | None = None
    for year in range(1, n_years + 1):
        if retire_at is not None and year >= retire_at:
            if retirement_base is None:
                # A dollar target replaces the percent. The two are not added.
                if spending_target is not None:
                    retirement_base = spending_target
                else:
                    retirement_base = draw_rate * portfolio
            spending = retirement_base * (1.0 + inflation) ** (year - retire_at)
            # The retirement withdrawal comes out of the portfolio through
            # the last projected year. Income does not offset it.
            cashflow = -spending
        else:
            spending = spend * (1.0 + inflation) ** (year - 1)
            # Grow the dollar contribution. The savings-rate percentage stays fixed.
            planned_savings = savings_0 * (1.0 + savings_growth) ** (year - 1)
            if income >= spending:
                # Income covers spending, so contribute this year's savings,
                # but never more than what is left after spending.
                cashflow = min(planned_savings, income - spending)
            else:
                # Spending has grown past income and therefore past savings.
                cashflow = income - spending
        cashflow -= outflows.get(year, 0.0)
        year_return = retirement_growth if retirement_growth is not None and retire_at is not None and year >= retire_at else growth
        portfolio = portfolio * (1.0 + year_return) + cashflow
        values.append(portfolio)
        cashflows.append(cashflow)

    year_index = np.arange(n_years + 1, dtype=int)
    if start_age.is_integer():
        ages: np.ndarray = year_index + int(start_age)
    else:
        ages = year_index.astype(float) + start_age

    frame = pd.DataFrame(
        {
            "Year": year_index,
            "Age": ages,
            "Portfolio Value": np.asarray(values, dtype=float),
            "Contributions/Drawdowns": np.asarray(cashflows, dtype=float),
        }
    )
    expected = ["Year", "Age", "Portfolio Value", "Contributions/Drawdowns"]
    if list(frame.columns) != expected or len(frame) != n_years + 1:
        raise RuntimeError("projection frame does not match the year-0 convention")
    return frame


# Illustrative Monte Carlo. The seed is fixed so one set of inputs always
# draws the same paths. Volatility is annual noise around the projection's
# return, not a forecast of market risk.
MONTE_CARLO_PATHS = 500
MONTE_CARLO_SEED = 6580
MONTE_CARLO_VOLATILITY = 0.10
MONTE_CARLO_WORST_PERCENTILE = 10
MONTE_CARLO_MEDIAN_PERCENTILE = 50
MONTE_CARLO_BEST_PERCENTILE = 90


def run_monte_carlo(
    current_assets,
    annual_income,
    savings_rate,
    return_rate,
    inflation_rate,
    years,
    annual_spending,
    age=35,
    extra_outflows=None,
    retirement_year=None,
    retirement_drawdown=None,
    savings_growth_rate=0.0,
    retirement_return_rate=None,
    retirement_spending=None,
    n_paths=MONTE_CARLO_PATHS,
    volatility=MONTE_CARLO_VOLATILITY,
    seed=MONTE_CARLO_SEED,
) -> pd.DataFrame:
    """Project many noisy copies of :func:`run_wealth_projection`.

    Cash flows, retirement spending, savings growth, and any extra
    outflows follow that function. The only change is the return: each
    path and year draws an independent normal shock with mean 0 and
    standard deviation ``volatility``, adds it to that year's expected
    return (the pre-retirement return, or the post-retirement return once
    retirement spending has started), and floors the result at -100%.

    ``n_paths`` paths are drawn from ``numpy.random.default_rng(seed)``.
    The seed is fixed by default, so the same inputs rebuild the same paths.

    The frame has one row for year 0 plus one row per projected year.
    Columns, in order: Year, Age, Worst, Median, Best. At each age those
    three values are the 10th, 50th, and 90th percentiles of portfolio
    value across paths (NumPy's linear percentile). Worst is the 10th,
    median is the 50th, and best is the 90th. A percentile at one age is
    not the later life of the same simulated path.

    ``frame.attrs["retirement_confidence"]`` is the share of paths, from
    0 to 1, whose balance stays at or above zero at every year-end from
    the first retirement year through the end, after retirement spending
    is withdrawn. If retirement falls outside this projection, it is the
    share of paths with a positive balance at the final age.
    ``frame.attrs["confidence_covers_retirement"]`` is true when the
    retirement-window rule was used.
    """
    assets = _as_float("current_assets", current_assets)
    income = _as_float("annual_income", annual_income)
    save_rate = _as_float("savings_rate", savings_rate)
    growth = _as_float("return_rate", return_rate)
    inflation = _as_float("inflation_rate", inflation_rate)
    spend = _as_float("annual_spending", annual_spending)
    start_age = _as_float("age", age)
    n_years = _as_int("years", years, minimum=1)
    path_count = _as_int("n_paths", n_paths, minimum=1)
    noise = _as_float("volatility", volatility)
    draw_seed = _as_int("seed", seed, minimum=0)

    if assets < 0:
        raise ValueError("current_assets must be >= 0")
    if income < 0:
        raise ValueError("annual_income must be >= 0")
    if spend < 0:
        raise ValueError("annual_spending must be >= 0")
    if start_age < 0:
        raise ValueError("age must be >= 0")
    if save_rate < 0.0 or save_rate > 1.0:
        raise ValueError("savings_rate must be a fraction from 0 to 1")
    if growth < -1.0:
        raise ValueError("return_rate must be >= -1")
    if inflation < -1.0:
        raise ValueError("inflation_rate must be >= -1")
    if noise < 0.0:
        raise ValueError("volatility must be >= 0")
    savings_growth = _as_float("savings_growth_rate", savings_growth_rate)
    if savings_growth < -1.0:
        raise ValueError("savings_growth_rate must be >= -1")

    outflows: dict[int, float] = {}
    if extra_outflows is not None:
        try:
            pairs = extra_outflows.items()
        except AttributeError as exc:
            raise ValueError("extra_outflows must map years to dollar amounts") from exc
        for year, amount in pairs:
            year_num = _as_int("extra_outflows year", year, minimum=1)
            dollars = _as_float("extra_outflows amount", amount)
            if dollars < 0.0:
                raise ValueError("extra_outflows amounts must be >= 0")
            if year_num > n_years:
                raise ValueError("extra_outflows year must fall within the projection")
            outflows[year_num] = dollars

    retire_at: int | None = None
    draw_rate = 0.0
    if retirement_year is not None:
        retire_at = _as_int("retirement_year", retirement_year, minimum=1)
        if retire_at > n_years:
            retire_at = None
        else:
            draw_rate = _as_float(
                "retirement_drawdown",
                0.0 if retirement_drawdown is None else retirement_drawdown,
            )
            if draw_rate < 0.0 or draw_rate > 1.0:
                raise ValueError("retirement_drawdown must be a fraction from 0 to 1")

    spending_target: float | None = None
    if retirement_spending is not None:
        spending_target = _as_float("retirement_spending", retirement_spending)
        if spending_target < 0.0:
            raise ValueError("retirement_spending must be >= 0")

    retirement_growth: float | None = None
    if retire_at is not None and retirement_return_rate is not None:
        retirement_growth = _as_float("retirement_return_rate", retirement_return_rate)
        if retirement_growth < -1.0:
            raise ValueError("retirement_return_rate must be >= -1")

    rng = np.random.default_rng(draw_seed)
    shocks = rng.normal(0.0, noise, size=(n_years, path_count))
    expected = np.full(n_years, growth, dtype=float)
    if retire_at is not None and retirement_growth is not None:
        expected[retire_at - 1 :] = retirement_growth
    returns = expected[:, None] + shocks
    np.maximum(returns, -1.0, out=returns)

    savings_0 = save_rate * income
    portfolio = np.full(path_count, assets, dtype=float)
    values = np.empty((n_years + 1, path_count), dtype=float)
    values[0] = portfolio
    retirement_base: np.ndarray | float | None = None
    for year in range(1, n_years + 1):
        if retire_at is not None and year >= retire_at:
            if retirement_base is None:
                # A dollar target replaces the percent. The two are not added.
                if spending_target is not None:
                    retirement_base = spending_target
                else:
                    retirement_base = draw_rate * portfolio
            spending = retirement_base * (1.0 + inflation) ** (year - retire_at)
            # The retirement withdrawal comes out of the portfolio through
            # the last projected year. Income does not offset it.
            cashflow = -spending
        else:
            spending = spend * (1.0 + inflation) ** (year - 1)
            # Grow the dollar contribution. The savings-rate percentage stays fixed.
            planned_savings = savings_0 * (1.0 + savings_growth) ** (year - 1)
            if income >= spending:
                # Income covers spending, so contribute this year's savings,
                # but never more than what is left after spending.
                cashflow = min(planned_savings, income - spending)
            else:
                # Spending has grown past income and therefore past savings.
                cashflow = income - spending
        cashflow = cashflow - outflows.get(year, 0.0)
        portfolio = portfolio * (1.0 + returns[year - 1]) + cashflow
        values[year] = portfolio

    worst, median, best = np.percentile(
        values,
        [
            MONTE_CARLO_WORST_PERCENTILE,
            MONTE_CARLO_MEDIAN_PERCENTILE,
            MONTE_CARLO_BEST_PERCENTILE,
        ],
        axis=1,
    )
    year_index = np.arange(n_years + 1, dtype=int)
    if start_age.is_integer():
        ages: np.ndarray = year_index + int(start_age)
    else:
        ages = year_index.astype(float) + start_age

    frame = pd.DataFrame(
        {
            "Year": year_index,
            "Age": ages,
            "Worst": np.asarray(worst, dtype=float),
            "Median": np.asarray(median, dtype=float),
            "Best": np.asarray(best, dtype=float),
        }
    )
    expected_columns = ["Year", "Age", "Worst", "Median", "Best"]
    if list(frame.columns) != expected_columns or len(frame) != n_years + 1:
        raise RuntimeError("Monte Carlo frame does not match the year-0 convention")
    ordered = float(frame["Worst"].iloc[-1]) <= float(frame["Median"].iloc[-1]) <= float(frame["Best"].iloc[-1])
    if not ordered:
        raise RuntimeError("Monte Carlo percentiles are out of order")
    if retire_at is None:
        covered = values[-1] > 0.0
        covers_retirement = False
    else:
        covered = np.all(values[retire_at:] >= 0.0, axis=0)
        covers_retirement = True
    frame.attrs["retirement_confidence"] = float(np.mean(covered))
    frame.attrs["confidence_covers_retirement"] = covers_retirement
    return frame
