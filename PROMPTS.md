# Prompts and instructions

## 1. Streamlit app shell
Create a Streamlit application setup for a Robo-Advisor financial planning tool. Create a requirements.txt with streamlit, plotly, pandas, and numpy. Create an app.py with a sidebar for user inputs and a main dashboard panel with tabs for Portfolio Recommendation, Projections, and Preset Scenarios. Add a title and subtitle.

## 2. Allocation and projection engine
Create engine.py to handle financial allocation and projection logic:
1. calculate_risk_score(age, risk_attitude, investment_horizon): returns a risk score from 1 (Conservative) to 5 (Aggressive).
2. get_asset_allocation(risk_score, goal_type): maps risk score and horizon to US Equities, Int'l Equities, Bonds, and Cash/Short-Term. If the horizon is under 3 years (for example a house purchase), force 100% Cash/Short-Term Treasuries.
3. run_wealth_projection(current_assets, annual_income, savings_rate, return_rate, inflation_rate, years, annual_spending): year-by-year accumulation and decumulation. Return a pandas DataFrame with Year, Age, Portfolio Value, and Contributions/Drawdowns.

## 3. Sidebar inputs and charts
Collect demographics (age, current assets, expected income, present savings rate, future savings rate), goals and horizon (Retirement, House, College, and timeline in years), and risk tolerance (1–5). Render a donut of the recommended allocation and an area/line chart of projected portfolio growth and retirement spending drawdowns.

## 4. Three assignment presets
Sidebar dropdown or buttons that fill:
1. 30-year-old saver ($10k assets, $80k income, 15% savings) buying a house in 2 years and retiring in 35 years.
2. 55-year-old retirement investor ($200k assets, $120k income, 20% savings) retiring in 10 years.
3. 70-year-old retiree ($2.0M assets, 4% spending draw = $80k/yr).

## 5. Split the projection charts
Split projected portfolio value and contributions/drawdowns into two separate graphs.

## 6. Two goals for the 30-year-old
House in 2 years does not force the whole portfolio into cash. Hold a cash reserve for the house. Invest the remainder on the retirement allocation. Retirement horizon for this case is 30 years.

## 7. Life expectancy and drawdown
Life expectancy defaults to 95 and is adjustable from 70 to 100. Retirement drawdown defaults to 4% of assets at retirement and is adjustable from 0% to 10%. Both chart age axes extend to life expectancy.

## 8. Inflation and savings growth
Add an inflation slider so spending growth can change with the inflation assumption. Future savings rate was display-only, so replace it with a savings growth rate. A 1% growth rate means the dollar amount of savings grows 1% each year until retirement. It does not mean the savings rate goes from 15% to 16% to 17%.

## 9. Pre-retirement and post-retirement risk
Split risk tolerance into pre-retirement (mix until retirement age) and post-retirement (more conservative reallocation, default 1 or 2 out of 5, but the user may select an aggressive mix). The recommended mix section shows both mixes and a pie chart for each.

## 10. Align the mix tiles
The pre-retirement pie sat higher because the post-retirement caption was three lines and the pre-retirement caption was two. Give the captions equal height so the pies line up.
