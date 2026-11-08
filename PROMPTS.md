# Prompts and instructions

## 1. Streamlit app shell

"Create a Streamlit application setup for a Robo-Advisor financial planning tool. Create a requirements.txt with streamlit, plotly, pandas, and numpy. Create an app.py with a sidebar for user inputs and a main dashboard panel with tabs for 'Portfolio Recommendation', 'Projections', and 'Preset Scenarios'. Add a title and subtitle."

## 2. Allocation and projection engine

"Create engine.py to handle financial allocation and projection logic for the robo-advisor:
1. calculate_risk_score(age, risk_attitude, investment_horizon): Returns a risk score from 1 (Conservative) to 5 (Aggressive).
2. get_asset_allocation(risk_score, goal_type): Maps risk score and horizon to asset buckets (e.g., US Equities, Int'l Equities, Bonds, Cash/Short-Term). If the horizon is < 3 years (e.g., house purchase), force allocation into 100% Cash/Short-Term Treasuries.
3. run_wealth_projection(current_assets, annual_income, savings_rate, return_rate, inflation_rate, years, annual_spending): Simulates year-by-year accumulation and decumulation net worth trajectory. Return a pandas DataFrame with Year, Age, Portfolio Value, and Contributions/Drawdowns."

## 3. Sidebar inputs and charts

"Update app.py to collect all required assignment inputs:
- Demographics: Age, Current Assets ($), Expected Income ($), Present Savings Rate (%), Future Savings Rate (%).
- Goals & Horizon: Goal type (Retirement, House, College), Goal timeline (years).
- Risk Tolerance: Slider (1-5) or radio choices assessing loss tolerance.

Render two main Plotly visualizations:
1. A Donut Chart showing recommended asset allocation breakdown.
2. An Area/Line Chart showing projected portfolio growth over time and retirement spending drawdowns."

## 4. Three assignment presets

"Add a sidebar dropdown or preset buttons in app.py to automatically fill inputs for the 3 required assignment test cases:
1. 30-year-old saver ($10k assets, $80k income, 15% savings rate) buying a house in 2 years and retiring in 35 years.
2. 55-year-old retirement investor ($200k assets, $120k income, 20% savings rate) retiring in 10 years.
3. 70-year-old retiree ($2.0M assets, 4% spending draw = $80k/yr)."

## 5. Split the projection charts

"Edit the graphics to split the projected portfolio value and the contribution/drawdown into two separate graphs. Can we consider how to add two goals? For instance, the 30 year old saver has a goal to buy a house in 2 years, but also has a second goal of retirement in 35 years."

## 6. Two goals for the 30-year-old

"Please write in the clean approach for the two goal scenario for the 30 year old whose first goal is to buy a house in two years and second goal is to retire in 30 years."

## 7. Life expectancy and drawdown

"Lets add additional functionality:
1. Life expectancy field that defaults to 95 but is adjustable and ranges from 70 to 100.
2. A retirement drawdown field that defaults to 4% of assets at retirement age but is adjustable between 0% to 10%

How would you consider adding additional features? Such as tax implications regarding whether assets are in 401k, roth IRA, or taxable brokerage. How martial status impacts savings, spending, and tax. How dependents impact savings, spending, and tax."

## 8. Age axis to life expectancy

"I would like the age axis of portfolio value over time and contributions and drawdowns to extend to life expectancy."

## 9. Inflation and savings growth

"Please add sliders for inflation so that a user can project spending growth under different inflation assumptions. Does the engine use the "Future savings rate" in any calculations? If not, please replace that slider with a slider that allows a user to choose a savings growth rate, so if a user chooses 1% that means that savings grow 1% each year until retirement."

## 10. Savings growth means dollars

"Just to clarify, a 1% savings growth rate would mean that the dollar amount of savings grows at 1% each year, it would not mean that the savings rate grows from 15% to 16% in year 1, 16% to 17% in year 2. That would result in an unrealistic growth assumption for the savings rate."

## 11. Pre-retirement and post-retirement risk

"Can we split the risk tolerance into pre retirement and post retirement. Pre retirement impacts portfolio composition up to the retirement age, where post retirement reallocates the portfolio to be more conservative in retirement. The recommended mix section should show both mixes and pie charts for both mixes. A user should be allowed to select a aggressive portfolio mix for post retirement, but it should default to a more conservative risk tolerance score (a 1 or 2 out of 5)."

## 12. Align the mix tiles

"The spacing of the pre-retirement mix and post-reitrement mix pie charts is slightly off. The pre-retirement mix sits a little higher because the post-retirement mix text is three lines instead of 2 lines. Align these tiles please."
