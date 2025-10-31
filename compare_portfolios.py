import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize as sc_minimize
import plotly.graph_objects as go
import datetime as dt

# Configuration
RISK_FREE_ANNUAL = 0.06865552301
START_DATE = dt.datetime(2024, 4, 1)
END_DATE = dt.datetime(2025, 3, 31)
INDEX = '^NSEI'

# OLD Portfolio
OLD_STOCKS = ['WIPRO.NS', 'MUTHOOTFIN.NS', 'ADANIPOWER.NS', 'TATAMOTORS.NS', 'SUNPHARMA.NS']

# NEW Portfolio
NEW_STOCKS = ['INFY.NS', 'HDFCBANK.NS', 'RELIANCE.NS', 'ITC.NS', 'SUNPHARMA.NS']

print("=" * 80)
print("COMPARING OLD vs NEW PORTFOLIO EFFICIENT FRONTIERS")
print("=" * 80)

def fetch_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        if 'Adj Close' in data.columns.levels[0]:
            data = data['Adj Close']
        elif 'Close' in data.columns.levels[0]:
            data = data['Close']
        else:
            data = data.xs('Close', axis=1, level=0, drop_level=True)
    else:
        if 'Adj Close' in data.columns:
            data = data['Adj Close']
        elif 'Close' in data.columns:
            data = data['Close']
    return data.ffill().dropna()

def portfolio_performance(weights, mean_returns, cov_matrix):
    port_ret = np.dot(weights, mean_returns) * 252
    port_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
    return port_ret, port_std

def negative_sharpe(weights, mean_returns, cov_matrix, rf_annual):
    p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
    return -((p_ret - rf_annual) / p_std)

def max_sharpe(mean_returns, cov_matrix, rf_annual):
    num_assets = len(mean_returns)
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1},)
    init = num_assets * [1.0 / num_assets]
    mean_excess = mean_returns - (rf_annual / 252)
    result = sc_minimize(negative_sharpe, init, args=(mean_excess, cov_matrix, rf_annual),
                         method='SLSQP', bounds=bounds, constraints=constraints)
    return result

def efficient_frontier_points(mean_returns, cov_matrix, points=100):
    mu_daily = mean_returns
    min_r, max_r = mu_daily.min(), mu_daily.max()
    target_returns_daily = np.linspace(min_r, max_r, points)
    frontier = []
    bounds = tuple((0, 1) for _ in range(len(mean_returns)))
    
    for r in target_returns_daily:
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x, mu=mu_daily, targ=r: np.dot(x, mu) - targ}
        )
        init = len(mean_returns) * [1.0 / len(mean_returns)]
        opt = sc_minimize(lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
                          init, method='SLSQP', bounds=bounds, constraints=constraints)
        if opt.success:
            frontier.append((opt.fun * np.sqrt(252), r * 252))
    return frontier

# Download data for both portfolios
print("\n📥 Downloading data for OLD portfolio...")
old_prices = fetch_data(OLD_STOCKS + [INDEX], START_DATE, END_DATE)
old_returns = old_prices.pct_change().dropna()

print("📥 Downloading data for NEW portfolio...")
new_prices = fetch_data(NEW_STOCKS + [INDEX], START_DATE, END_DATE)
new_returns = new_prices.pct_change().dropna()

# Analyze OLD Portfolio
print("\n" + "=" * 80)
print("OLD PORTFOLIO ANALYSIS")
print("=" * 80)
old_mean = old_returns[OLD_STOCKS].mean()
old_cov = old_returns[OLD_STOCKS].cov()
old_corr = old_returns[OLD_STOCKS].corr()

print("\n📊 Individual Stock Performance (Annualized):")
for stock in OLD_STOCKS:
    ann_ret = old_returns[stock].mean() * 252
    ann_vol = old_returns[stock].std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    print(f"  {stock:20s}: Return={ann_ret:7.2%}, Vol={ann_vol:7.2%}, Sharpe={sharpe:.3f}")

old_corr_vals = old_corr.values[np.triu_indices_from(old_corr.values, k=1)]
print(f"\n🔗 Average Correlation: {old_corr_vals.mean():.3f}")

old_tangency = max_sharpe(old_mean, old_cov, RISK_FREE_ANNUAL)
old_tang_ret, old_tang_std = portfolio_performance(old_tangency.x, old_mean, old_cov)
old_sharpe = (old_tang_ret - RISK_FREE_ANNUAL) / old_tang_std

print(f"\n🎯 Tangency Portfolio:")
print(f"   Return: {old_tang_ret:.2%}")
print(f"   Volatility: {old_tang_std:.2%}")
print(f"   Sharpe Ratio: {old_sharpe:.3f}")

# Analyze NEW Portfolio
print("\n" + "=" * 80)
print("NEW PORTFOLIO ANALYSIS")
print("=" * 80)
new_mean = new_returns[NEW_STOCKS].mean()
new_cov = new_returns[NEW_STOCKS].cov()
new_corr = new_returns[NEW_STOCKS].corr()

print("\n📊 Individual Stock Performance (Annualized):")
for stock in NEW_STOCKS:
    ann_ret = new_returns[stock].mean() * 252
    ann_vol = new_returns[stock].std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    print(f"  {stock:20s}: Return={ann_ret:7.2%}, Vol={ann_vol:7.2%}, Sharpe={sharpe:.3f}")

new_corr_vals = new_corr.values[np.triu_indices_from(new_corr.values, k=1)]
print(f"\n🔗 Average Correlation: {new_corr_vals.mean():.3f}")

new_tangency = max_sharpe(new_mean, new_cov, RISK_FREE_ANNUAL)
new_tang_ret, new_tang_std = portfolio_performance(new_tangency.x, new_mean, new_cov)
new_sharpe = (new_tang_ret - RISK_FREE_ANNUAL) / new_tang_std

print(f"\n🎯 Tangency Portfolio:")
print(f"   Return: {new_tang_ret:.2%}")
print(f"   Volatility: {new_tang_std:.2%}")
print(f"   Sharpe Ratio: {new_sharpe:.3f}")

# Comparison Summary
print("\n" + "=" * 80)
print("COMPARISON SUMMARY")
print("=" * 80)

print(f"\n📊 Average Correlation:")
print(f"   OLD: {old_corr_vals.mean():.3f}")
print(f"   NEW: {new_corr_vals.mean():.3f}")
print(f"   Change: {new_corr_vals.mean() - old_corr_vals.mean():.3f} {'✅ (Better diversification)' if new_corr_vals.mean() < old_corr_vals.mean() else '❌'}")

print(f"\n🎯 Tangency Portfolio Sharpe Ratio:")
print(f"   OLD: {old_sharpe:.3f}")
print(f"   NEW: {new_sharpe:.3f}")
print(f"   Change: {new_sharpe - old_sharpe:+.3f} {'✅ (Better)' if new_sharpe > old_sharpe else '❌'}")

print(f"\n📈 Tangency Portfolio Return:")
print(f"   OLD: {old_tang_ret:.2%}")
print(f"   NEW: {new_tang_ret:.2%}")
print(f"   Change: {(new_tang_ret - old_tang_ret)*100:+.2f}% {'✅ (Better)' if new_tang_ret > old_tang_ret else '❌'}")

print(f"\n📉 Tangency Portfolio Volatility:")
print(f"   OLD: {old_tang_std:.2%}")
print(f"   NEW: {new_tang_std:.2%}")
print(f"   Change: {(new_tang_std - old_tang_std)*100:+.2f}% {'✅ (Lower risk)' if new_tang_std < old_tang_std else '❌'}")

# Generate efficient frontiers
print("\n📊 Generating efficient frontiers...")
old_frontier = efficient_frontier_points(old_mean, old_cov, points=50)
new_frontier = efficient_frontier_points(new_mean, new_cov, points=50)

# Create comparison plot
fig = go.Figure()

# Old frontier
old_x = [pt[0] * 100 for pt in old_frontier]
old_y = [pt[1] * 100 for pt in old_frontier]
fig.add_trace(go.Scatter(
    x=old_x, y=old_y,
    mode='lines',
    name='OLD Portfolio Frontier',
    line=dict(color='red', width=3, dash='dash'),
    hovertemplate='<b>OLD Frontier</b><br>Vol: %{x:.2f}%<br>Ret: %{y:.2f}%<extra></extra>'
))

# New frontier
new_x = [pt[0] * 100 for pt in new_frontier]
new_y = [pt[1] * 100 for pt in new_frontier]
fig.add_trace(go.Scatter(
    x=new_x, y=new_y,
    mode='lines',
    name='NEW Portfolio Frontier',
    line=dict(color='green', width=3),
    hovertemplate='<b>NEW Frontier</b><br>Vol: %{x:.2f}%<br>Ret: %{y:.2f}%<extra></extra>'
))

# Old tangency
fig.add_trace(go.Scatter(
    x=[old_tang_std * 100], y=[old_tang_ret * 100],
    mode='markers',
    name='OLD Tangency',
    marker=dict(color='red', size=15, symbol='star'),
    hovertemplate=f'<b>OLD Tangency</b><br>Vol: {old_tang_std*100:.2f}%<br>Ret: {old_tang_ret*100:.2f}%<br>Sharpe: {old_sharpe:.3f}<extra></extra>'
))

# New tangency
fig.add_trace(go.Scatter(
    x=[new_tang_std * 100], y=[new_tang_ret * 100],
    mode='markers',
    name='NEW Tangency',
    marker=dict(color='green', size=15, symbol='star'),
    hovertemplate=f'<b>NEW Tangency</b><br>Vol: {new_tang_std*100:.2f}%<br>Ret: {new_tang_ret*100:.2f}%<br>Sharpe: {new_sharpe:.3f}<extra></extra>'
))

# Old CML
fig.add_trace(go.Scatter(
    x=[0, old_tang_std * 100],
    y=[RISK_FREE_ANNUAL * 100, old_tang_ret * 100],
    mode='lines',
    name='OLD CML',
    line=dict(color='red', width=2, dash='dot'),
    showlegend=True
))

# New CML
fig.add_trace(go.Scatter(
    x=[0, new_tang_std * 100],
    y=[RISK_FREE_ANNUAL * 100, new_tang_ret * 100],
    mode='lines',
    name='NEW CML',
    line=dict(color='green', width=2, dash='dot'),
    showlegend=True
))

fig.update_layout(
    title='Efficient Frontier Comparison: OLD vs NEW Portfolio',
    xaxis_title='Annualized Volatility (%)',
    yaxis_title='Annualized Return (%)',
    hovermode='closest',
    width=1000,
    height=700,
    template='plotly_white',
    legend=dict(x=0.02, y=0.98)
)

fig.write_html('comparison_efficient_frontier.html')
print("\n✅ Comparison plot saved to 'comparison_efficient_frontier.html'")

print("\n" + "=" * 80)
print("FINAL VERDICT")
print("=" * 80)

improvements = 0
if new_corr_vals.mean() < old_corr_vals.mean():
    improvements += 1
if new_sharpe > old_sharpe:
    improvements += 1
if new_tang_ret > old_tang_ret:
    improvements += 1
if new_tang_std < old_tang_std:
    improvements += 1

print(f"\n🏆 Improvements: {improvements}/4 metrics")

if improvements >= 3:
    print("\n✅✅✅ NEW portfolio is SIGNIFICANTLY BETTER!")
elif improvements >= 2:
    print("\n✅ NEW portfolio shows IMPROVEMENT")
else:
    print("\n⚠️  Results are MIXED - consider further optimization")

print("\n" + "=" * 80)
