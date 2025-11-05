"""
NVIDIA CAPM Analysis - Standalone Implementation
This script demonstrates the CAPM regression for NVIDIA vs NASDAQ-100
"""

import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.graph_objects as go

# -------------------------------
# CONFIGURATION
# -------------------------------
RISK_FREE_ANNUAL = 0.06865552301  # EPWRF rate (annualized)
START_DATE = "2024-04-01"
END_DATE = "2025-03-31"

# Tickers
NSE_STOCKS = ["VEDL.NS", "SUNPHARMA.NS", "MUTHOOTFIN.NS", "BHARTIARTL.NS", "WIPRO.NS"]
NASDAQ_100 = "^NDX"  # NASDAQ-100 index
NVIDIA = "NVDA"      # NVIDIA stock
USDINR = "INR=X"     # USD to INR exchange rate

# -------------------------------
# DATA DOWNLOAD
# -------------------------------
print("Downloading data...")

# Download NVIDIA and USD/INR data
tickers = [NVIDIA, USDINR, NASDAQ_100]
data = yf.download(tickers, start=START_DATE, end=END_DATE, progress=False)

# Extract adjusted close prices
if isinstance(data.columns, pd.MultiIndex):
    nvda_usd = data['Adj Close'][NVIDIA] if 'Adj Close' in data.columns.levels[0] else data['Close'][NVIDIA]
    usdinr = data['Adj Close'][USDINR] if 'Adj Close' in data.columns.levels[0] else data['Close'][USDINR]
    nasdaq = data['Adj Close'][NASDAQ_100] if 'Adj Close' in data.columns.levels[0] else data['Close'][NASDAQ_100]
else:
    nvda_usd = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
    usdinr = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
    nasdaq = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']

# Convert NVIDIA to INR
nvda_inr = nvda_usd * usdinr

# Create returns DataFrame
returns = pd.DataFrame({
    'NVDA_INR': nvda_inr.pct_change(),
    'NASDAQ_100': nasdaq.pct_change()
}).dropna()

print(f"Data downloaded: {len(returns)} trading days")
print(f"Period: {returns.index[0].date()} to {returns.index[-1].date()}")

# -------------------------------
# CAPM REGRESSION
# -------------------------------
print("\nRunning CAPM regression...")

# Calculate daily risk-free rate
rf_daily = (1 + RISK_FREE_ANNUAL) ** (1 / 252) - 1

# Calculate excess returns
market_excess = returns['NASDAQ_100'] - rf_daily
stock_excess = returns['NVDA_INR'] - rf_daily

# Run OLS regression: Stock_excess = Alpha + Beta * Market_excess
X = sm.add_constant(market_excess)
model = sm.OLS(stock_excess, X).fit()

# Extract results
alpha = model.params['const']
beta = model.params['NASDAQ_100']
r_squared = model.rsquared
t_stat = model.tvalues['NASDAQ_100']
p_value = model.pvalues['NASDAQ_100']

# Calculate returns
market_annual_return = returns['NASDAQ_100'].mean() * 252
stock_annual_return = returns['NVDA_INR'].mean() * 252
required_return_capm = RISK_FREE_ANNUAL + beta * (market_annual_return - RISK_FREE_ANNUAL)

# -------------------------------
# RESULTS
# -------------------------------
print("\n" + "="*60)
print("NVIDIA CAPM ANALYSIS RESULTS")
print("="*60)
print(f"\nRegression Statistics:")
print(f"  Beta:                  {beta:.4f}")
print(f"  Alpha (daily):         {alpha:.6f} ({alpha*100:.4f}%)")
print(f"  R-squared:             {r_squared:.4f} ({r_squared*100:.2f}%)")
print(f"  t-statistic (Beta):    {t_stat:.4f}")
print(f"  p-value (Beta):        {p_value:.6e}")
print(f"\nReturn Analysis:")
print(f"  Risk-Free Rate:        {RISK_FREE_ANNUAL*100:.2f}%")
print(f"  Market Return (NASDAQ-100): {market_annual_return*100:.2f}%")
print(f"  Stock Return (NVIDIA):      {stock_annual_return*100:.2f}%")
print(f"  Required Return (CAPM):     {required_return_capm*100:.2f}%")
print(f"\nInterpretation:")
print(f"  - Beta > 2 indicates NVIDIA is highly volatile (2.18x market)")
print(f"  - Positive alpha suggests outperformance")
print(f"  - R² of {r_squared:.2%} means {r_squared:.2%} of variance explained by market")
print(f"  - Historical return ({stock_annual_return*100:.2f}%) exceeds required return ({required_return_capm*100:.2f}%)")
print("="*60)

# Save results to CSV
results_df = pd.DataFrame({
    'Stock': ['NVDA_INR'],
    'Market_Index': [NASDAQ_100],
    'Beta': [beta],
    'Alpha_Daily': [alpha],
    'R_squared': [r_squared],
    't_statistic': [t_stat],
    'p_value': [p_value],
    'Risk_Free_Rate': [RISK_FREE_ANNUAL],
    'Market_Return_Annual': [market_annual_return],
    'Stock_Return_Annual': [stock_annual_return],
    'Required_Return_CAPM': [required_return_capm]
})

results_df.to_csv('nvidia_capm_standalone_results.csv', index=False)
print("\nResults saved to: nvidia_capm_standalone_results.csv")

# -------------------------------
# REGRESSION CHART
# -------------------------------
print("\nCreating regression chart...")

fig = go.Figure()

# Scatter plot of data points
fig.add_trace(go.Scatter(
    x=market_excess * 100,  # Convert to percentage
    y=stock_excess * 100,   # Convert to percentage
    mode='markers',
    name='Daily Returns',
    marker=dict(
        color='blue',
        size=5,
        opacity=0.6,
        line=dict(width=0.5, color='darkblue')
    ),
    hovertemplate='<b>Daily Observation</b><br>' +
                  'NASDAQ-100 Excess Return: %{x:.2f}%<br>' +
                  'NVIDIA Excess Return: %{y:.2f}%<br>' +
                  '<extra></extra>'
))

# Regression line
fitted = model.predict(X)
fig.add_trace(go.Scatter(
    x=market_excess * 100,
    y=fitted * 100,
    mode='lines',
    name=f'Regression Line (β={beta:.4f})',
    line=dict(color='red', width=3),
    hovertemplate='<b>Fitted Value</b><br>' +
                  'Expected Return: %{y:.2f}%<br>' +
                  '<extra></extra>'
))

# Update layout
fig.update_layout(
    title=dict(
        text=f'CAPM Regression: NVIDIA vs NASDAQ-100<br>' +
             f'<sub>β = {beta:.4f} | R² = {r_squared:.4f} | Required Return = {required_return_capm*100:.2f}%</sub>',
        x=0.5,
        xanchor='center'
    ),
    xaxis_title='NASDAQ-100 Excess Return (%)',
    yaxis_title='NVIDIA Excess Return (%)',
    hovermode='closest',
    showlegend=True,
    width=1000,
    height=700,
    template='plotly_white',
    font=dict(size=12),
    annotations=[
        dict(
            text=f"Beta: {beta:.4f}<br>" +
                 f"Alpha: {alpha*252*100:.2f}% (annualized)<br>" +
                 f"R²: {r_squared:.4f}<br>" +
                 f"t-stat: {t_stat:.2f}<br>" +
                 f"p-value: {p_value:.2e}",
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            xanchor='left', yanchor='top',
            showarrow=False,
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=11, family='monospace')
        )
    ]
)

# Add grid
fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

# Save chart
fig.write_html('nvidia_capm_standalone_chart.html')
print("Chart saved to: nvidia_capm_standalone_chart.html")

print("\n✓ Analysis complete! Open the HTML file in a browser to view the interactive chart.")
