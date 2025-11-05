import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize as sc_minimize
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import datetime as dt
import statsmodels.api as sm

# -------------------------------
# CONFIGURATION
# -------------------------------
RISK_FREE_ANNUAL = 0.06865552301  # EPWRF rate (annualized)
RISK_FREE_DAILY = (1 + RISK_FREE_ANNUAL) ** (1 / 252) - 1
START_DATE = dt.datetime(2024, 4, 1)
END_DATE = dt.datetime(2025, 3, 31)

# Optimized stock selection with SECTOR DIVERSIFICATION
# Each stock from a DIFFERENT sector for maximum diversification
# Mining/Metals, Pharmaceuticals, NBFC/Finance, Telecom, IT Services
STOCKS = ['VEDL.NS', 'SUNPHARMA.NS', 'MUTHOOTFIN.NS', 'BHARTIARTL.NS', 'WIPRO.NS']
INDEX = '^NSEI'  # NIFTY 50 for domestic stocks
NASDAQ_INDEX = '^NDX'  # NASDAQ-100 for international stocks
INTL = 'NVDA'
USDINR = 'INR=X'

# -------------------------------
# DATA DOWNLOAD AND PREPROCESSING
# -------------------------------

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

domestic_prices = fetch_data(STOCKS + [INDEX], START_DATE, END_DATE)
nvda_fx = fetch_data([INTL, USDINR], START_DATE, END_DATE)
nasdaq_data = fetch_data([NASDAQ_INDEX], START_DATE, END_DATE)
nvda_in_inr = (nvda_fx[INTL] * nvda_fx[USDINR]).rename('NVDA_INR')

returns_domestic_only = domestic_prices.pct_change().dropna()
returns_nvda = nvda_in_inr.pct_change().dropna()
returns_nasdaq = nasdaq_data.pct_change().dropna()
returns_full = returns_domestic_only.join(returns_nvda, how='inner')
returns_full = returns_full.join(returns_nasdaq, how='inner')
returns_domestic_only = returns_domestic_only.loc[returns_full.index]

# -------------------------------
# STATISTICAL CALCULATIONS
# -------------------------------

def summarize_returns(returns_df):
    """Calculate summary statistics for returns."""
    if returns_df.empty:
        print("Warning: Cannot summarize an empty DataFrame.")
        return pd.DataFrame()
    
    summary = pd.DataFrame({
        'Mean_Daily_Return': returns_df.mean(),
        'Variance': returns_df.var(),
        'Std_Dev': returns_df.std()
    })
    # Annualized statistics (simple annualization for mean returns)
    summary['Annualized_Return'] = returns_df.mean() * 252
    summary['Annualized_Std'] = summary['Std_Dev'] * np.sqrt(252)
    return summary

summary_stats = summarize_returns(returns_full)
cov_matrix_full = returns_full.cov()
corr_matrix_full = returns_full.corr()

summary_stats.to_csv('summary_stats.csv')
cov_matrix_full.to_csv('cov_matrix_full.csv')
corr_matrix_full.to_csv('corr_matrix_full.csv')
(domestic_prices.join(nvda_in_inr)).to_csv('prices_adj_close.csv')
returns_full.to_csv('daily_returns.csv')

# -------------------------------
# PORTFOLIO OPTIMIZATION UTILITIES
# -------------------------------

def portfolio_performance(weights, mean_returns, cov_matrix):
    port_ret = np.dot(weights, mean_returns) * 252
    port_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
    return port_ret, port_std

def negative_sharpe(weights, mean_returns, cov_matrix, rf_annual, l2_reg=0.0):
    """Negative Sharpe ratio with optional L2 regularization on weights.

    l2_reg: coefficient for penalty term sum(weights^2). Encourages spread when > 0.
    """
    p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
    # Avoid division by zero
    if p_std == 0:
        sharpe = 0.0
    else:
        sharpe = (p_ret - rf_annual) / p_std
    reg = l2_reg * np.sum(np.square(weights))
    return -(sharpe) + reg

def max_sharpe(mean_returns, cov_matrix, rf_annual, allow_short=False, max_weight=1.0, l2_reg=0.0):
    """Find the max Sharpe ratio portfolio.

    Parameters:
    - allow_short: if True, allow weights in [-1,1]
    - max_weight: cap on each asset weight (use 1.0 for no cap)
    - l2_reg: coefficient for L2 penalty on weights to encourage diversification
    """
    num_assets = len(mean_returns)
    if allow_short:
        bounds = tuple(((-1, 1)) for _ in range(num_assets))
    else:
        # Ensure max_weight is at least 1/num_assets to permit feasible allocations
        if max_weight * num_assets < 1 - 1e-12:
            raise ValueError(f"max_weight too small to allow sum-to-1 across {num_assets} assets")
        bounds = tuple(((0, max_weight)) for _ in range(num_assets))
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1},)
    init = num_assets * [1.0 / num_assets]

    result = sc_minimize(negative_sharpe, init, args=(mean_returns, cov_matrix, rf_annual, l2_reg),
                         method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"Max Sharpe optimization failed: {result.message}")
    return result

def min_variance(mean_returns, cov_matrix, allow_short=False, max_weight=1.0):
    """Minimize portfolio variance with optional per-asset cap.

    max_weight: cap on each asset weight (1.0 for no cap)
    """
    num_assets = len(mean_returns)
    if allow_short:
        bounds = tuple(((-1, 1)) for _ in range(num_assets))
    else:
        if max_weight * num_assets < 1 - 1e-12:
            raise ValueError(f"max_weight too small to allow sum-to-1 across {num_assets} assets")
        bounds = tuple(((0, max_weight)) for _ in range(num_assets))
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1},)
    init = num_assets * [1.0 / num_assets]
    result = sc_minimize(lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))), init,
                         method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"Min variance optimization failed: {result.message}")
    return result

def efficient_frontier_points(mean_returns, cov_matrix, points=100, allow_short=False, max_weight=1.0):
    """Compute points on the efficient frontier with optional per-asset cap.

    max_weight: cap on each asset (1.0 for no cap)
    """
    mu_daily = mean_returns
    min_r, max_r = mu_daily.min(), mu_daily.max()
    target_returns_daily = np.linspace(min_r, max_r, points)
    frontier = []
    # bounds consistent with cap and shorting
    if allow_short:
        bounds = tuple(((-1, 1)) for _ in range(len(mean_returns)))
    else:
        bounds = tuple(((0, max_weight)) for _ in range(len(mean_returns)))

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


def efficient_frontier_points_daily(mean_returns, cov_matrix, points=100, allow_short=False):
    """Compute efficient frontier points returning daily std and daily returns.

    Returns two arrays: optimal_risks (daily std dev) and target_returns (daily mean returns)
    """
    mu_daily = mean_returns
    min_r, max_r = mu_daily.min(), mu_daily.max()
    target_returns_daily = np.linspace(min_r, max_r, points)
    optimal_risks = []

    # bounds (no shorting assumed)
    if allow_short:
        bounds = tuple(((-1, 1)) for _ in range(len(mean_returns)))
    else:
        bounds = tuple(((0, 1)) for _ in range(len(mean_returns)))

    for r in target_returns_daily:
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x, mu=mu_daily, targ=r: np.dot(x, mu) - targ}
        )
        init = len(mean_returns) * [1.0 / len(mean_returns)]
        opt = sc_minimize(lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
                          init, method='SLSQP', bounds=bounds, constraints=constraints)
        if opt.success:
            # opt.fun is the daily std dev
            optimal_risks.append(opt.fun)
        else:
            optimal_risks.append(np.nan)

    return np.array(optimal_risks), np.array(target_returns_daily)


def efficient_frontier_solutions(mean_returns, cov_matrix, points=100, allow_short=False):
    """Compute efficient frontier solutions and return list of solution dicts.

    Each entry is either None (optimization failed) or a dict with keys:
    - weights: numpy array of daily weights
    - std_annual: annualized std dev
    - ret_annual: annualized return
    - opt: the raw optimization result
    """
    mu_daily = mean_returns
    min_r, max_r = mu_daily.min(), mu_daily.max()
    target_returns_daily = np.linspace(min_r, max_r, points)
    solutions = []

    # bounds (no shorting assumed)
    if allow_short:
        bounds = tuple(((-1, 1)) for _ in range(len(mean_returns)))
    else:
        bounds = tuple(((0, 1)) for _ in range(len(mean_returns)))

    for r in target_returns_daily:
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x, mu=mu_daily, targ=r: np.dot(x, mu) - targ}
        )
        init = len(mean_returns) * [1.0 / len(mean_returns)]
        opt = sc_minimize(lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
                          init, method='SLSQP', bounds=bounds, constraints=constraints)
        if opt.success:
            std_annual = opt.fun * np.sqrt(252)
            ret_annual = r * 252
            solutions.append({'weights': opt.x, 'std_annual': std_annual, 'ret_annual': ret_annual, 'opt': opt})
        else:
            solutions.append(None)
    return solutions


def plot_frontier_matplotlib(optimal_risks, target_returns, all_portfolios_df, tangency_portfolio, stock_returns, avg_daily_return_stocks, daily_risk_free_rate, stock_tickers, title, filename):
    """Plot efficient frontier using matplotlib with Monte Carlo scatter and tangency marker.

    optimal_risks: array of daily std devs (x)
    target_returns: array of daily returns (y)
    all_portfolios_df: DataFrame with columns ['Return','Risk','Sharpe', <tickers...>] using daily returns
    tangency_portfolio: Series or dict containing 'Risk' and 'Return' keys (daily)
    stock_returns: DataFrame of individual stock daily returns
    avg_daily_return_stocks: Series of mean daily returns
    stock_tickers: list of tickers
    """
    plt.figure(figsize=(12, 8))

    # Plot the smooth efficient frontier curve (x=optimal_risks, y=target_returns)
    plt.plot(optimal_risks, target_returns, linestyle='-', color='blue', linewidth=3, label='Efficient Frontier Curve')

    # Monte Carlo scatter
    plt.scatter(all_portfolios_df['Risk'], all_portfolios_df['Return'], c=all_portfolios_df['Sharpe'], cmap='viridis', s=10, alpha=0.3, label='Random Portfolios')
    plt.colorbar(label='Sharpe Ratio')

    # Tangency portfolio
    # If tangency_portfolio is a SimpleResult-like object with .x, compute its risk/return
    if hasattr(tangency_portfolio, 'x'):
        w = np.array(tangency_portfolio.x)
        tang_ret = np.dot(w, avg_daily_return_stocks)
        tang_risk = np.sqrt(np.dot(w.T, np.dot(stock_returns.cov().values, w)))
    else:
        tang_risk = tangency_portfolio['Risk']
        tang_ret = tangency_portfolio['Return']

    plt.scatter(tang_risk, tang_ret, c='red', marker='*', s=300, label='Tangency Portfolio', zorder=5)

    # Risk-free point
    plt.scatter(0, daily_risk_free_rate, c='green', marker='o', s=200, label='Risk-Free Rate', zorder=5)

    # Individual stocks
    plt.scatter(stock_returns.std(), avg_daily_return_stocks, marker='X', color='orange', s=150, label='Individual Stocks', zorder=5)
    for i, txt in enumerate(stock_tickers):
        plt.annotate(txt.replace('.NS',''), (stock_returns.std().iloc[i], avg_daily_return_stocks.iloc[i]), xytext=(5,0), textcoords='offset points')

    plt.title(title, fontsize=16)
    plt.xlabel('Volatility (Daily Std Dev)', fontsize=12)
    plt.ylabel('Expected Daily Return', fontsize=12)
    plt.legend(loc='upper left', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(filename, bbox_inches='tight')
    print(f"Saved matplotlib efficient frontier to {filename}")

def save_allocations(result, assets, filename):
    """Save allocations to CSV and return a DataFrame.

    The CSV is written using 4 decimal places by default to make allocations
    readable. The returned DataFrame retains numeric values for further
    programmatic use.
    """
    alloc = pd.DataFrame(result.x, index=assets, columns=['Allocation'])
    alloc['Allocation (%)'] = alloc['Allocation'] * 100
    # Write CSV with 4 decimal places for easier reading (percent column will
    # also be formatted to 4 decimals). Keep numeric values in the DataFrame.
    alloc.to_csv(filename, float_format='%.4f')
    return alloc

# -------------------------------
# PLOTTING UTILITIES
# -------------------------------

def plot_efficient_frontier(eff_points, tangency_result, mean_returns, cov_matrix, rf_annual, title, filename):
    # Note: mean_returns here are DAILY returns
    tang_ret, tang_std = portfolio_performance(tangency_result.x, mean_returns, cov_matrix)
    x = [pt[0] * 100 for pt in eff_points]
    y = [pt[1] * 100 for pt in eff_points]
    
    # Generate random portfolios for visualization
    num_portfolios = 5000
    results = np.zeros((4, num_portfolios))
    np.random.seed(42)
    
    for i in range(num_portfolios):
        # Generate random weights
        weights = np.random.random(len(mean_returns))
        weights /= np.sum(weights)
        
        # Calculate portfolio metrics using daily returns
        portfolio_return, portfolio_std = portfolio_performance(weights, mean_returns, cov_matrix)
        sharpe_ratio = (portfolio_return - rf_annual) / portfolio_std
        
        # Store results
        results[0, i] = portfolio_std * 100  # Annualized std (%)
        results[1, i] = portfolio_return * 100  # Annualized return (%)
        results[2, i] = sharpe_ratio
        results[3, i] = portfolio_return  # For color coding
    
    # Calculate individual asset risk-return
    individual_assets = []
    for i, asset in enumerate(mean_returns.index):
        # mean_returns are daily, so annualize them
        asset_return = mean_returns.iloc[i] * 252 * 100
        asset_std = np.sqrt(cov_matrix.iloc[i, i]) * np.sqrt(252) * 100
        individual_assets.append({
            'name': asset,
            'return': asset_return,
            'std': asset_std
        })
    
    # Create figure
    fig = go.Figure()
    
    # Add random portfolios scatter plot
    fig.add_trace(go.Scatter(
        x=results[0, :],
        y=results[1, :],
        mode='markers',
        name='Random Portfolios',
        marker=dict(
            size=5,
            color=results[2, :],  # Color by Sharpe ratio
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Sharpe<br>Ratio"),
            opacity=0.5
        ),
        hovertemplate='<b>Random Portfolio</b><br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Add efficient frontier line AND points
    fig.add_trace(go.Scatter(
        x=x, 
        y=y, 
        mode='lines+markers',  # Show both line and points
        name='Efficient Frontier', 
        line=dict(color='black', width=3),
        marker=dict(color='black', size=4, symbol='circle'),
        hovertemplate='<b>Efficient Frontier Point</b><br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Add a separate trace to show the computation detail
    print(f"   Efficient frontier computed with {len(x)} points")
    
    # Add tangency portfolio
    fig.add_trace(go.Scatter(
        x=[tang_std * 100], 
        y=[tang_ret * 100],
        mode='markers', 
        name='Tangency Portfolio', 
        marker=dict(color='red', size=15, symbol='star'),
        hovertemplate='<b>Tangency Portfolio</b><br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Add individual assets
    fig.add_trace(go.Scatter(
        x=[a['std'] for a in individual_assets],
        y=[a['return'] for a in individual_assets],
        mode='markers+text',
        name='Individual Assets',
        marker=dict(color='orange', size=12, symbol='diamond'),
        text=[a['name'] for a in individual_assets],
        textposition='top center',
        hovertemplate='<b>%{text}</b><br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Add Capital Market Line (CML)
    fig.add_trace(go.Scatter(
        x=[0, tang_std * 100], 
        y=[rf_annual * 100, tang_ret * 100],
        mode='lines', 
        name='Capital Market Line', 
        line=dict(color='green', width=2, dash='dash'),
        hovertemplate='<b>CML</b><br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        title=title,
        xaxis_title='Annualized Volatility (%)',
        yaxis_title='Annualized Return (%)',
        hovermode='closest',
        showlegend=True,
        width=1000,
        height=700,
        template='plotly_white',
        annotations=[
            dict(
                text=f"Efficient Frontier: {len(x)} optimized portfolios<br>" +
                     f"Random Portfolios: {num_portfolios} simulations<br>" +
                     "Hover over points to see details",
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                xanchor='left', yanchor='top',
                showarrow=False,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='black',
                borderwidth=1,
                font=dict(size=10)
            )
        ]
    )
    
    # Removed write_image call - requires kaleido package
    # Install with: pip install kaleido
    # fig.write_image(filename.replace('.html', '.png'))
    fig.write_html(filename)
    print(f"Saved plot to {filename}")

# -------------------------------
# CAPM / BETAS
# -------------------------------

def compute_betas_and_capm(returns_df, market_ticker, rf_annual):
    results = []
    rf_daily = (1 + rf_annual) ** (1 / 252) - 1
    market_excess = returns_df[market_ticker] - rf_daily

    for stock in STOCKS:
        stock_excess = returns_df[stock] - rf_daily
        X = sm.add_constant(market_excess)
        model = sm.OLS(stock_excess, X).fit()
        alpha = model.params['const']
        beta = model.params[market_ticker]
        market_ann = returns_df[market_ticker].mean() * 252
        req_return = rf_annual + beta * (market_ann - rf_annual)

        results.append({
            'Stock': stock,
            'Alpha_Daily': alpha,
            'Beta': beta,
            'R2': model.rsquared,
            't_beta': model.tvalues[market_ticker],
            'Required_Return_CAPM_Annual': req_return
        })

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=market_excess, y=stock_excess, mode='markers', name='Data'))
        fitted = model.predict(X)
        fig.add_trace(go.Scatter(x=market_excess, y=fitted, mode='lines', name='Fit', line=dict(color='red')))
        fig.update_layout(title=f'CAPM Regression: {stock}',
                          xaxis_title='Market Excess Return (daily)',
                          yaxis_title=f'{stock} Excess Return (daily)')
        # Removed write_image call - requires kaleido package
        # fig.write_image(f'{stock}_capm_regression.png')
        fig.write_html(f'{stock}_capm_regression.html')

    df = pd.DataFrame(results)
    df.to_csv('betas_capm.csv', index=False)
    return df

def compute_intl_capm(returns_df, stock_ticker, market_ticker, rf_annual):
    """Compute CAPM for international stock (NVIDIA) against NASDAQ-100 index.
    
    Parameters:
    - returns_df: DataFrame with returns (must contain stock_ticker and market_ticker)
    - stock_ticker: ticker symbol for the stock (e.g., 'NVDA_INR')
    - market_ticker: ticker symbol for the market index (e.g., '^NDX')
    - rf_annual: annual risk-free rate
    
    Returns:
    - Dictionary with CAPM results
    """
    rf_daily = (1 + rf_annual) ** (1 / 252) - 1
    
    # Calculate excess returns
    market_excess = returns_df[market_ticker] - rf_daily
    stock_excess = returns_df[stock_ticker] - rf_daily
    
    # Run OLS regression
    X = sm.add_constant(market_excess)
    model = sm.OLS(stock_excess, X).fit()
    
    alpha = model.params['const']
    beta = model.params[market_ticker]
    market_ann = returns_df[market_ticker].mean() * 252
    req_return = rf_annual + beta * (market_ann - rf_annual)
    
    results = {
        'Stock': stock_ticker,
        'Market_Index': market_ticker,
        'Alpha_Daily': alpha,
        'Beta': beta,
        'R2': model.rsquared,
        't_beta': model.tvalues[market_ticker],
        'p_value_beta': model.pvalues[market_ticker],
        'Market_Return_Annual': market_ann,
        'Required_Return_CAPM_Annual': req_return,
        'Stock_Mean_Return_Annual': returns_df[stock_ticker].mean() * 252
    }
    
    # Create regression plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=market_excess, 
        y=stock_excess, 
        mode='markers', 
        name='Data Points',
        marker=dict(color='blue', size=5, opacity=0.6),
        hovertemplate='Market Excess: %{x:.4f}<br>Stock Excess: %{y:.4f}<extra></extra>'
    ))
    
    fitted = model.predict(X)
    fig.add_trace(go.Scatter(
        x=market_excess, 
        y=fitted, 
        mode='lines', 
        name='Regression Line', 
        line=dict(color='red', width=2),
        hovertemplate='Fitted: %{y:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f'CAPM Regression: {stock_ticker} vs {market_ticker}<br>' +
              f'Beta = {beta:.4f}, R² = {model.rsquared:.4f}, Required Return = {req_return*100:.2f}%',
        xaxis_title=f'{market_ticker} Excess Return (daily)',
        yaxis_title=f'{stock_ticker} Excess Return (daily)',
        hovermode='closest',
        showlegend=True,
        width=1000,
        height=600,
        template='plotly_white'
    )
    
    fig.write_html(f'{stock_ticker}_{market_ticker.replace("^", "")}_capm_regression.html')
    print(f"Saved CAPM regression plot for {stock_ticker} vs {market_ticker}")
    
    return results

# -------------------------------
# MAIN EXECUTION
# -------------------------------

if __name__ == '__main__':
    print('Starting SAPM portfolio analysis (Assignment period: 2024-04-01 to 2025-03-31).')
    rf = RISK_FREE_ANNUAL

    # Step 5 first, to use CAPM expected returns later
    capm_df = compute_betas_and_capm(returns_full, INDEX, rf)
    capm_expected = dict(zip(capm_df['Stock'], capm_df['Required_Return_CAPM_Annual']))
    mean_capm_annual = pd.Series([capm_expected[s] for s in STOCKS], index=STOCKS)
    
    # Compute CAPM for NVIDIA against NASDAQ-100
    print('\n-- Computing CAPM for NVIDIA vs NASDAQ-100 --')
    nvda_capm_results = compute_intl_capm(returns_full, 'NVDA_INR', NASDAQ_INDEX, rf)
    
    # Display NVIDIA CAPM results
    print('\nNVIDIA CAPM Analysis Results:')
    print(f"Stock: {nvda_capm_results['Stock']}")
    print(f"Market Index: {nvda_capm_results['Market_Index']}")
    print(f"Beta: {nvda_capm_results['Beta']:.4f}")
    print(f"Alpha (Daily): {nvda_capm_results['Alpha_Daily']:.6f}")
    print(f"R-squared: {nvda_capm_results['R2']:.4f}")
    print(f"t-statistic (Beta): {nvda_capm_results['t_beta']:.4f}")
    print(f"p-value (Beta): {nvda_capm_results['p_value_beta']:.6f}")
    print(f"Market Annual Return: {nvda_capm_results['Market_Return_Annual']*100:.2f}%")
    print(f"Stock Historical Annual Return: {nvda_capm_results['Stock_Mean_Return_Annual']*100:.2f}%")
    print(f"Required Return (CAPM): {nvda_capm_results['Required_Return_CAPM_Annual']*100:.2f}%")
    
    # Save NVIDIA CAPM results to CSV
    nvda_capm_df = pd.DataFrame([nvda_capm_results])
    nvda_capm_df.to_csv('nvda_capm_results.csv', index=False)
    print('\nNVIDIA CAPM results saved to nvda_capm_results.csv')
    
    # Use historical mean returns for optimization (more realistic diversification)
    mean_hist_daily = returns_domestic_only[STOCKS].mean()

    # STEP 3: Domestic
    print('\n-- Step 3: Domestic portfolio optimization --')
    assets_domestic = STOCKS.copy()
    cov_dom = returns_domestic_only[assets_domestic].cov()

    # --- Use Monte Carlo to find a diversified tangency portfolio, then build
    # the efficient frontier by solving the "min variance subject to target
    # return" problem (classic Markowitz). This mirrors the sample code.

    num_assets = len(assets_domestic)
    monte_carlo_count = 50000  # increased to 50k as requested
    results = np.zeros((3, monte_carlo_count))
    weights_record = []

    print(f"Running Monte Carlo ({monte_carlo_count} portfolios) to find a good tangency guess for domestic...")
    np.random.seed(42)
    for i in range(monte_carlo_count):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        weights_record.append(weights)
        p_return = np.dot(weights, mean_hist_daily)
        p_variance = np.dot(weights.T, np.dot(cov_dom, weights))
        p_std_dev = np.sqrt(p_variance)
        # use daily risk-free rate for Sharpe on daily returns
        sharpe_ratio = (p_return - RISK_FREE_DAILY) / p_std_dev if p_std_dev > 0 else 0.0
        results[0, i] = p_return
        results[1, i] = p_std_dev
        results[2, i] = sharpe_ratio

    results_df = pd.DataFrame(results.T, columns=['Return', 'Risk', 'Sharpe'])
    weights_df = pd.DataFrame(weights_record, columns=assets_domestic)
    all_portfolios_dom = pd.concat([results_df, weights_df], axis=1)

    # Tangency from Monte Carlo (best Sharpe among random portfolios)
    max_sharpe_idx = all_portfolios_dom['Sharpe'].idxmax()
    tangency_weights_dom = all_portfolios_dom.loc[max_sharpe_idx, assets_domestic].values

    # Simple result-like object so existing save/plot code can be reused
    class SimpleResult:
        def __init__(self, x):
            self.x = np.array(x)

    tangency_dom = SimpleResult(tangency_weights_dom)

    # Build smooth efficient frontier by solving min risk subject to target returns
    eff_dom = efficient_frontier_points(mean_hist_daily, cov_dom, points=100, allow_short=False, max_weight=1.0)
    # Also compute daily frontier points and save a matplotlib plot using those points
    opt_risks_dom_daily, targ_rets_dom_daily = efficient_frontier_points_daily(mean_hist_daily, cov_dom, points=100, allow_short=False)
    plot_frontier_matplotlib(opt_risks_dom_daily, targ_rets_dom_daily, all_portfolios_dom, tangency_dom, returns_domestic_only[assets_domestic], mean_hist_daily, RISK_FREE_DAILY, assets_domestic, 'Efficient Frontier (daily) - Domestic', 'efficient_frontier_domestic.png')

    # Save allocations (saved CSVs use 4 decimal places)
    tangency_dom_alloc = save_allocations(tangency_dom, assets_domestic, 'tangency_alloc_domestic.csv')
    # Also compute min-variance (no cap) for reference
    minvol_dom = min_variance(mean_hist_daily, cov_dom, allow_short=False, max_weight=1.0)
    minvol_dom_alloc = save_allocations(minvol_dom, assets_domestic, 'minvol_alloc_domestic.csv')

    plot_efficient_frontier(eff_dom, tangency_dom, mean_hist_daily, cov_dom, rf,
                            'Efficient Frontier: Domestic Stocks Only', 'efficient_frontier_domestic.html')

    # STEP 4: Full portfolio (Historical means for all)
    print('\n-- Step 4: Domestic + NVDA_INR portfolio optimization --')
    assets_full = STOCKS + ['NVDA_INR']
    mean_full_daily = returns_full[assets_full].mean()
    cov_full = returns_full[assets_full].cov()

    # Repeat Monte Carlo + target-return frontier for the full portfolio (include NVDA_INR)
    num_assets_full = len(assets_full)
    results = np.zeros((3, monte_carlo_count))
    weights_record = []

    print(f"Running Monte Carlo ({monte_carlo_count} portfolios) to find a good tangency guess for full portfolio...")
    np.random.seed(43)
    for i in range(monte_carlo_count):
        weights = np.random.random(num_assets_full)
        weights /= np.sum(weights)
        weights_record.append(weights)
        p_return = np.dot(weights, mean_full_daily)
        p_variance = np.dot(weights.T, np.dot(cov_full, weights))
        p_std_dev = np.sqrt(p_variance)
        sharpe_ratio = (p_return - RISK_FREE_DAILY) / p_std_dev if p_std_dev > 0 else 0.0
        results[0, i] = p_return
        results[1, i] = p_std_dev
        results[2, i] = sharpe_ratio

    results_df = pd.DataFrame(results.T, columns=['Return', 'Risk', 'Sharpe'])
    weights_df = pd.DataFrame(weights_record, columns=assets_full)
    all_portfolios_full = pd.concat([results_df, weights_df], axis=1)

    # Tangency from Monte Carlo (best Sharpe among random portfolios)
    max_sharpe_idx = all_portfolios_full['Sharpe'].idxmax()
    tangency_weights_full = all_portfolios_full.loc[max_sharpe_idx, assets_full].values
    tangency_full = SimpleResult(tangency_weights_full)

    eff_full = efficient_frontier_points(mean_full_daily, cov_full, points=100, allow_short=False, max_weight=1.0)
    opt_risks_full_daily, targ_rets_full_daily = efficient_frontier_points_daily(mean_full_daily, cov_full, points=100, allow_short=False)
    plot_frontier_matplotlib(opt_risks_full_daily, targ_rets_full_daily, all_portfolios_full, tangency_full, returns_full[assets_full], mean_full_daily, RISK_FREE_DAILY, assets_full, 'Efficient Frontier (daily) - Full', 'efficient_frontier_full.png')

    tangency_full_alloc = save_allocations(tangency_full, assets_full, 'tangency_alloc_full.csv')
    minvol_full = min_variance(mean_full_daily, cov_full, allow_short=False, max_weight=1.0)
    minvol_full_alloc = save_allocations(minvol_full, assets_full, 'minvol_alloc_full.csv')
    plot_efficient_frontier(eff_full, tangency_full, mean_full_daily, cov_full, rf,
                            'Efficient Frontier: Domestic + NVDA_INR', 'efficient_frontier_full.html')

    print('\nCompleted. Files saved: summary_stats.csv, cov_matrix_full.csv, corr_matrix_full.csv, '
          'prices_adj_close.csv, daily_returns.csv, tangency/minvol allocations, efficient frontier plots, betas_capm.csv')

    # Print allocations with 4 decimal places for readability
    print('\nTangency (Domestic) allocations (Allocation in fraction and %):')
    # Show both fraction and percent with 4 decimal places
    df_dom_display = tangency_dom_alloc.copy()
    df_dom_display['Allocation'] = df_dom_display['Allocation'].apply(lambda x: f"{x:.4f}")
    df_dom_display['Allocation (%)'] = df_dom_display['Allocation (%)'].apply(lambda x: f"{x:.4f}%")
    print(df_dom_display)

    print('\nTangency (Full) allocations (Allocation in fraction and %):')
    df_full_display = tangency_full_alloc.copy()
    df_full_display['Allocation'] = df_full_display['Allocation'].apply(lambda x: f"{x:.4f}")
    df_full_display['Allocation (%)'] = df_full_display['Allocation (%)'].apply(lambda x: f"{x:.4f}%")
    print(df_full_display)
    print('\nCAPM results:')
    print(capm_df)
