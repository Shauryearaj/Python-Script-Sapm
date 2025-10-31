import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize as sc_minimize
import plotly.graph_objects as go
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
# IT Services, NBFC/Finance, FMCG, Pharmaceuticals, Diversified Conglomerate
STOCKS = ['INFY.NS', 'MUTHOOTFIN.NS', 'ITC.NS', 'SUNPHARMA.NS', 'RELIANCE.NS']
INDEX = '^NSEI'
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
nvda_in_inr = (nvda_fx[INTL] * nvda_fx[USDINR]).rename('NVDA_INR')

returns_domestic_only = domestic_prices.pct_change().dropna()
returns_nvda = nvda_in_inr.pct_change().dropna()
returns_full = returns_domestic_only.join(returns_nvda, how='inner')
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

def negative_sharpe(weights, mean_returns, cov_matrix, rf_annual):
    p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
    return -((p_ret - rf_annual) / p_std)

def max_sharpe(mean_returns, cov_matrix, rf_annual, allow_short=False):
    num_assets = len(mean_returns)
    bounds = tuple(((-1, 1) if allow_short else (0, 1)) for _ in range(num_assets))
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1},)
    init = num_assets * [1.0 / num_assets]

    result = sc_minimize(negative_sharpe, init, args=(mean_returns, cov_matrix, rf_annual),
                         method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"Max Sharpe optimization failed: {result.message}")
    return result

def min_variance(mean_returns, cov_matrix, allow_short=False):
    num_assets = len(mean_returns)
    bounds = tuple(((-1, 1) if allow_short else (0, 1)) for _ in range(num_assets))
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1},)
    init = num_assets * [1.0 / num_assets]
    result = sc_minimize(lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))), init,
                         method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"Min variance optimization failed: {result.message}")
    return result

def efficient_frontier_points(mean_returns, cov_matrix, points=100, allow_short=False):
    mu_daily = mean_returns
    min_r, max_r = mu_daily.min(), mu_daily.max()
    target_returns_daily = np.linspace(min_r, max_r, points)
    frontier = []
    bounds = tuple(((-1, 1) if allow_short else (0, 1)) for _ in range(len(mean_returns)))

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

def save_allocations(result, assets, filename):
    alloc = pd.DataFrame(result.x, index=assets, columns=['Allocation'])
    alloc['Allocation (%)'] = alloc['Allocation'] * 100
    alloc.to_csv(filename)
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
    
    # Use historical mean returns for optimization (more realistic diversification)
    mean_hist_daily = returns_domestic_only[STOCKS].mean()

    # STEP 3: Domestic
    print('\n-- Step 3: Domestic portfolio optimization --')
    assets_domestic = STOCKS.copy()
    cov_dom = returns_domestic_only[assets_domestic].cov()

    tangency_dom = max_sharpe(mean_hist_daily, cov_dom, rf, allow_short=False)
    minvol_dom = min_variance(mean_hist_daily, cov_dom, allow_short=False)
    eff_dom = efficient_frontier_points(mean_hist_daily, cov_dom, points=100, allow_short=False)

    save_allocations(tangency_dom, assets_domestic, 'tangency_alloc_domestic.csv')
    save_allocations(minvol_dom, assets_domestic, 'minvol_alloc_domestic.csv')
    plot_efficient_frontier(eff_dom, tangency_dom, mean_hist_daily, cov_dom, rf,
                            'Efficient Frontier: Domestic Stocks Only', 'efficient_frontier_domestic.html')

    # STEP 4: Full portfolio (Historical means for all)
    print('\n-- Step 4: Domestic + NVDA_INR portfolio optimization --')
    assets_full = STOCKS + ['NVDA_INR']
    mean_full_daily = returns_full[assets_full].mean()
    cov_full = returns_full[assets_full].cov()

    tangency_full = max_sharpe(mean_full_daily, cov_full, rf, allow_short=False)
    minvol_full = min_variance(mean_full_daily, cov_full, allow_short=False)
    eff_full = efficient_frontier_points(mean_full_daily, cov_full, points=100, allow_short=False)

    save_allocations(tangency_full, assets_full, 'tangency_alloc_full.csv')
    save_allocations(minvol_full, assets_full, 'minvol_alloc_full.csv')
    plot_efficient_frontier(eff_full, tangency_full, mean_full_daily, cov_full, rf,
                            'Efficient Frontier: Domestic + NVDA_INR', 'efficient_frontier_full.html')

    print('\nCompleted. Files saved: summary_stats.csv, cov_matrix_full.csv, corr_matrix_full.csv, '
          'prices_adj_close.csv, daily_returns.csv, tangency/minvol allocations, efficient frontier plots, betas_capm.csv')

    print('\nTangency (Domestic) allocations:')
    print(pd.read_csv('tangency_alloc_domestic.csv', index_col=0))
    print('\nTangency (Full) allocations:')
    print(pd.read_csv('tangency_alloc_full.csv', index_col=0))
    print('\nCAPM results:')
    print(capm_df)
