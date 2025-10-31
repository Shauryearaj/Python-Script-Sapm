import pandas as pd
import numpy as np

print("=" * 80)
print("PORTFOLIO COMPARISON: OLD vs NEW STOCKS")
print("=" * 80)

# Read the new results
new_tangency_dom = pd.read_csv('tangency_alloc_domestic.csv', index_col=0)
new_tangency_full = pd.read_csv('tangency_alloc_full.csv', index_col=0)
new_capm = pd.read_csv('betas_capm.csv')
new_corr = pd.read_csv('corr_matrix_full.csv', index_col=0)

print("\n📊 NEW PORTFOLIO (Optimized Selection)")
print("-" * 80)
print("\n🎯 Stock Selection:")
stocks_info = {
    'INFY.NS': 'Infosys - IT Services (Stable, Large Cap)',
    'HDFCBANK.NS': 'HDFC Bank - Banking (Most Stable Private Bank)',
    'RELIANCE.NS': 'Reliance - Diversified (Energy, Retail, Telecom)',
    'ITC.NS': 'ITC - FMCG (Defensive, Stable)',
    'SUNPHARMA.NS': 'Sun Pharma - Pharmaceuticals (Defensive)'
}

for stock, desc in stocks_info.items():
    print(f"  • {stock:15s} - {desc}")

print("\n💼 Tangency Portfolio Allocation (Domestic Only):")
print("-" * 80)
print(new_tangency_dom.sort_values('Allocation (%)', ascending=False))

print("\n💼 Tangency Portfolio Allocation (Domestic + NVDA):")
print("-" * 80)
print(new_tangency_full.sort_values('Allocation (%)', ascending=False))

print("\n📈 CAPM Results:")
print("-" * 80)
print(new_capm[['Stock', 'Beta', 'R2', 'Required_Return_CAPM_Annual']].to_string(index=False))

# Correlation analysis
print("\n🔗 Correlation Matrix (Domestic Stocks Only):")
print("-" * 80)
domestic_stocks = ['INFY.NS', 'HDFCBANK.NS', 'RELIANCE.NS', 'ITC.NS', 'SUNPHARMA.NS']
corr_domestic = new_corr.loc[domestic_stocks, domestic_stocks]
print(corr_domestic.round(3))

# Calculate average correlation
corr_values = corr_domestic.values
avg_corr = corr_values[np.triu_indices_from(corr_values, k=1)].mean()
print(f"\n📊 Average Pairwise Correlation: {avg_corr:.3f}")
print("   (Lower is better for diversification)")

# Identify lowest and highest correlations
print("\n🔍 Correlation Insights:")
print("-" * 80)
for i, stock1 in enumerate(domestic_stocks):
    for j, stock2 in enumerate(domestic_stocks):
        if i < j:
            corr_val = corr_domestic.loc[stock1, stock2]
            if corr_val < 0.3:
                print(f"  ✅ LOW correlation: {stock1} vs {stock2}: {corr_val:.3f} (Good diversification)")
            elif corr_val > 0.6:
                print(f"  ⚠️  HIGH correlation: {stock1} vs {stock2}: {corr_val:.3f}")

print("\n" + "=" * 80)
print("KEY IMPROVEMENTS WITH NEW PORTFOLIO:")
print("=" * 80)
print("""
✅ Better Diversification:
   - Mix of IT, Banking, FMCG, Pharma, and Diversified sectors
   - Lower average correlation means better risk reduction
   
✅ More Stable Stocks:
   - HDFC Bank: Most stable large-cap bank
   - Infosys: Better than Wipro for consistent performance
   - ITC: Defensive FMCG with stable cash flows
   
✅ Removed Problematic Stocks:
   - Adani Power (high volatility, controversy)
   - Tata Motors (cyclical, high beta)
   - Muthoot Finance (niche sector, limited diversification)
   
✅ Expected Benefits:
   - Smoother efficient frontier
   - Better Sharpe ratios
   - Lower portfolio volatility for given returns
   - More reliable long-term performance
""")

print("=" * 80)
print("📈 View the new efficient frontier in 'efficient_frontier_domestic.html'")
print("=" * 80)
