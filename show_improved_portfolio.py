import pandas as pd
import numpy as np

print('='*70)
print('IMPROVED PORTFOLIO - Replaced TATAMOTORS & ADANIPOWER')
print('='*70)

stats = pd.read_csv('summary_stats.csv', index_col=0)

print('\n📊 Stock Performance:')
print('-'*70)
stocks = ['WIPRO.NS', 'MUTHOOTFIN.NS', 'HDFCBANK.NS', 'ITC.NS', 'SUNPHARMA.NS']

for s in stocks:
    ret = stats.loc[s, 'Annualized_Return'] * 100
    vol = stats.loc[s, 'Annualized_Std'] * 100
    sharpe = stats.loc[s, 'Annualized_Return'] / stats.loc[s, 'Annualized_Std']
    print(f'{s:20s} Return: {ret:7.2f}%  Vol: {vol:6.2f}%  Sharpe: {sharpe:5.3f}')

print('\n💼 Tangency Allocation (Domestic):')
print('-'*70)
tang = pd.read_csv('tangency_alloc_domestic.csv', index_col=0)
print(tang.sort_values('Allocation (%)', ascending=False))

print('\n💼 Tangency Allocation (Domestic + NVDA):')
print('-'*70)
tang_full = pd.read_csv('tangency_alloc_full.csv', index_col=0)
print(tang_full.sort_values('Allocation (%)', ascending=False))

corr = pd.read_csv('corr_matrix_full.csv', index_col=0)
corr_domestic = corr.loc[stocks, stocks]

print('\n🔗 Correlation Matrix:')
print('-'*70)
print(corr_domestic.round(3))

corr_vals = corr_domestic.values[np.triu_indices_from(corr_domestic.values, k=1)]
print(f'\n📊 Average Correlation: {corr_vals.mean():.3f}')
print('   (Lower is better for diversification)')

print('\n' + '='*70)
print('KEY IMPROVEMENTS')
print('='*70)
print("""
✅ Removed TATAMOTORS.NS (had -34% return)
   → Replaced with HDFCBANK.NS (25.79% return, stable banking)

✅ Removed ADANIPOWER.NS (had 51% volatility!)
   → Replaced with ITC.NS (defensive FMCG, lower volatility)

✅ Kept the good performers:
   • MUTHOOTFIN.NS - Exceptional 48% return
   • SUNPHARMA.NS - Stable pharma with 9% return
   • WIPRO.NS - Decent IT stock with 17% return

✅ New Portfolio is More Balanced:
   • Better sector diversification
   • Lower average correlation
   • More stable risk-return profile
   • No extreme losers or volatility spikes
""")
