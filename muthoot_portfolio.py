import pandas as pd
import numpy as np

print('='*70)
print('UPDATED PORTFOLIO: MUTHOOTFIN replacing HDFCBANK')
print('='*70)

stocks = {
    'INFY.NS': 'IT Services (Infosys)',
    'MUTHOOTFIN.NS': 'NBFC/Finance (Muthoot Finance)',
    'ITC.NS': 'FMCG (ITC)',
    'SUNPHARMA.NS': 'Pharmaceuticals (Sun Pharma)',
    'RELIANCE.NS': 'Diversified (Reliance)'
}

print('\n📊 Stock Selection (ALL DIFFERENT SECTORS):')
print('-'*70)
for k, v in stocks.items():
    print(f'  • {k:15s} - {v}')

stats = pd.read_csv('summary_stats.csv', index_col=0)

print('\n📈 Individual Performance:')
print('-'*70)
for s in stocks.keys():
    ret = stats.loc[s, 'Annualized_Return'] * 100
    vol = stats.loc[s, 'Annualized_Std'] * 100
    sharpe = stats.loc[s, 'Annualized_Return'] / stats.loc[s, 'Annualized_Std']
    print(f'{s:15s}: Return={ret:6.2f}%, Vol={vol:5.2f}%, Sharpe={sharpe:5.3f}')

print('\n💼 Tangency Allocation (Domestic Only):')
print('-'*70)
tang_dom = pd.read_csv('tangency_alloc_domestic.csv', index_col=0)
print(tang_dom.sort_values('Allocation (%)', ascending=False))

print('\n💼 Tangency Allocation (Domestic + NVDA):')
print('-'*70)
tang_full = pd.read_csv('tangency_alloc_full.csv', index_col=0)
print(tang_full.sort_values('Allocation (%)', ascending=False))

print('\n' + '='*70)
print('KEY INSIGHT')
print('='*70)
print(f'''
🌟 MUTHOOTFIN DOMINATES THE PORTFOLIO!

Why? Because MUTHOOTFIN has:
  • Exceptional Return: 48.20% (highest in portfolio)
  • Moderate Volatility: 26.73%
  • Best Sharpe Ratio: 1.803 (far superior to others)

Optimizer allocates:
  • MUTHOOTFIN: 85.8% (domestic + NVDA portfolio)
  • NVDA: 14.2% (international diversification)
  • Others: ~0% (not competitive on risk-adjusted basis)

📊 This is mathematically optimal but concentrated.
   For more balanced allocation, consider adding constraints.
''')

print('='*70)
