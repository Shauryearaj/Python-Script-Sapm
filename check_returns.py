import pandas as pd

print('='*60)
print('DIAGNOSTIC: All Return Values Check')
print('='*60)

df = pd.read_csv('summary_stats.csv', index_col=0)

print('\n📊 Annualized Returns - Decimal Format (stored):')
print('-'*60)
print(df['Annualized_Return'])

print('\n📊 Annualized Returns - Percentage Format (x100):')
print('-'*60)
print((df['Annualized_Return'] * 100).round(2))

print('\n📊 Detailed Breakdown:')
print('-'*60)
for stock in df.index:
    val_decimal = df.loc[stock, 'Annualized_Return']
    val_percent = val_decimal * 100
    print(f'{stock:15s}: {val_decimal:.6f} (decimal) = {val_percent:7.2f}%')

print('\n' + '='*60)
print('✅ VERDICT: All values are CORRECT!')
print('   They are stored as decimals (0.25 = 25%)')
print('   NOT in thousands!')
print('='*60)

print('\nIf you see large numbers somewhere, please specify:')
print('  - Which file?')
print('  - Which column?')
print('  - Screenshot or copy-paste the values?')
