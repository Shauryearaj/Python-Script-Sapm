import yfinance as yf
import pandas as pd
import datetime as dt

# Analysis period
START_DATE = dt.datetime(2024, 4, 1)
END_DATE = dt.datetime(2025, 3, 31)

# List of major Indian stocks from different sectors
test_stocks = [
    # Banking/Finance
    'HDFCBANK.NS', 'ICICIBANK.NS', 'KOTAKBANK.NS', 'AXISBANK.NS', 'SBIN.NS',
    # IT
    'INFY.NS', 'TCS.NS', 'HCLTECH.NS', 'TECHM.NS',
    # Auto
    'TATAMOTORS.NS', 'MARUTI.NS', 'M&M.NS', 'BAJAJ-AUTO.NS',
    # Energy/Oil
    'RELIANCE.NS', 'ONGC.NS', 'BPCL.NS',
    # Pharma
    'SUNPHARMA.NS', 'DRREDDY.NS', 'CIPLA.NS',
    # Consumer/FMCG
    'HINDUNILVR.NS', 'ITC.NS', 'NESTLEIND.NS', 'BRITANNIA.NS',
    # Metals/Mining
    'TATASTEEL.NS', 'HINDALCO.NS', 'VEDL.NS', 'JSWSTEEL.NS',
    # Telecom
    'BHARTIARTL.NS',
    # Infrastructure/Construction
    'LT.NS', 'ULTRACEMCO.NS',
    # NBFC
    'BAJFINANCE.NS', 'BAJAJFINSV.NS'
]

print(f"Checking returns for period: {START_DATE.date()} to {END_DATE.date()}\n")
print("="*80)

results = []

for ticker in test_stocks:
    try:
        data = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
        if len(data) > 0:
            # Handle multi-column format
            if isinstance(data.columns, pd.MultiIndex):
                if 'Adj Close' in data.columns.levels[0]:
                    prices = data['Adj Close']
                elif 'Close' in data.columns.levels[0]:
                    prices = data['Close']
                else:
                    continue
            else:
                if 'Adj Close' in data.columns:
                    prices = data['Adj Close']
                elif 'Close' in data.columns:
                    prices = data['Close']
                else:
                    continue
            
            # If prices is a DataFrame, get the first column
            if isinstance(prices, pd.DataFrame):
                prices = prices.iloc[:, 0]
            
            returns = prices.pct_change().dropna()
            mean_daily = returns.mean()
            annualized_return = mean_daily * 252
            std_dev = returns.std()
            annualized_std = std_dev * (252 ** 0.5)
            
            results.append({
                'Ticker': ticker,
                'Mean_Daily_Return': mean_daily,
                'Annualized_Return_%': annualized_return * 100,
                'Annualized_Std_%': annualized_std * 100,
                'Sharpe_Daily': mean_daily / std_dev if std_dev > 0 else 0
            })
    except Exception as e:
        print(f"Error with {ticker}: {e}")

# Create DataFrame and sort by annualized return
df = pd.DataFrame(results)
df = df.sort_values('Annualized_Return_%', ascending=False)

# Show only positive return stocks
print("\n🟢 STOCKS WITH POSITIVE RETURNS:")
print("="*80)
positive = df[df['Annualized_Return_%'] > 0]
print(positive.to_string(index=False))

print("\n🔴 STOCKS WITH NEGATIVE RETURNS:")
print("="*80)
negative = df[df['Annualized_Return_%'] <= 0]
print(negative.to_string(index=False))

# Save to CSV
df.to_csv('stock_returns_check.csv', index=False)
print(f"\n✅ Full results saved to 'stock_returns_check.csv'")

# Show top 5 performers
print("\n⭐ TOP 5 PERFORMERS:")
print("="*80)
print(df.head(5).to_string(index=False))
