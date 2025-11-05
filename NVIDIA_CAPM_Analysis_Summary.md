# NVIDIA CAPM Analysis Summary

## Overview
This analysis computes the Beta and required return for NVIDIA (NVDA) stock using the Capital Asset Pricing Model (CAPM), with the NASDAQ-100 index (^NDX) as the market proxy.

## Key Results

### CAPM Regression Statistics
- **Stock**: NVDA_INR (NVIDIA in Indian Rupees)
- **Market Index**: ^NDX (NASDAQ-100)
- **Beta**: **2.1766**
- **Alpha (Daily)**: 0.001317 (0.1317%)
- **R-squared**: 0.5622 (56.22%)
- **t-statistic (Beta)**: 17.3725
- **p-value (Beta)**: < 0.000001 (highly significant)

### Returns Analysis
- **Market Annual Return (NASDAQ-100)**: 6.07%
- **Stock Historical Annual Return (NVIDIA)**: 38.59%
- **Risk-Free Rate (EPWRF)**: 6.87%

### CAPM Required Return
Using the CAPM formula:
```
Required Return = Risk-Free Rate + Beta × (Market Return - Risk-Free Rate)
                = 6.87% + 2.1766 × (6.07% - 6.87%)
                = 6.87% + 2.1766 × (-0.80%)
                = 6.87% - 1.74%
                = 5.13%
```

**Required Return (CAPM)**: **5.13%**

## Interpretation

### Beta = 2.1766
This indicates that NVIDIA is **highly volatile** compared to the NASDAQ-100 index:
- When the NASDAQ-100 increases by 1%, NVIDIA is expected to increase by approximately 2.18%
- When the NASDAQ-100 decreases by 1%, NVIDIA is expected to decrease by approximately 2.18%
- This high beta is typical for technology stocks, especially semiconductor companies

### Alpha = 0.1317% (daily)
- Positive alpha suggests that NVIDIA is generating excess returns above what CAPM predicts
- Daily alpha of 0.1317% translates to significant annualized outperformance

### R-squared = 0.5622
- 56.22% of NVIDIA's return variance can be explained by movements in the NASDAQ-100
- The remaining 43.78% is due to company-specific factors

### Statistical Significance
- t-statistic of 17.37 and p-value < 0.000001 indicate that the Beta estimate is **highly statistically significant**
- We can be very confident that the relationship between NVIDIA and the NASDAQ-100 is real

## CAPM vs. Historical Return

- **Historical Return**: 38.59% per year
- **CAPM Required Return**: 5.13% per year
- **Difference**: 33.46% per year

NVIDIA has significantly outperformed its CAPM-predicted required return, indicating exceptional company performance during the analysis period (April 2024 - March 2025).

## Visualization

The regression chart showing the relationship between NVIDIA excess returns and NASDAQ-100 excess returns has been saved to:
- **File**: `NVDA_INR_NDX_capm_regression.html`

This interactive chart displays:
- Blue dots: Daily observations of excess returns
- Red line: Fitted regression line (slope = Beta = 2.1766)
- The chart can be opened in any web browser

## Data Period
- **Start Date**: April 1, 2024
- **End Date**: March 31, 2025
- **Trading Days**: ~252 days

## Files Generated
1. `nvda_capm_results.csv` - Detailed CAPM statistics
2. `NVDA_INR_NDX_capm_regression.html` - Interactive regression chart
3. All analysis data saved in the workspace

## Conclusion

NVIDIA demonstrates:
1. **High systematic risk** (Beta = 2.18) - more than twice as volatile as the NASDAQ-100
2. **Significant positive alpha** - outperforming market expectations
3. **Strong market correlation** - 56% of variance explained by market movements
4. **Exceptional returns** - 38.59% vs. required 5.13%

This makes NVIDIA a high-risk, high-return investment suitable for investors with higher risk tolerance.
