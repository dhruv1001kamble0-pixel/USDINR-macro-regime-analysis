# ── USDINR Multi-Factor Regression Analysis ───────────────────────
# Author: Dhruv Kamble
# Date: April 2026
# Question: What macro variables drive USDINR daily returns?
# Method: OLS regression with HAC standard errors
# Key finding: Only DXY significant pre-war. All variables lose
# significance post Iran War 2026 — consistent with RBI intervention
# decoupling rupee from fundamental drivers.

import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.dates as mdates
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera
from statsmodels.graphics.tsaplots import plot_acf

print('All libraries loaded')

# ── Download all market data from Yahoo Finance ───────────────────
# USDINR=X: USD/INR spot rate
# ^VIX: CBOE fear index — proxy for global risk appetite
# BZ=F: Brent Crude — India imports ~85% of oil, dollar demand channel
# DX-Y.NYB: Dollar Index — broad USD strength control variable
# ^TNX: US 10yr Treasury yield — interest rate differential proxy
tickers = {
    'USDINR': 'USDINR=X',
    'VIX':    '^VIX',
    'Brent':  'BZ=F',
    'DXY':    'DX-Y.NYB',
    'TNX':    '^TNX'
}

raw = {}
for name, ticker in tickers.items():
    df_temp = yf.download(ticker, start='2016-04-06',
                          end='2026-04-06', interval='1d',
                          auto_adjust=True)
    raw[name] = df_temp['Close'].squeeze()
    print(f'{name}: {len(raw[name])} rows downloaded')

# ── Merge all variables into one aligned dataframe ────────────────
# Different markets have different holidays so rows won't align perfectly
# dropna() removes any date where any variable has missing data
combined = pd.DataFrame({
    'USDINR': raw['USDINR'],
    'VIX':    raw['VIX'],
    'Brent':  raw['Brent'],
    'DXY':    raw['DXY'],
    'TNX':    raw['TNX']
})

# Forward fill Treasury yield — FRED doesn't publish on weekends
combined['TNX'] = combined['TNX'].ffill()

# ── Calculate daily percentage returns ────────────────────────────
# Using returns not price levels — price levels are non-stationary
# which would produce spurious regression results (ADF tests confirm below)
combined['USDINR_ret'] = combined['USDINR'].pct_change() * 100
combined['VIX_chg']    = combined['VIX'].pct_change() * 100
combined['Brent_chg']  = combined['Brent'].pct_change() * 100
combined['DXY_chg']    = combined['DXY'].pct_change() * 100
combined['TNX_chg']    = combined['TNX'].pct_change() * 100

combined = combined.dropna()
print(f'Final shape: {combined.shape}')

combined.to_excel('FINAL_DATA.xlsx', index=True)
print('Saved to FINAL_DATA.xlsx')

# ── Descriptive statistics and correlation matrix ─────────────────
# Check for obvious data issues and informal multicollinearity
# VIX vs Brent: negative correlation expected — financial fear
# during recessions collapses oil demand simultaneously
returns_cols = ['USDINR_ret', 'VIX_chg', 'Brent_chg', 'DXY_chg', 'TNX_chg']

print('=== Descriptive Statistics ===')
print(combined[returns_cols].describe().round(4))

print('\n=== Correlation Matrix ===')
corr = combined[returns_cols].corr().round(3)
print(corr)

print(f'\nVIX vs Brent correlation: {corr.loc["VIX_chg","Brent_chg"]:.3f}')
print(f'VIX vs USDINR correlation: {corr.loc["VIX_chg","USDINR_ret"]:.3f}')

# ── Stationarity tests — ADF on all return series ─────────────────
# All series must be stationary before regression
# Non-stationary variables produce spurious results
# Expectation: all percentage change series pass (p < 0.05)
print('=== Augmented Dickey-Fuller Tests ===')
print('p-value < 0.05 = stationary = safe to use\n')

for col in returns_cols:
    result = adfuller(combined[col].dropna())
    status = 'STATIONARY' if result[1] < 0.05 else 'NON-STATIONARY'
    print(f'{col:<15} ADF: {result[0]:>8.4f}   p-value: {result[1]:.4f}   {status}')

# ── OLS Regression with HAC standard errors ───────────────────────
# HAC (Newey-West) corrects for autocorrelation and heteroscedasticity
# which are both expected in daily financial return data
# maxlags=5 corrects for autocorrelation up to 5 trading days back
X = combined[['VIX_chg', 'Brent_chg', 'DXY_chg', 'TNX_chg']]
X = sm.add_constant(X)
y = combined['USDINR_ret']

model = sm.OLS(y, X).fit(
    cov_type='HAC',
    cov_kwds={'maxlags': 5}
)

print(model.summary())

print('\n=== Plain English ===')
for var in ['VIX_chg', 'Brent_chg', 'DXY_chg', 'TNX_chg']:
    coef = model.params[var]
    pval = model.pvalues[var]
    sig  = 'SIGNIFICANT' if pval < 0.05 else 'not significant'
    direction = 'weakens INR' if coef > 0 else 'strengthens INR'
    print(f'{var:<15} coef={coef:>8.5f}  p={pval:.3f}  {sig}  -> {direction}')

with open('regression_results.txt', 'w') as f:
    f.write(model.summary().as_text())
    f.write('\n\n=== Plain English Interpretation ===\n')
    for var in ['VIX_chg', 'Brent_chg', 'DXY_chg', 'TNX_chg']:
        coef = model.params[var]
        pval = model.pvalues[var]
        sig  = 'SIGNIFICANT' if pval < 0.05 else 'not significant'
        direction = 'weakens INR' if coef > 0 else 'strengthens INR'
        f.write(f'{var:<15} coef={coef:>8.5f}  p={pval:.3f}  {sig}  -> {direction}\n')

print('Saved to regression_results.txt')

# ── Robustness check — regression without DXY ────────────────────
# Tests whether DXY was absorbing explanatory power of other variables
# If VIX/Brent become significant without DXY, multicollinearity confirmed
X2 = combined[['VIX_chg', 'Brent_chg', 'TNX_chg']]
X2 = sm.add_constant(X2)
model2 = sm.OLS(y, X2).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
print(model2.summary())

# ── Residual diagnostics ──────────────────────────────────────────
# Four checks on model assumptions:
# Breusch-Pagan: tests for heteroscedasticity (non-constant variance)
# Ljung-Box: tests for autocorrelation in residuals
# Jarque-Bera: tests for normality — high kurtosis = fat tails expected
# Residual plots: visual check for patterns or clustering
resid = model.resid

bp = het_breuschpagan(resid, model.model.exog)
print(f'=== Breusch-Pagan (heteroscedasticity) ===')
print(f'p-value: {bp[1]:.4f}')
print('p < 0.05 = heteroscedasticity present (HAC corrects this)\n')

lb = acorr_ljungbox(resid, lags=10, return_df=True)
print('=== Ljung-Box (autocorrelation in residuals) ===')
print('p > 0.05 = no autocorrelation = good')
print(lb[['lb_stat','lb_pvalue']].round(4))

jb_stat, jb_p, skew, kurt = jarque_bera(resid)
print(f'\n=== Jarque-Bera (normality) ===')
print(f'p-value: {jb_p:.4f}')
print(f'Skewness: {skew:.4f}')
print(f'Kurtosis: {kurt:.4f}')
print('High kurtosis = fat tails = extreme moves more frequent than model predicts')

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
ax1.plot(model.resid.values, color='#2980B9', linewidth=0.8)
ax1.axhline(0, color='red', linewidth=0.8)
ax1.set_title('Residuals over time — should look like random noise', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax2.hist(model.resid, bins=80, color='#2980B9',
         alpha=0.8, edgecolor='white', linewidth=0.3)
ax2.set_title(f'Residual distribution — kurtosis: {kurt:.2f}', fontweight='bold')
ax2.grid(True, alpha=0.3)
plot_acf(model.resid, lags=30, ax=ax3)
ax3.set_title('ACF of residuals — lag 1 spike confirms momentum effect', fontweight='bold')
plt.tight_layout()
plt.savefig('residual_diagnostics.png', dpi=150, bbox_inches='tight')
plt.show()
plt.close()

# ── Structural break analysis — pre vs post Iran War 2026 ─────────
# Key finding: DXY significant pre-war, nothing significant post-war
# Interpretation: RBI intervention has decoupled USDINR from
# fundamental drivers since March 2026 — rupee is being artificially held
break_date = '2026-03-02'
pre  = combined[combined.index < break_date]
post = combined[combined.index >= break_date]

for label, subset in [('Pre-war', pre), ('Post-war', post)]:
    X_s = sm.add_constant(subset[['VIX_chg','Brent_chg','DXY_chg','TNX_chg']])
    y_s = subset['USDINR_ret']
    m   = sm.OLS(y_s, X_s).fit(cov_type='HAC', cov_kwds={'maxlags':5})
    print(f'\n=== {label} (n={len(subset)}) ===')
    print(f'DXY coefficient: {m.params["DXY_chg"]:>8.5f}  (p={m.pvalues["DXY_chg"]:.3f})')
    print(f'VIX coefficient: {m.params["VIX_chg"]:>8.5f}  (p={m.pvalues["VIX_chg"]:.3f})')
    print(f'Brent coefficient: {m.params["Brent_chg"]:>8.5f}  (p={m.pvalues["Brent_chg"]:.3f})')
    print(f'R-squared: {m.rsquared:.4f}')

# ── Rolling 60-day correlation: USDINR vs VIX ────────────────────
# Shows how the relationship between fear and rupee evolves over time
# Key observation: COVID and Iran War show decoupling
# Ukraine invasion did NOT decouple — oil/commodity shock vs financial fear
rolling_corr = combined['USDINR_ret'].rolling(60).corr(combined['VIX_chg'])

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(rolling_corr.index, rolling_corr,
        color='#2980B9', linewidth=1.2,
        label='60-day rolling correlation: USDINR vs VIX')
ax.fill_between(rolling_corr.index, rolling_corr, 0,
                where=(rolling_corr > 0), alpha=0.15, color='#E74C3C')
ax.fill_between(rolling_corr.index, rolling_corr, 0,
                where=(rolling_corr < 0), alpha=0.15, color='#27AE60')
ax.axhline(0, color='black', linewidth=0.8)
ax.axvline(pd.Timestamp('2020-03-01'), color='#E74C3C',
           linewidth=1.5, linestyle='--', label='COVID')
ax.axvline(pd.Timestamp('2022-02-24'), color='#E67E22',
           linewidth=1.5, linestyle='--', label='Ukraine invasion')
ax.axvline(pd.Timestamp('2026-03-02'), color='#C0392B',
           linewidth=1.5, linestyle='--', label='Iran War 2026')
ax.set_ylabel('Correlation', fontsize=11)
ax.set_title('60-day Rolling Correlation: USDINR vs VIX',
             fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, linestyle=':')
ax.set_facecolor('#FAFAFA')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.tight_layout()
plt.savefig('rolling_correlation.png', dpi=150, bbox_inches='tight')
plt.show()
plt.close()

# ── Limitations ───────────────────────────────────────────────────
# 1. India VIX used as implied vol proxy — not USDINR-specific options data
# 2. Post-war sample (n<40) too small for robust structural break inference
# 3. RBI intervention data unavailable freely — rolling range used as proxy
# 4. USDINR volume data unreliable on Yahoo Finance — excluded from analysis
# 5. Model explains ~2-5% of daily return variance — FX daily moves
#    are dominated by noise. Relationships cleaner at weekly/monthly frequency