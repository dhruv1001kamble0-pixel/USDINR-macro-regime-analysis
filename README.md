# USDINR-macro-regime-analysis
Multi-factor regression analysis of USDINR return drivers including VIX, Brent Crude, DXY and US 10yr yield. Includes structural break analysis around Iran War 2026 and RBI intervention regime detection. Python | statsmodels | yfinance
# USDINR Multi-Factor Regression Analysis

## Question
What macro variables drive USDINR daily returns, 
and did the Iran War 2026 change these relationships?

## Method
OLS regression with Newey-West HAC standard errors.
Variables: VIX, Brent Crude, DXY, US 10yr yield.
Data: 2016-2026 daily, sourced from Yahoo Finance.
Diagnostics: ADF, Breusch-Pagan, Ljung-Box, Jarque-Bera.

## Key Findings
- Only DXY significant pre-war (p=0.033, coef ~0.049%)
- All variables lose significance post Iran War 2026
- Consistent with RBI intervention decoupling rupee 
  from fundamental drivers
- Kurtosis of 8.6 confirms fat tails — extreme moves 
  3x more frequent than normal models predict

## Tools
Python | statsmodels | yfinance | pandas | matplotlib

## Author
Dhruv Kamble — Economics, Queen's University Belfast
