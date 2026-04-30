import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec

# Grab prices
lite = yf.Ticker("LITE").history(period="2y")[["Close"]].rename(columns={"Close": "LITE"})
zhongji = yf.Ticker("300308.SZ").history(period="2y")[["Close"]].rename(columns={"Close": "Zhongji"})
usdcny = yf.Ticker("USDCNY=X").history(period="2y")[["Close"]].rename(columns={"Close": "USDCNY"})

# Normalize index to date only (strip timezone)
lite.index = pd.to_datetime(lite.index).normalize().tz_localize(None)
zhongji.index = pd.to_datetime(zhongji.index).normalize().tz_localize(None)
usdcny.index = pd.to_datetime(usdcny.index).normalize().tz_localize(None)

# Convert Zhongji to USD
zhongji = zhongji.join(usdcny, how="left")
zhongji["USDCNY"] = zhongji["USDCNY"].ffill()
zhongji["Zhongji_USD"] = zhongji["Zhongji"] / zhongji["USDCNY"]

# Combine
close: pd.DataFrame = lite.join(zhongji[["Zhongji_USD"]], how="outer").dropna()

# Log returns — stay in pandas the whole way
log_close: pd.DataFrame = close.apply(np.log)
returns: pd.DataFrame = log_close.diff().dropna()

print(returns.head())
print(returns.shape)
# Check for outliers
#print(returns[returns["Zhongji_USD"].abs() > 0.1])

# Annualized realized vol per leg
vol_lite = returns["LITE"].std() * np.sqrt(252)
vol_zhongji = returns["Zhongji_USD"].std() * np.sqrt(252)

print(f"LITE annualized vol:    {vol_lite:.2%}")
print(f"Zhongji annualized vol: {vol_zhongji:.2%}")

# Vol-neutral hedge ratio
# If you put $1 on Lumentum, put this much on Zhongji short
hedge_ratio = vol_lite / vol_zhongji
print(f"\nHedge ratio (LITE/Zhongji): {hedge_ratio:.4f}")
print(f"i.e. for every $1 long LITE, short ${hedge_ratio:.2f} of Zhongji")



# --- Figure 1: Spread P&L ---
fig1, ax1 = plt.subplots(figsize=(12, 9))
fig1.patch.set_facecolor("#0d1117")

spread = returns["LITE"] - hedge_ratio * returns["Zhongji_USD"]
cum_spread = (1 + spread).cumprod()
ax1.plot(cum_spread.index, cum_spread, color="#89ddff", linewidth=1.5)
ax1.axhline(1.0, color="white", linestyle="--", linewidth=1, label="Break even")
ax1.fill_between(cum_spread.index, 1.0, cum_spread,
                  where=cum_spread >= 1.0, alpha=0.15, color="#89ddff")
ax1.fill_between(cum_spread.index, 1.0, cum_spread,
                  where=cum_spread < 1.0, alpha=0.15, color="#ff6b6b")
ax1.set_facecolor("#161b22")
ax1.tick_params(colors="white", labelsize=18)
ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax1.legend(facecolor="#161b22", labelcolor="white", fontsize=20)
ax1.spines[:].set_color("#30363d")
plt.tight_layout()
plt.savefig("spread_pnl.png", dpi=150, bbox_inches="tight", facecolor=fig1.get_facecolor())
plt.show()

# --- Figure 2: 3-Month Rolling Correlation ---
fig2, ax2 = plt.subplots(figsize=(12, 9))
fig2.patch.set_facecolor("#0d1117")

rolling_corr = returns["LITE"].rolling(60).corr(returns["Zhongji_USD"])
ax2.plot(rolling_corr.index, rolling_corr, color="#f0c27f", linewidth=1.5)
ax2.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Spike warning (0.5)")
ax2.set_facecolor("#161b22")
ax2.tick_params(colors="white", labelsize=18)
ax2.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax2.legend(facecolor="#161b22", labelcolor="white", fontsize=20)
ax2.spines[:].set_color("#30363d")
plt.tight_layout()
plt.savefig("rolling_correlation.png", dpi=150, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.show()

# --- Figure 3: 3-Month Rolling Vol ---
fig3, ax3 = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor("#0d1117")

roll_vol_lite = returns["LITE"].rolling(60).std() * np.sqrt(252)
roll_vol_zhongji = returns["Zhongji_USD"].rolling(60).std() * np.sqrt(252)
ax3.plot(roll_vol_lite.index, roll_vol_lite, color="#00bfff", linewidth=1.5, label="Lumentum")
ax3.plot(roll_vol_zhongji.index, roll_vol_zhongji, color="#ff6b6b", linewidth=1.5, label="Zhongji")
ax3.set_facecolor("#161b22")
ax3.tick_params(colors="white", labelsize=18)
ax3.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax3.legend(facecolor="#161b22", labelcolor="white", fontsize=20)
ax3.spines[:].set_color("#30363d")
plt.tight_layout()
plt.savefig("rolling_vol.png", dpi=150, bbox_inches="tight", facecolor=fig3.get_facecolor())
plt.show()