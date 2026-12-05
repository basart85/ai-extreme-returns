# %% [markdown]
# # Top-N US-traded AI companies by market cap
# Run cell by cell: click "Run Cell" above each `# %%`, or put the cursor in a cell and press Shift+Enter.
# Requires: pip install yfinance pandas ipykernel  (plus the Jupyter extension in VS Code)
# For a past date, set AS_OF in the settings cell. Note: the candidate list still comes from
# the ETFs' *current* holdings, so a company that has since left them won't be considered.

# %% Imports and settings
import pandas as pd
import yfinance as yf

# AI-themed ETFs whose holdings define the candidate universe.
AI_ETFS = ["AIQ", "BOTZ", "ROBT", "IGPT", "CHAT"]

# Optional names you always want considered (leave empty for a purely ETF-driven universe).
MANUAL = ["NVDA", "MSFT", "GOOGL", "META", "AMZN", "AVGO", "TSM", "AMD", "ORCL", "PLTR"]

# Collapse duplicate share classes of the same company.
SHARE_CLASS_ALIASES = {"GOOG": "GOOGL"}

# Date to rank on. None = today (live market caps).
# A past date, e.g. pd.Timestamp("2026-09-25"), ranks by market cap at that day's close.
AS_OF = None
#AS_OF = pd.Timestamp("2026-11-29")

# %% Function definitions
def etf_holdings(etf: str) -> list[str]:
    """Top holdings of an ETF (yfinance exposes roughly the top 10)."""
    try:
        df = yf.Ticker(etf).funds_data.top_holdings
        return [str(s).upper() for s in df.index]
    except Exception as e:
        print(f"  could not read holdings for {etf}: {e}")
        return []


def build_universe() -> list[str]:
    tickers = set(MANUAL)
    for etf in AI_ETFS:
        tickers.update(etf_holdings(etf))
    tickers = {SHARE_CLASS_ALIASES.get(t, t) for t in tickers}
    # Keep US listings: foreign-exchange tickers carry a suffix like "6758.T" or "ASML.AS".
    return sorted(t for t in tickers if "." not in t)


def market_caps(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            fi = yf.Ticker(t).fast_info
            if fi["currency"] != "USD":
                continue
            rows.append({"ticker": t, "market_cap": fi["marketCap"], "price": fi["lastPrice"]})
        except Exception as e:
            print(f"  skipped {t}: {e}")
    df = pd.DataFrame(rows, columns=["ticker", "market_cap", "price"])
    if df.empty:
        raise RuntimeError("No market caps retrieved - check your connection to Yahoo Finance.")
    return df.dropna(subset=["market_cap"])


def market_caps_as_of(tickers: list[str], as_of: pd.Timestamp) -> pd.DataFrame:
    """Market cap at the close of `as_of` (or the last trading day before it):
    that day's unadjusted close x the latest share count reported on or before it."""
    as_of = pd.Timestamp(as_of).normalize()
    rows = []
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            if tk.fast_info["currency"] != "USD":
                continue
            close = tk.history(start=as_of - pd.Timedelta(days=10), end=as_of + pd.Timedelta(days=1),
                               auto_adjust=False)["Close"].dropna()
            shares = tk.get_shares_full(start=as_of - pd.DateOffset(years=1),
                                        end=as_of + pd.Timedelta(days=1))
            if close.empty or shares is None or shares.empty:
                print(f"  skipped {t}: no price or share data before {as_of:%Y-%m-%d}")
                continue
            close.index = close.index.tz_localize(None)
            shares.index = shares.index.tz_localize(None)
            price_day = close.index[-1]
            n_shares = shares.sort_index().loc[:price_day + pd.Timedelta(days=1)].iloc[-1]
            rows.append({"ticker": t, "market_cap": close.iloc[-1] * n_shares,
                         "price": close.iloc[-1], "price_date": price_day})
        except Exception as e:
            print(f"  skipped {t}: {e}")
    df = pd.DataFrame(rows, columns=["ticker", "market_cap", "price", "price_date"])
    if df.empty:
        raise RuntimeError("No market caps retrieved - check your connection to Yahoo Finance.")
    return df.dropna(subset=["market_cap"])


def historical_market_cap(ticker: str, start: str = "2020-01-01") -> pd.Series:
    """Point-in-time market cap = daily close x shares outstanding on that date (use for backtests)."""
    tk = yf.Ticker(ticker)
    close = tk.history(start=start, auto_adjust=False)["Close"]
    shares = tk.get_shares_full(start=start)
    shares = shares[~shares.index.duplicated(keep="last")].sort_index()
    close.index = close.index.tz_localize(None)
    shares.index = shares.index.tz_localize(None)
    shares = shares.reindex(close.index, method="ffill")
    return (close * shares).rename(f"{ticker}_market_cap")

# %% Step 1: build the universe (slow part - run once)
universe = build_universe()
print(f"Universe: {len(universe)} tickers")
universe

# %% Step 2: fetch market caps for the whole universe (today's, or as of AS_OF)
caps = market_caps(universe) if AS_OF is None else market_caps_as_of(universe, AS_OF)
caps.sort_values("market_cap", ascending=False)

# %% Step 3: top N (re-run with a different N without re-downloading)
N = 5
top = caps.sort_values("market_cap", ascending=False).head(N).copy()
top["market_cap_$bn"] = (top["market_cap"] / 1e9).round(1)
top[["ticker", "price", "market_cap_$bn"]].reset_index(drop=True)
top[["ticker"]].to_csv("top_tickers.csv", index=False)

# %% Step 4 (optional): point-in-time market cap history for the top names
hist = pd.concat([historical_market_cap(t) for t in top["ticker"]], axis=1)
if AS_OF is not None:
    hist = hist.loc[:AS_OF]
hist.tail()
