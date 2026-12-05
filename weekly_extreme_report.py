"""
Weekly extreme-returns report.

Finds each stock's extreme days in the chosen week from its own trailing year of returns:
beyond the 5% tails, widened to 7.5% and then 10% if no stock has any (see THRESHOLDS).
Then fetches the news for each extreme day.

Reads   top_tickers.csv             (the stocks to check; else the tickers in extreme_news.csv)
        extreme_news_last_week.csv  (optional - saved headlines/links used if live news fails)
        extreme_news_articles.csv   (optional - one row per article)
Writes  extreme_returns_report.html (open in a browser; Print > Save as PDF for a PDF)
        extreme_returns_chart.png   (social preview image)
        extreme_returns_report.json (week, flagged stocks and threshold, read by build_site.py)

Run from the folder that holds the CSVs:  python3 weekly_extreme_report.py
For a past week:                          python3 weekly_extreme_report.py --week-ending 2026-09-25
Requires: pip install yfinance pandas matplotlib feedparser googlenewsdecoder
"""
import base64
import html
import io
import json
import time
from pathlib import Path
from urllib.parse import quote_plus, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from matplotlib.ticker import PercentFormatter

try:
    import feedparser
except ImportError:
    feedparser = None
try:
    from googlenewsdecoder import gnewsdecoder
except ImportError:          # links fall back to Google News redirects
    gnewsdecoder = None

NEWS_CSV = "extreme_news_last_week.csv"
ARTICLES_CSV = "extreme_news_articles.csv"
TOP_CSV = "top_tickers.csv"     # the top-N tickers to check (saved by the notebook; optional)
YEAR_CSV = "extreme_news.csv"   # used for the ticker list when top_tickers.csv is missing
OUT_HTML = "extreme_returns_report.html"
CARD_PNG = "extreme_returns_chart.png"   # 1200x630 preview image for X / LinkedIn / WhatsApp
META_JSON = "extreme_returns_report.json"  # which week the report covers (read by build_site.py)
URL_CACHE = Path("resolved_urls.json")   # remembers decoded links so re-runs are fast

# Assets to check and plot. None = the top-N tickers from top_tickers.csv (or extreme_news.csv);
# only those with an extreme day are plotted. Or list them, e.g. ["NVDA", "MSFT", "GOOGL"],
# to check and plot exactly these.
PLOT_TICKERS = None

BENCHMARK = "^GSPC"
BENCHMARK_LABEL = "S&P 500"
MAX_HEADLINES = 6
FETCH_NEWS = True    # fetch each extreme day's headlines + links from Google News while building

# Tail thresholds tried in order (percent in each tail). A day is extreme when a stock's return is
# below its own bottom-X% cutoff or above its top-X% cutoff, from the trailing year of daily
# returns. If no stock has such a day in the week at 5%, try 7.5%, then 10%.
THRESHOLDS = (5.0, 7.5, 10.0)

# Categorical palette in fixed order (validated default), benchmark in neutral gray.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
BENCH_COLOR = "#52514e"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


# ---------------------------------------------------------------- data
def load_csv_headlines() -> pd.DataFrame:
    """Headlines and links saved by the notebook (used as a fallback for the news)."""
    if not Path(NEWS_CSV).exists():
        return pd.DataFrame(columns=["ticker", "date", "headlines", "links"])
    df = pd.read_csv(NEWS_CSV, parse_dates=["date"])
    for col in ("headlines", "links"):
        df[col] = df[col].fillna("") if col in df else ""
    return df[["ticker", "date", "headlines", "links"]]


def load_universe() -> list[str]:
    """Tickers to check: PLOT_TICKERS, else top_tickers.csv, else extreme_news.csv, else the
    weekly CSV."""
    if PLOT_TICKERS:
        return list(PLOT_TICKERS)
    for f in (TOP_CSV, YEAR_CSV, NEWS_CSV):
        if Path(f).exists():
            col = pd.read_csv(f).get("ticker")
            if col is not None and col.notna().any():
                if f != TOP_CSV:
                    print(f"  {TOP_CSV} not found - checking the tickers listed in {f}")
                return sorted(col.dropna().astype(str).unique())
    return []


def year_returns(tickers: list[str], as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily returns over the year ending on the last trading day on or before `as_of`."""
    end = (as_of or pd.Timestamp.today()).normalize()
    start = end - pd.DateOffset(years=1)
    prices = yf.download(tickers + [BENCHMARK], start=start - pd.Timedelta(days=10),
                         end=end + pd.Timedelta(days=1),      # yfinance's end date is exclusive
                         auto_adjust=True, progress=False)["Close"]
    rets = prices.pct_change().dropna(how="all")
    rets.index = pd.to_datetime(rets.index).tz_localize(None)
    return rets.loc[start:end].rename(columns={BENCHMARK: BENCHMARK_LABEL})


def week_of(rets: pd.DataFrame) -> pd.DataFrame:
    """The calendar week (Mon-Fri) of the last trading day; holiday weeks have fewer days."""
    last_day = rets[BENCHMARK_LABEL].dropna().index[-1]
    monday = last_day - pd.Timedelta(days=last_day.weekday())
    return rets.loc[monday:last_day]


def find_extremes(year: pd.DataFrame, week_index: pd.DatetimeIndex,
                  tickers: list[str]) -> tuple[pd.DataFrame, float | None]:
    """Try each threshold in THRESHOLDS; return the week's extreme days at the first one that
    finds any, and that threshold (None if none does)."""
    for level in THRESHOLDS:
        q = level / 100
        rows = []
        for t in tickers:
            r = year[t].dropna()
            if r.empty:
                continue
            lo, hi = r.quantile(q), r.quantile(1 - q)
            wk = r.loc[r.index.isin(week_index)]
            for d, v in wk.items():
                if v <= lo or v >= hi:
                    rows.append({"ticker": t, "date": d, "return_pct": round(v * 100, 2),
                                 "tail": f"{'bottom' if v <= lo else 'top'} {level:g}%",
                                 "cutoff_low_pct": round(lo * 100, 2),
                                 "cutoff_high_pct": round(hi * 100, 2)})
        if rows:
            return pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True), level
        print(f"  no extreme days at the {level:g}% level")
    return pd.DataFrame(columns=["ticker", "date", "return_pct", "tail"]), None


def load_articles() -> pd.DataFrame | None:
    if not Path(ARTICLES_CSV).exists():
        print(f"  {ARTICLES_CSV} not found - using headlines and links from {NEWS_CSV}")
        return None
    return pd.read_csv(ARTICLES_CSV, parse_dates=["date"])


# ---------------------------------------------------------------- chart
def make_chart(rets: pd.DataFrame, tickers: list[str], extremes: pd.DataFrame,
               card_title: str = "") -> str:
    x = range(len(rets))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor("white")

    ax.axhline(0, color="#9a9a9a", linewidth=1, zorder=1)
    ax.plot(x, rets[BENCHMARK_LABEL] * 100, color=BENCH_COLOR, linewidth=2,
            linestyle="--", marker="o", markersize=6, label=BENCHMARK_LABEL, zorder=2)

    colors = {t: SERIES_COLORS[i % len(SERIES_COLORS)] for i, t in enumerate(tickers)}
    for t in tickers:
        ax.plot(x, rets[t] * 100, color=colors[t], linewidth=2, marker="o",
                markersize=6, label=t, zorder=3)

    # highlight extreme days: large ringed marker + value label
    pos = {d: i for i, d in enumerate(rets.index)}
    plotted = extremes[extremes["ticker"].isin(colors) & extremes["date"].isin(pos)]
    for d, group in plotted.groupby("date"):
        i = pos[d]
        for k, row in enumerate(group.sort_values("return_pct", ascending=False).itertuples()):
            y = rets.loc[d, row.ticker] * 100
            ax.scatter(i, y, s=190, color=colors[row.ticker], edgecolors="white",
                       linewidths=2.5, zorder=5)
            up = y >= 0
            # several extremes on one day: alternate labels right/left of the points
            if len(group) > 1:
                side = 1 if k % 2 == 0 else -1
                if i == len(rets) - 1:
                    side = -1
                elif i == 0:
                    side = 1
                dx, ha = 18 * side, ("left" if side > 0 else "right")
                dy, va = 0, "center"
            else:
                dx, ha = 0, "center"
                dy, va = (26, "bottom") if up else (-30, "top")
            ax.annotate(f"{row.ticker} {y:+.2f}%\n({row.tail})", (i, y),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=9, color=INK, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8), zorder=6)

    ax.set_xticks(list(x))
    ax.set_xticklabels([d.strftime("%a %d %b") for d in rets.index], color=INK_2)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
    ax.tick_params(axis="y", colors=INK_2)
    ax.set_ylabel("Daily return", color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbcb7")
    ax.margins(x=0.06, y=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.12), ncol=len(tickers) + 1,
              frameon=False, fontsize=10, handlelength=2.2)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")

    # social-media preview image: exactly 1200x630 px, with a title
    fig.set_size_inches(12, 6.3)
    fig.suptitle(card_title, x=0.012, y=0.985, ha="left", va="top",
                 fontsize=17, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(CARD_PNG, format="png", dpi=100)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- links
_url_cache = json.loads(URL_CACHE.read_text()) if URL_CACHE.exists() else {}
_decode_warned = False


def publisher_url(link: str) -> str:
    """Turn a Google News redirect link into the publisher's own URL (falls back to the input)."""
    global _decode_warned
    if not isinstance(link, str) or "news.google.com" not in link:
        return link
    if link in _url_cache:
        return _url_cache[link]
    if gnewsdecoder is None:
        if not _decode_warned:
            print("  googlenewsdecoder not installed - using Google News links "
                  "(pip install googlenewsdecoder)")
            _decode_warned = True
        return link
    try:
        result = gnewsdecoder(link, interval=1)
        url = result.get("decoded_url") if result.get("status") else None
    except Exception as e:
        print(f"  could not decode a link: {e}")
        url = None
    if url:
        _url_cache[link] = url
        URL_CACHE.write_text(json.dumps(_url_cache, indent=1))
        return url
    time.sleep(1)
    return link


def domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


# ---------------------------------------------------------------- news
_LEGAL_WORDS = {"inc", "inc.", "corporation", "corp", "corp.", "ltd", "ltd.", "limited",
                "co", "co.", "company", "platforms", "holdings", "plc"}
_names: dict[str, str] = {}


def company_name(ticker: str) -> str:
    if ticker not in _names:
        try:
            name = yf.Ticker(ticker).info.get("shortName") or ticker
        except Exception:
            name = ticker
        words = [w for w in name.replace(",", "").split() if w.lower() not in _LEGAL_WORDS]
        _names[ticker] = " ".join(words) or ticker
    return _names[ticker]


def fetch_news(ticker: str, day: pd.Timestamp) -> list[dict]:
    """Google News articles from the day before to the day after `day`, with links."""
    if feedparser is None:
        print("  feedparser not installed - using headlines from the CSV (pip install feedparser)")
        return []
    start, end = day - pd.Timedelta(days=1), day + pd.Timedelta(days=2)
    query = f'("{company_name(ticker)}" OR {ticker}) after:{start:%Y-%m-%d} before:{end:%Y-%m-%d}'
    url = ("https://news.google.com/rss/search?q=" + quote_plus(query)
           + "&hl=en-US&gl=US&ceid=US:en")
    try:
        feed = feedparser.parse(url)
    except Exception as e:
        print(f"  news fetch failed for {ticker} {day:%Y-%m-%d}: {e}")
        return []
    items, seen = [], set()
    for e in feed.entries:
        source = e.get("source", {}).get("title", "")
        title = e.get("title", "")
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        if not title or title in seen:
            continue
        seen.add(title)
        items.append({"title": title, "source": source, "link": e.get("link", "")})
        if len(items) == MAX_HEADLINES:
            break
    time.sleep(1)                      # be polite to Google between requests
    return items


# ---------------------------------------------------------------- html
CSS = """
body{margin:0;background:#f4f3f0;color:#0b0b0b;font:16px/1.55 -apple-system,
  BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;margin:0 0 4px}
.sub{color:#52514e;margin:0 0 24px}
.card{background:#fff;border:1px solid #e6e5e1;border-radius:10px;padding:20px;margin:0 0 20px}
h2{font-size:20px;margin:0 0 12px}
h3{font-size:18px;margin:0}
.badge{display:inline-block;font-size:13px;font-weight:600;padding:2px 10px;border-radius:999px;
  margin-left:8px;vertical-align:2px}
.up{background:#e3f4ea;color:#0b5d2a}.down{background:#fbe6e4;color:#8a1c14}
img{width:100%;height:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid #e6e5e1;text-align:right}
th:first-child,td:first-child{text-align:left}
td.ext{font-weight:700;text-decoration:underline}
ul{margin:8px 0 0;padding-left:20px}
li{margin:4px 0}
.meta{color:#52514e;font-size:14px;margin:6px 0 0}
.note{color:#52514e;font-size:13px}
a{color:#1f5fae}
"""


def returns_table(rets: pd.DataFrame, cols: list[str], extremes: pd.DataFrame) -> str:
    ext = {(r.ticker, r.date) for r in extremes.itertuples()}
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = ""
    for d, row in rets[cols].iterrows():
        cells = "".join(
            f'<td class="{"ext" if (c, d) in ext else ""}">{row[c] * 100:+.2f}%</td>' for c in cols)
        body += f"<tr><td>{d:%a %d %b %Y}</td>{cells}</tr>"
    return f"<table><thead><tr><th>Date</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def news_items(row, articles: pd.DataFrame | None) -> list[dict]:
    """Headlines with links for one extreme day: live fetch first, then the CSVs as fallback."""
    if FETCH_NEWS:
        items = fetch_news(row.ticker, row.date)
        if items:
            return items
    if articles is not None:
        sub = articles[(articles["ticker"] == row.ticker) & (articles["date"] == row.date)]
        items = [{"title": str(a.title), "source": str(a.source), "link": str(a.link)}
                 for a in sub.head(MAX_HEADLINES).itertuples()]
        if items:
            return items
    titles = [h.strip() for h in str(row.headlines or "").split(" | ") if h.strip()]
    raw = getattr(row, "links", "")
    links = [l.strip() for l in str(raw).split(" | ")] if isinstance(raw, str) and raw else []
    return [{"title": t, "source": "", "link": links[n] if n < len(links) else ""}
            for n, t in enumerate(titles[:MAX_HEADLINES])]


def render_item(item: dict) -> str:
    title = html.escape(item["title"])
    link = item.get("link") or ""
    if not link:
        return f"<li>{title}</li>"
    url = publisher_url(link)
    site = domain(url) if "news.google.com" not in url else ""
    label = " · ".join(html.escape(x) for x in (item.get("source") or "", site) if x)
    return (f'<li><a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">{title}</a>'
            + (f' <span class="note">— {label}</span>' if label else "") + "</li>")


def news_section(row, articles: pd.DataFrame | None) -> str:
    cls = "up" if str(row.tail).startswith("top") else "down"
    out = [f'<div class="card"><h3>{html.escape(row.ticker)} · {row.date:%A %d %B %Y}'
           f'<span class="badge {cls}">{row.return_pct:+.2f}% · {html.escape(str(row.tail))}</span></h3>']

    summary = getattr(row, "summary", "")
    if isinstance(summary, str) and summary.strip():
        out.append(f"<p>{html.escape(summary)}</p>")

    items = news_items(row, articles)
    if items:
        out.append("<strong>Key headlines</strong><ul>" + "".join(render_item(i) for i in items) + "</ul>")
        out.append('<p class="meta">News from the day before to the day after the move.</p>')
    else:
        out.append('<p class="meta">No news articles were found for this day.</p>')
    out.append("</div>")
    return "".join(out)


def build_report(as_of: pd.Timestamp | None = None):
    # remove last run's outputs first, so a failed run can never leave an old week behind
    for f in (OUT_HTML, CARD_PNG, META_JSON):
        Path(f).unlink(missing_ok=True)

    articles = load_articles()
    universe = load_universe()
    if not universe:
        raise SystemExit(f"No tickers to check - save {TOP_CSV} from the notebook or set PLOT_TICKERS.")

    year = year_returns(universe, as_of)
    rets = week_of(year)
    week = f"{rets.index[0]:%d %b} – {rets.index[-1]:%d %b %Y}"

    extremes, level = find_extremes(year, rets.index, universe)
    if level is None:
        raise SystemExit(f"No extreme days in {week} for {', '.join(universe)}, even at the "
                         f"{THRESHOLDS[-1]:g}% level - nothing to report.")

    # attach the notebook's saved headlines/links (fallback when live news fetching finds nothing)
    extremes = extremes.merge(load_csv_headlines(), on=["ticker", "date"], how="left")
    extremes[["headlines", "links"]] = extremes[["headlines", "links"]].fillna("")

    flagged = sorted(extremes["ticker"].unique())
    tickers = list(PLOT_TICKERS) if PLOT_TICKERS else flagged
    chart = make_chart(rets, tickers, extremes,
                       card_title=f"AI stocks: extreme return days ({level:g}% tails) · {week}")

    base = f"{THRESHOLDS[0]:g}%"
    pct_lo, pct_hi = f"{level:g}th", f"{100 - level:g}th"
    intro = (f"{len(flagged)} asset(s) had at least one day in their own top or bottom {level:g}% "
             f"of daily returns over the past year: {', '.join(flagged)}.")
    if level != THRESHOLDS[0]:
        tried = " or ".join(f"{x:g}%" for x in THRESHOLDS if x < level)
        intro += (f" No asset had an extreme day at the {tried} level, so the threshold was "
                  f"widened to {level:g}%.")
    level_note = (f"Threshold used this week: {level:g}% in each tail. A day is extreme when a "
                  f"stock's daily return is below its own {pct_lo} percentile or above its "
                  f"{pct_hi} percentile of daily returns over the trailing year. The standard "
                  f"threshold is {base}; it is widened to "
                  + " and then ".join(f"{x:g}%" for x in THRESHOLDS[1:])
                  + " only when no stock has an extreme day at the narrower level.")

    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>Extreme Returns Report</title><style>{CSS}</style></head><body><main>",
        "<h1>AI stocks: extreme return days</h1>",
        f"<p class='sub'>Week of {week} · benchmark: {BENCHMARK_LABEL}</p>",
        f"<div class='card'><h2>Summary</h2><p>{html.escape(intro)}</p>"
        f"<p class='note'>{html.escape(level_note)}</p></div>",
        "<div class='card'><h2>Daily returns over the week</h2>",
        f"<img alt='Line chart of daily returns for {', '.join(tickers)} and the {BENCHMARK_LABEL}"
        f" over the week, with extreme days highlighted' "
        f"src='data:image/png;base64,{chart}'>",
        returns_table(rets, tickers + [BENCHMARK_LABEL], extremes),
        f"<p class='note'>Bold, underlined values are extreme days ({level:g}% tails).</p></div>",
        "<h2>News on extreme days</h2>",
    ]
    parts += [news_section(r, articles) for r in extremes.itertuples(index=False)]
    parts.append("<p class='note'>For research and information only; not investment advice. "
                 "Headlines appearing near a move do not establish that they caused it. "
                 "Data: Yahoo Finance, Google News.</p></main></body></html>")

    Path(OUT_HTML).write_text("".join(parts), encoding="utf-8")
    Path(META_JSON).write_text(json.dumps({
        "first_day": f"{rets.index[0]:%Y-%m-%d}",
        "last_day": f"{rets.index[-1]:%Y-%m-%d}",
        "flagged": flagged,
        "threshold_pct": level,
    }, indent=1))
    print(f"Report written to {Path(OUT_HTML).resolve()}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--week-ending", help="last trading day of the week to report, YYYY-MM-DD "
                                          "(default: the latest close)")
    args = ap.parse_args()
    build_report(pd.Timestamp(args.week_ending) if args.week_ending else None)
