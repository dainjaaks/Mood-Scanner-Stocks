#!/usr/bin/env python3
"""
Gate review (tool #4): does the market gate (VIX < 15 etc.) help or hurt?

1. Reads gate_log.csv (written by market_scan.py every run: gate inputs, verdict, watchlist).
2. Optional --backfill N rebuilds the last N sessions from price history, using only data up to
   each day (so it works immediately, before the live log has weeks of rows).
3. For every logged watchlist setup it replays the next --hold daily bars:
   entry = trigger + 0.01, stop = stop - 0.01, target = 1:1. R = result / initial risk.
   (If stop and target fall in the same bar the stop is assumed to hit first.)
4. Compares gate rules (strict VIX<15, VIX<18/20/22, QQQ only, VIX falling, breakout health,
   no gate) by: days allowed, trades, win rate, average R, total R.

Usage:  python gate_review.py --universe file --tickers-file tickers.txt --backfill 60
        python gate_review.py --universe file --tickers-file tickers.txt          (live log only)
Other flags (--vix-max, --chunk, ...) are those of market_scan.py.

Caveats (also shown on the page): the stock list is hand-picked in hindsight (it flatters every
rule), daily bars hide intrabar order, and a few weeks hold only a handful of trades. Judge
rules by the comparison between them, and only once the trade counts are meaningful.
"""
import argparse, sys, os
import datetime as dt
from html import escape as esc
import numpy as np
import pandas as pd
import market_scan as ms
import gate_log

PYDROID_ARGS = []


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")


# ------------------------------------------------------------------ backfill
def row_for_date(date, data, universe, a):
    cut = {t: d.loc[:date] for t, d in data.items()}
    cut = {t: d for t, d in cut.items() if len(d)}
    verdict, _ = ms.market_context(cut, universe, a)      # also fills ms.METRICS
    m = dict(ms.METRICS)
    cands = []
    for t in universe:
        if t in cut:
            c, _e = ms.analyze(t, cut[t], a)
            cands += c
    cands.sort(key=lambda x: -x["score"])
    return gate_log.make_row(str(pd.Timestamp(date).date()), "backfill", verdict, m, cands)


# ------------------------------------------------------------------ outcomes
def outcome(df, date, trig, stop, hold):
    """Replay the next `hold` sessions. Returns (status, R) with status tp/stop/time/open/none."""
    fut = df.loc[df.index > pd.Timestamp(date)].iloc[:hold]
    if fut.empty: return "open", None
    entry, sl = round(trig + 0.01, 2), round(stop - 0.01, 2)
    if entry - sl <= 0: return "none", None
    e = risk = tp = None
    for _, b in fut.iterrows():
        if e is None:
            if b.High < entry: continue
            e = max(entry, b.Open); risk = e - sl; tp = e + risk
        if b.Low <= sl: return "stop", -1.0
        if b.High >= tp: return "tp", 1.0
    if e is None: return ("none", None) if len(fut) >= hold else ("open", None)
    r = (fut.Close.iloc[-1] - e) / risk
    return ("time", r) if len(fut) >= hold else ("open", r)


# ------------------------------------------------------------------ gate variants
def qqq_ok(r): return r.get("qqq_state") in ("STRONG", "OK")


VARIANTS = [
    ("No gate (every day)",              lambda r, h: True),
    ("Current system (any non-NO-GO verdict)", lambda r, h: r["verdict"] != "NO-GO"),
    ("Strict only (GO/SELECTIVE, no CAUTIOUS)", lambda r, h: r["verdict"] in ("GO", "SELECTIVE")),
    ("CAUTIOUS days only",               lambda r, h: r["verdict"] == "CAUTIOUS"),
    ("Strict: VIX<15 + QQQ ok",          lambda r, h: num(r["vix"]) < 15 and qqq_ok(r)),
    ("VIX<18 + QQQ ok",                  lambda r, h: num(r["vix"]) < 18 and qqq_ok(r)),
    ("VIX<20 + QQQ ok",                  lambda r, h: num(r["vix"]) < 20 and qqq_ok(r)),
    ("VIX<22 + QQQ ok",                  lambda r, h: num(r["vix"]) < 22 and qqq_ok(r)),
    ("QQQ ok only (no VIX rule)",        lambda r, h: qqq_ok(r)),
    ("VIX<25 and below 5 days ago + QQQ ok",
        lambda r, h: len(h) >= 5 and num(r["vix"]) < 25 and num(r["vix"]) < num(h[-5]["vix"]) and qqq_ok(r)),
    ("QQQ ok + breakouts holding (<=50% failed)",
        lambda r, h: qqq_ok(r) and num(r["bo_ok"]) + num(r["bo_fail"]) >= 10
        and num(r["bo_fail"]) / (num(r["bo_ok"]) + num(r["bo_fail"])) <= .5),
]


def evaluate(rows, data, hold, top_n):
    cache, per_day = {}, []
    for r in rows:
        trades = []
        for c in gate_log.parse_cands(r["cands"])[:top_n]:
            df = data.get(c["ticker"])
            if df is None: continue
            st, R = outcome(df, r["date"], c["trigger"], c["stop"], hold)
            trades.append((c["ticker"], st, R))
        per_day.append(trades)
    stats = []
    for name, fn in VARIANTS:
        days = tr = 0; Rs = []; tp = sp = none = 0
        for i, r in enumerate(rows):
            try: ok = bool(fn(r, rows[:i]))
            except Exception: ok = False
            if not ok: continue
            days += 1
            for _t, st, R in per_day[i]:
                if st == "none": none += 1
                elif st in ("tp", "stop", "time") and R is not None:
                    Rs.append(R); tp += st == "tp"; sp += st == "stop"
        n = len(Rs)
        stats.append(dict(name=name, days=days, trades=n, win=(100 * sum(x > 0 for x in Rs) / n) if n else None,
                          avg=float(np.mean(Rs)) if n else None, tot=float(np.sum(Rs)) if n else 0.0,
                          tp=tp, stop=sp, none=none))
    return stats


# ------------------------------------------------------------------ output
def fmt(x, p=2, suf=""): return "-" if x is None else f"{x:.{p}f}{suf}"


def print_table(stats, nrows):
    print(f"\n=== GATE COMPARISON ({nrows} logged days) ===")
    print(f"{'Rule':<44}{'Days':>5}{'Trades':>7}{'Win%':>6}{'AvgR':>7}{'TotR':>7}{'TP/SL':>8}")
    for s in stats:
        print(f"{s['name']:<44}{s['days']:>5}{s['trades']:>7}{fmt(s['win'], 0):>6}{fmt(s['avg']):>7}{s['tot']:>7.1f}"
              f"{str(s['tp']) + '/' + str(s['stop']):>8}")
    low = [s["name"] for s in stats if s["trades"] < 30]
    if low: print("\nFewer than 30 trades for some rules: too few to conclude. Let the log grow or backfill more days.")


CSS = """
:root{--bg:#0b0f14;--card:#141b24;--line:#223041;--tx:#e6edf3;--mut:#8b9bb0;--ok:#22c55e;--bad:#ef4444;--warn:#f59e0b;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0 auto;background:var(--bg);color:var(--tx);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:14px 14px 40px;max-width:720px}
h1{font-size:20px;margin:6px 0 10px}h2{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin:24px 2px 8px}
table{width:100%;border-collapse:collapse;font-size:12.5px;background:var(--card);border-radius:12px;overflow:hidden}
td,th{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right;color:var(--mut)}th:first-child,td:first-child{text-align:left;color:var(--tx)}
.pos{color:var(--ok)}.neg{color:var(--bad)}.warn{color:var(--warn)}.note{color:var(--mut);font-size:12px}.top{color:var(--mut);font-size:12px}
.v-NO-GO{color:var(--bad)}.v-CAUTIOUS{color:#fb923c}.v-GO{color:var(--ok)}.v-SELECTIVE{color:var(--warn)}
"""


def render_html(stats, rows, hold, top_n):
    body = ""
    for s in stats:
        cls = "" if s["avg"] is None else ("pos" if s["avg"] > 0 else "neg")
        warn = ' <span class="warn">(few)</span>' if s["trades"] < 30 else ""
        body += (f"<tr><td>{esc(s['name'])}{warn}</td><td>{s['days']}</td><td>{s['trades']}</td><td>{fmt(s['win'], 0)}</td>"
                 f"<td class='{cls}'>{fmt(s['avg'])}</td><td class='{cls}'>{s['tot']:.1f}</td><td>{s['tp']}/{s['stop']}</td></tr>")
    recent = ""
    for r in rows[-15:][::-1]:
        bo = num(r["bo_ok"]) + num(r["bo_fail"])
        recent += (f"<tr><td>{esc(r['date'])} <span class='note'>{esc(r['source'])}</span></td>"
                   f"<td class='v-{esc(r['verdict'])}'>{esc(r['verdict'])}</td><td>{fmt(num(r['vix']), 1)}</td>"
                   f"<td>{fmt(num(r['breadth_pct']), 0, '%')}</td>"
                   f"<td>{fmt(100 * num(r['bo_fail']) / bo, 0, '%') if bo else '-'}</td><td>{esc(str(r['n_cands']))}</td></tr>")
    span = f"{rows[0]['date']} to {rows[-1]['date']}" if rows else "no data"
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="theme-color" content="#0b0f14"><title>Gate Review</title><style>{CSS}</style></head><body>'
            f'<div class="top">Gate review &middot; {len(rows)} days ({span}) &middot; generated {dt.datetime.now():%Y-%m-%d %H:%M}</div>'
            f'<h1>Does the gate help?</h1>'
            f'<div class="note">Top {top_n} watchlist setups per day, entry at trigger, stop at the prior low, 1:1 target, {hold}-session window. '
            f'R = result in units of initial risk (+1 target, -1 stop).</div>'
            f'<h2>Gate rules compared</h2><table><tr><th>Rule</th><th>Days</th><th>Trades</th><th>Win%</th><th>Avg R</th><th>Tot R</th><th>TP/SL</th></tr>{body}</table>'
            f'<h2>Recent days</h2><table><tr><th>Date</th><th>Verdict</th><th>VIX</th><th>Breadth</th><th>BO failed</th><th>Setups</th></tr>{recent}</table>'
            f'<p class="note" style="margin-top:18px">Read the rules against each other, not in isolation. Backfilled days use a hand-picked stock list, '
            f'which flatters every rule. Daily bars assume the stop hits first when both levels trade in one bar. '
            f'Rules with under 30 trades prove nothing yet. Not financial advice.</p></body></html>')


def out_path(p):
    if p != "auto": return p
    for d in ("/storage/emulated/0/Download", os.path.expanduser("~/storage/downloads")):
        if os.path.isdir(d) and os.access(d, os.W_OK): return os.path.join(d, "gate_review.html")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_review.html")


def main():
    R = argparse.ArgumentParser(description="Review the market gate from the daily log")
    R.add_argument("--backfill", type=int, default=0, help="rebuild the last N sessions from price history")
    R.add_argument("--rebuild", action="store_true", help="recompute backfilled days that already exist")
    R.add_argument("--hold", type=int, default=5, help="sessions to hold each setup")
    R.add_argument("--top-trades", type=int, default=5, help="setups per day to evaluate")
    R.add_argument("--out", default="auto", help="review page path or 'off'")
    argv = sys.argv[1:] or PYDROID_ARGS
    ns, rest = R.parse_known_args(argv)
    a = ms.get_args(rest)
    lp = gate_log.default_path() if a.log == "auto" else a.log
    universe = ms.get_universe(a.universe, a.tickers_file)
    rows = gate_log.read_log(lp)

    if ns.backfill > 0: need = set(universe)
    else: need = {c["ticker"] for r in rows for c in gate_log.parse_cands(r["cands"])[:ns.top_trades]}
    data = ms.load(ms.MARKET + ms.INDUSTRY_ETFS, a.chunk, a.pause)
    data.update(ms.load(sorted(need - set(data)), a.chunk, a.pause))
    if "QQQ" not in data: sys.exit("No market data (check internet access).")

    if ns.backfill > 0:
        have = {r["date"] for r in rows if not ns.rebuild or r["source"] == "live"}
        q = data["QQQ"]
        dates = [d for d in q.index[-ns.backfill:] if str(d.date()) not in have and len(q.loc[:d]) >= 270]
        print(f"Backfilling {len(dates)} sessions (about {max(1, len(dates) * len(universe) // 800)} min) ...")
        for i, d in enumerate(dates, 1):
            gate_log.append_row(lp, row_for_date(d, data, universe, a))
            print(f"  {i}/{len(dates)} {d.date()}", end="\r")
        print()
        rows = gate_log.read_log(lp)

    rows = [r for r in rows if r["verdict"]]
    if not rows: sys.exit("Gate log is empty. Run market_scan.py first, or use --backfill 60.")
    stats = evaluate(rows, data, ns.hold, ns.top_trades)
    print_table(stats, len(rows))
    if ns.out != "off":
        p = out_path(ns.out)
        open(p, "w", encoding="utf-8").write(render_html(stats, rows, ns.hold, ns.top_trades))
        print(f"\nReview page saved: {p}")


if __name__ == "__main__":
    main()
