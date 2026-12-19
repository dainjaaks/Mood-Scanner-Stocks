#!/usr/bin/env python3
"""
Trade plan generator (tool #2). Runs the same market gate + setup logic as market_scan.py,
then turns the top setups into exact order levels: entry, stop-loss, take-profits, size,
plus Interactive Brokers (TWS) order-ticket fields.

  GO         -> full plan
  SELECTIVE  -> reduced size, fewer trades            [ASSUMPTION: 0.5x risk, max 3]
  NO-GO      -> no plan (use --force to preview levels, marked DO NOT TRADE)

Needs market_scan.py in the same folder. Run pre-market / after the close:
  python trade_plan.py --universe file --tickers-file tickers.txt --account 5000 --risk-pct 0.5

Plan only: it never sends orders. Not financial advice. Verify on a live chart before acting.
"""
import argparse, sys, os, csv
import datetime as dt
from html import escape as esc
import market_scan as ms

PYDROID_ARGS = []   # e.g. ["--universe", "file", "--tickers-file", "/storage/emulated/0/Download/tickers.txt"]


def build_plan(cands, data, a, risk_mult=1.0, max_trades=None):
    """cands from market_scan.analyze -> list of fully specified trades."""
    max_trades = max_trades or a.max_trades
    seen, plans = set(), []
    for x in sorted(cands, key=lambda c: -c["score"]):
        if x["ticker"] in seen: continue
        seen.add(x["ticker"])
        df = data[x["ticker"]]
        adr_d = x["close"] * x["adr"] / 100
        entry_stop = round(x["trigger"] + 0.01, 2)                  # buy-stop just above the trigger level
        cap = x["close"] * (1 + x["adr"] / 200)                    # 50%-of-ADR chase cap (if open ~ last close)
        entry_lmt = round(min(entry_stop * 1.005, cap), 2)
        if entry_lmt < entry_stop: continue                        # trigger already beyond the chase cap
        sl = round(x["stop"] - 0.01, 2)
        risk = entry_stop - sl
        if risk <= 0: continue
        risk_usd = a.account * a.risk_pct / 100 * risk_mult
        shares = int(risk_usd / risk)
        shares = min(shares, int(a.account * a.max_pos_pct / 100 / entry_lmt))   # position-size cap
        if shares < 1: continue
        tp1_qty = max(1, int(round(shares * a.tp1_frac)))
        plans.append(dict(
            ticker=x["ticker"], setup=x["setup"], score=x["score"], close=x["close"], adr=x["adr"],
            entry_stop=entry_stop, entry_lmt=entry_lmt, chase_cap=round(cap, 2), sl=sl, risk=risk,
            shares=shares, tp1=round(entry_stop + risk, 2), tp1_qty=tp1_qty, tp2_ref=round(entry_stop + 2 * risk, 2),
            runner_qty=shares - tp1_qty, risk_usd=shares * risk, pos_usd=shares * entry_stop,
            ema20=ms.ema(df.Close, 20).iloc[-1], avg_vol=int(df.Volume.iloc[-20:].mean()),
            flags=("D1 " if x["d_up"] else "") + ("W1 " if x["w_up"] else ""), note=x["note"]))
        if len(plans) >= max_trades: break
    return plans


def ticket(p):
    t, n = p["ticker"], p["shares"]
    return [f"1) BUY  {n} {t}  STP LMT   stop {p['entry_stop']:.2f}  limit {p['entry_lmt']:.2f}   DAY",
            f"2) SELL {n} {t}  STP       stop {p['sl']:.2f}   GTC   (protective stop, full size)",
            f"3) SELL {p['tp1_qty']} {t}  LMT       limit {p['tp1']:.2f}  GTC   (1:1 partial)",
            f"   Runner {p['runner_qty']} sh: trail on 20MA (now {p['ema20']:.2f}) / previous bar low / pivot low. "
            f"After the partial fills, cut stop qty to {p['runner_qty']}."]


def print_plan(verdict, plans, a, label):
    print(f"\n=== TRADE PLAN [{label}] ===")
    if not plans:
        print("No qualifying trades."); return
    for i, p in enumerate(plans, 1):
        print(f"\n#{i} {p['ticker']}  {p['setup']}  score {p['score']:.1f}  {p['flags']}")
        print(f"   ENTRY  buy-stop {p['entry_stop']:.2f}  (limit {p['entry_lmt']:.2f}, do not chase above {p['chase_cap']:.2f})")
        print(f"   STOP   {p['sl']:.2f}   risk/share {p['risk']:.2f}")
        print(f"   TP1    {p['tp1']:.2f} (1:1) sell {p['tp1_qty']} of {p['shares']};  2R ref {p['tp2_ref']:.2f}")
        print(f"   SIZE   {p['shares']} sh = ${p['pos_usd']:,.0f}, risking ${p['risk_usd']:,.0f}   avg vol {p['avg_vol']:,}")
        for line in ticket(p): print("   " + line)
    tr = sum(p["risk_usd"] for p in plans)
    print(f"\nTotal open risk if all fill and stop out: ${tr:,.0f} ({100 * tr / a.account:.2f}% of account)")


CSS = """
:root{--bg:#0b0f14;--card:#141b24;--line:#223041;--tx:#e6edf3;--mut:#8b9bb0;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0 auto;background:var(--bg);color:var(--tx);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:14px 14px 40px;max-width:640px}
.top{display:flex;justify-content:space-between;color:var(--mut);font-size:12px;margin-bottom:10px}
.banner{border-radius:16px;padding:18px;border:1px solid var(--c);background:linear-gradient(135deg,color-mix(in srgb,var(--c) 22%,var(--card)),var(--card));margin-bottom:14px}
.banner b{display:block;font-size:28px;color:var(--c)}.banner span{opacity:.85}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px;margin-bottom:12px}
.card.dim{opacity:.6}.hd{display:flex;align-items:center;gap:8px}.tk{font-size:22px;font-weight:800}
.pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;background:#1e293b;color:var(--acc)}.sc{margin-left:auto;color:var(--mut);font-size:12px}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}.g div{background:#0f151d;border-radius:8px;padding:6px 8px}
.g small{display:block;color:var(--mut);font-size:10px;text-transform:uppercase}.g b{font-size:16px}
.e b{color:var(--acc)}.s b{color:var(--bad)}.t b{color:var(--ok)}
pre{background:#0f151d;border-radius:8px;padding:8px;font-size:11.5px;overflow-x:auto;white-space:pre-wrap;color:var(--mut);margin:8px 0 0}
.note{color:var(--mut);font-size:12px}.empty{background:var(--card);border:1px dashed var(--line);border-radius:12px;padding:16px;color:var(--mut)}
"""


def render_html(verdict, plans, a, asof, tradable, tot_risk):
    col = {"GO": "#22c55e", "SELECTIVE": "#f59e0b", "CAUTIOUS": "#fb923c", "NO-GO": "#ef4444"}[verdict]
    msg = {"GO": "Full-size plan below.",
           "CAUTIOUS": f"VIX elevated but falling, all confirmations met. Graded size {ms.METRICS.get('size_mult', 0):.2f}x, top setups only.",
           "SELECTIVE": "Reduced size, fewer trades. Only the best.",
           "NO-GO": "No trades today. Levels below are a preview only." if plans else "No trades today."}[verdict]
    cards = ""
    for i, p in enumerate(plans, 1):
        tk = "<br>".join(esc(l) for l in ticket(p))
        cards += (f'<div class="card {"" if tradable else "dim"}"><div class="hd"><span class="tk">{esc(p["ticker"])}</span>'
                  f'<span class="pill">{p["setup"]}</span><span class="sc">#{i} &middot; score {p["score"]:.1f}</span></div>'
                  f'<div class="g"><div class="e"><small>Entry (buy-stop)</small><b>{p["entry_stop"]:.2f}</b></div>'
                  f'<div class="s"><small>Stop-loss</small><b>{p["sl"]:.2f}</b></div>'
                  f'<div class="t"><small>TP1 (1:1)</small><b>{p["tp1"]:.2f}</b></div>'
                  f'<div><small>Shares</small><b>{p["shares"]}</b></div>'
                  f'<div><small>Risk $</small><b>{p["risk_usd"]:,.0f}</b></div>'
                  f'<div><small>Position $</small><b>{p["pos_usd"]:,.0f}</b></div></div>'
                  f'<div class="note">Limit {p["entry_lmt"]:.2f} &middot; do not chase above {p["chase_cap"]:.2f} &middot; '
                  f'sell {p["tp1_qty"]} at TP1, runner {p["runner_qty"]} trails 20MA ({p["ema20"]:.2f}) / prev low / pivot &middot; '
                  f'2R ref {p["tp2_ref"]:.2f} &middot; avg vol {p["avg_vol"]:,}<br>{esc(p["flags"])} {esc(p["note"])}</div>'
                  f'<pre>{tk}</pre></div>')
    if not cards: cards = '<div class="empty">No qualifying trades. Patience is a position.</div>'
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    risk_line = f"Total open risk if all stop out: ${tot_risk:,.0f} ({100 * tot_risk / a.account:.2f}% of ${a.account:,.0f})" if plans else ""
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="theme-color" content="#0b0f14"><title>Trade Plan</title><style>{CSS}</style></head><body>'
            f'<div class="top"><span>Trade plan &middot; data to {asof}</span><span>generated {now}</span></div>'
            f'<div class="banner" style="--c:{col}"><b>{verdict}</b><span>{msg}</span></div>{cards}'
            f'<p class="note">{risk_line}</p><p class="note">Levels come from the last daily bar. Enter only on the break, ideally on rising volume; '
            f'skip if price is already above the chase cap at the open. Plan only, not financial advice.</p></body></html>')


def html_path(p):
    if p != "auto": return p
    for d in ("/storage/emulated/0/Download", os.path.expanduser("~/storage/downloads")):
        if os.path.isdir(d) and os.access(d, os.W_OK): return os.path.join(d, "trade_plan.html")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "trade_plan.html")


def parse():
    ap = argparse.ArgumentParser(description="Trade plan from the daily scan")
    ap.add_argument("--universe", choices=["sp500", "watchlist", "file"], default="sp500")
    ap.add_argument("--tickers-file")
    ap.add_argument("--account", type=float, default=5000)
    ap.add_argument("--risk-pct", type=float, default=0.5, help="[ASSUMPTION] %% of account risked per trade")
    ap.add_argument("--max-trades", type=int, default=5, help="[ASSUMPTION]")
    ap.add_argument("--max-pos-pct", type=float, default=25.0, help="[ASSUMPTION] max %% of account in one position")
    ap.add_argument("--tp1-frac", type=float, default=0.33, help="fraction sold at 1:1 (guide: 20-50%%)")
    ap.add_argument("--force", action="store_true", help="show preview levels on NO-GO days (marked do-not-trade)")
    ap.add_argument("--csv"); ap.add_argument("--html", default="auto")
    ap.add_argument("--chunk", type=int, default=20); ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--vix-max", type=float, default=15.0)
    ms.add_caution_args(ap)
    ap.add_argument("--breadth-min", type=float, default=50.0)
    ap.add_argument("--adr-min", type=float, default=4.0); ap.add_argument("--adr-max", type=float, default=8.0)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--base-depth", type=float, default=30.0); ap.add_argument("--near-pct", type=float, default=3.0)
    ap.add_argument("--min-rr", type=float, default=1.5); ap.add_argument("--vol-expand", type=float, default=1.5)
    ap.add_argument("--ext20", type=float, default=3.0); ap.add_argument("--ext50", type=float, default=7.0)
    ap.add_argument("--ext200", type=float, default=2.0)
    return ap.parse_args(sys.argv[1:] or PYDROID_ARGS)


def main():
    a = parse()
    universe = ms.get_universe(a.universe, a.tickers_file)
    data = ms.load(ms.MARKET + ms.INDUSTRY_ETFS, a.chunk, a.pause)
    data.update(ms.load(sorted(set(universe) - set(data)), a.chunk, a.pause))
    if "QQQ" not in data: sys.exit("No market data (check internet access).")
    asof = str(data["QQQ"].index[-1].date())
    verdict, checks = ms.market_context(data, universe, a)
    print(f"Market verdict ({asof}): {verdict}")
    for n, s, d in checks: print(f"  [{s}] {n}: {d}")

    tradable = verdict != "NO-GO"
    cands = []
    if tradable or a.force:
        for t in universe:
            if t in data:
                c, _ = ms.analyze(t, data[t], a); cands += c
    if verdict == "SELECTIVE": mult, mx = 0.5, min(3, a.max_trades)
    elif verdict == "CAUTIOUS": mult, mx = ms.METRICS["size_mult"], min(3, a.max_trades)
    else: mult, mx = 1.0, a.max_trades
    if verdict == "CAUTIOUS": cands = [c for c in cands if c["score"] >= a.caution_min_score]
    plans = build_plan(cands, data, a, mult, mx)
    label = {"GO": "GO", "SELECTIVE": "SELECTIVE - half size",
             "CAUTIOUS": f"CAUTIOUS GO - {ms.METRICS.get('size_mult', 0):.2f}x size, top setups", "NO-GO": "NO-GO PREVIEW - DO NOT TRADE"}[verdict]
    if not tradable and not a.force:
        print("\nNO-GO: no trade plan today. (--force previews levels.)")
    else:
        print_plan(verdict, plans, a, label)
    tot = sum(p["risk_usd"] for p in plans)
    if a.html != "off":
        path = html_path(a.html)
        open(path, "w", encoding="utf-8").write(render_html(verdict, plans, a, asof, tradable, tot))
        print(f"\nPlan page saved: {path}")
    if a.csv and plans:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(plans[0].keys())); w.writeheader(); w.writerows(plans)
        print(f"Saved {a.csv}")


if __name__ == "__main__":
    main()
