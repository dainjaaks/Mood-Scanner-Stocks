#!/usr/bin/env python3
"""
Swing ideas (tool #5): long-only swing trade ideas on 4H / 1H charts with daily + weekly confirmation.
Manual-entry assistant: it never connects to a broker and ignores position sizing.

GATE   Runs only "after confirmation from the mood scanner": it reads the latest row of gate_log.csv
       (written by market_scan.py). GO / SELECTIVE / CAUTIOUS = open. NO-GO, missing or stale = closed:
       ideas are then shown as WATCH only, never as actionable.
RULES  Own rules (not the scanner's):
       Context (all required): daily close > 50SMA with 20EMA > 50EMA and rising; not extended
       (< 3 daily ATR above the 20EMA, daily RSI < 78); relative strength: 63-day return beats QQQ;
       weekly close > rising 10-week EMA.
       PULLBACK  4H uptrend, earlier impulse (RSI >= 62), orderly dip to the 4H 20EMA zone on drying
                 volume, holding the 50EMA, then a bullish 4H bar closing above the prior bar's high.
       BREAKOUT  tight 30-bar 4H base under highs on drying volume, then a 4H close above the base high
                 on volume >= 1.3x average.
       RECLAIM   a 4H support level (30-bar low, touched >= 2 times) is swept by 0.2-1.0 ATR (stops taken),
                 then a 4H close back above it within 3 bars; trigger = break of the reclaim bar's high,
                 stop = under the sweep low with a 0.2 ATR buffer. A sweep that has not (yet) reclaimed is
                 listed as SWEPT (watch only, never actionable). Deeper than 1 ATR = a real breakdown, dropped.
       1H is used for timing: a READY idea whose latest 1H close is already above the trigger becomes
       TRIGGERED (1H); a 1H higher-low + close above the 1H 20EMA adds to the grade.
SELF-CHECK  Each setup type is replayed on the scanned stocks' own 1-year 4H history (entry at the signal
       close, structural stop, 2R target, 20 bars). A setup is only ACTIONABLE if it has >= --min-n
       signals, a positive average R, and beats a same-context baseline. Otherwise: WATCH (unvalidated).
       Caveats: in-sample, a hand-picked universe flatters results, and no rule is a guarantee.
MANAGE Optional --positions positions.csv (ticker,entry,stop[,date]): per-position instruction
       (hold / raise stop / partial / exit) from the 4H and daily charts.

PAGE   The HTML report is tap-to-expand: every section header opens/closes; each idea card opens into a chart
       (last 60 4H bars + levels), step-by-step plan, context checks, grade points and numbers; the gate banner shows
       its source; "Rejected setups" lists what was removed and why; the self-check explains each verdict.

Run after the close or pre-market (the script drops a still-forming 1H/4H/daily bar).
  python swing_ideas.py --universe file --tickers-file tickers.txt
  python swing_ideas.py --gate off            (ignore the gate, clearly labelled)
Not financial advice.
"""
import argparse, sys, os, io, time, pickle, csv
import datetime as dt
from html import escape as esc
import numpy as np
import pandas as pd
import market_scan as ms
import gate_log
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
PYDROID_ARGS = []          # e.g. ["--universe", "file", "--tickers-file", "/storage/emulated/0/Download/tickers.txt"]
GATE_OPEN = {"GO", "SELECTIVE", "CAUTIOUS"}
KINDS = ["PULLBACK", "BREAKOUT", "RECLAIM"]
HORIZON, RR = 20, 2.0      # replay: 20 four-hour bars (~10 sessions), 2R target


# ------------------------------------------------------------------ indicators / data
def ema(s, n): return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    ru = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    rd = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ru / rd)


def atr(df, n=14):
    pc = df.Close.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def make_4h(d):
    day = d.index.normalize()
    blk = d.groupby(day).cumcount() // 4                  # US session: 9:30-13:30 and 13:30-16:00
    g = d.assign(day=day, blk=blk).groupby(["day", "blk"])
    o = g.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
              Close=("Close", "last"), Volume=("Volume", "sum"))
    o.index = pd.DatetimeIndex([pd.Timestamp(a) + pd.Timedelta(hours=9.5 + 4 * b) for a, b in o.index])
    return o


def load_1h(tickers, chunk, pause):
    cache = os.path.join(HERE, f"scan_cache_1h1y_{dt.date.today():%Y%m%d}.pkl")
    out = {}
    if os.path.exists(cache):
        try: out = pickle.load(open(cache, "rb"))
        except Exception: out = {}
    todo = [t for t in tickers if t not in out]
    for attempt in range(4):
        if not todo: break
        if attempt:
            print(f"\n1H: waiting {30 * attempt}s, {len(todo)} symbols missing ..."); time.sleep(30 * attempt)
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            try:
                raw = yf.download(part, period="1y", interval="1h", auto_adjust=True,
                                  group_by="ticker", progress=False, threads=False)
                for t in part:
                    try:
                        d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
                        d.index = pd.to_datetime(d.index)
                        if d.index.tz is not None:
                            d.index = d.index.tz_convert("America/New_York").tz_localize(None)
                        if len(d) > 300: out[t] = d
                    except Exception: pass
            except Exception as e:
                print(f"[warn] {e}")
            time.sleep(pause)
            print(f"  1H {min(i + chunk, len(todo))}/{len(todo)}", end="\r")
            pickle.dump(out, open(cache, "wb"))
        todo = [t for t in todo if t not in out]
        if len(todo) < 0.05 * max(1, len(tickers)): break
    print()
    return out


def session_in_progress():
    """New York 'now' if the US session is still running (a bar may be forming), else None."""
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    if now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) < (16, 0): return now
    return None


def drop_forming(h1, h4, d, now):
    """Remove bars that are still forming. Only active while the session is running."""
    if now is None: return h1, h4, d
    today = now.normalize()
    h1 = h1[~((h1.index.normalize() == today) & (h1.index + pd.Timedelta(hours=1) > now))]
    early = (now.hour, now.minute) < (13, 30)
    h4 = h4[~((h4.index.normalize() == today) & ((h4.index.hour >= 13) | early))]
    d = d[d.index.normalize() < today]
    return h1, h4, d


# ------------------------------------------------------------------ context (daily / weekly) and setups (4H)
def daily_ctx(d, qret63, a):
    c = d.Close; e20, e50, s50, ad = ema(c, 20), ema(c, 50), c.rolling(50).mean(), atr(d)
    o = pd.DataFrame(index=d.index)
    o["up"] = (c > s50) & (e20 > e50) & (e20 > e20.shift(5))
    o["notext"] = ((c - e20) / ad) < a.max_ext
    o["rsi_ok"] = rsi(c) < a.max_rsi_d
    o["rs"] = c.pct_change(63) > qret63.reindex(d.index)
    o["ok"] = o.up & o.notext & o.rsi_ok & o.rs
    return o.fillna(False).astype(bool)


def weekly_ctx(d):
    w = ms.weekly(d); we = ema(w.Close, 10)
    return pd.DataFrame({"ok": (w.Close > we) & (we > we.shift(2))}).fillna(False).astype(bool)


def align(idx4, dctx, wctx):
    """Attach the last COMPLETED daily/weekly context to every 4H bar (no look-ahead)."""
    day = idx4.normalize()
    key = day.where(idx4.hour >= 13, day - pd.Timedelta(days=1))   # first 4H block: previous day's daily bar
    dd = dctx.reindex(key, method="ffill"); dd.index = idx4
    ww = wctx.reindex(day, method="ffill"); ww.index = idx4         # weekly labels are week-end Sundays
    return dd.fillna(False).astype(bool), ww.fillna(False).astype(bool)


def reclaim_signals(h4, a4, trend_ok, a):
    """Sweep-and-reclaim of a 4H support. Walks the bars once (no look-ahead: every value on bar t only
    uses bars <= t). Returns arrays: ready, trig, swept, stop, level, sup, depth (ATRs below support)."""
    o, h, l, c = (h4[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    n, W = len(c), a.sup_bars
    ad = a4.values
    sup = pd.Series(l).shift(1).rolling(W).min().values            # prior W-bar low, excluding bar t
    touches = np.zeros(n)
    if n > W:                                                       # bars within 0.5 ATR of the support
        lv = np.concatenate([[np.nan], l[:-1]])
        win = np.lib.stride_tricks.sliding_window_view(lv, W)       # win[j] = l[j-1 .. j+W-2]
        touches[W - 1:] = (win <= (sup + .5 * ad)[W - 1:, None]).sum(axis=1)
    ok = (touches >= 2) & trend_ok
    ready, trig, swept = (np.zeros(n, bool) for _ in range(3))
    stop, level, supo, depth = (np.full(n, np.nan) for _ in range(4))
    cand = None                                                    # [support, flush bar, lowest low, reclaim bar, level, triggered]
    for t in range(n):
        if np.isnan(sup[t]) or np.isnan(ad[t]): continue
        if ok[t] and l[t] < sup[t] - a.sweep_min * ad[t] and l[t] >= sup[t] - a.sweep_max * ad[t]:
            cand = [sup[t], t, l[t], None, None, False]            # a (new) sweep: stops below support were taken
        elif cand is not None:
            cand[2] = min(cand[2], l[t])
        if cand is None: continue
        S, f, low, r, lvl, done = cand
        if low < S - a.sweep_max * ad[f] or t - f > 6:             # deeper than the limit = real breakdown / stale
            cand = None; continue
        if r is None:
            if t - f > 2: cand = None; continue                    # no reclaim within 3 bars
            if c[t] > S:
                cand[3], cand[4] = t, h[t]; r, lvl = t, h[t]
                ready[t] = True
            else:
                swept[t] = True
        else:
            if c[t] <= S: cand = None; continue                    # lost the level again: idea is dead
            if not done and t - r <= 3:
                if c[t] > lvl and c[t] > o[t]: trig[t] = True; cand[5] = True
                else: ready[t] = True
            else: continue
        stop[t] = low - .2 * ad[t]; level[t] = lvl if lvl is not None else S; supo[t] = S
        depth[t] = (S - low) / ad[t]
    return dict(ready=ready, trig=trig, swept=swept, stop=stop, level=level, sup=supo, depth=depth)


def setups_4h(h4, a):
    o, h, l, c, v = h4.Open, h4.High, h4.Low, h4.Close, h4.Volume
    a4, e20, e50, r4 = atr(h4), ema(c, 20), ema(c, 50), rsi(c)
    trend = (e20 > e50) & (e50 > e50.shift(10))
    # pullback
    hi30 = h.rolling(30).max()
    depth = (hi30 - l.rolling(3).min()) / a4
    formed = (trend & (r4.rolling(30).max() >= 62) & (depth >= 1.0) & (depth <= 4.0)
              & (l.rolling(4).min() <= e20 * 1.003) & (c.rolling(4).min() >= e50 * 0.995)
              & (v.rolling(6).mean() < v.rolling(30).mean()) & (r4.rolling(6).min() <= 48))
    formed3 = formed.rolling(3).max().fillna(0).astype(bool)
    trig_bar = (c > o) & (c > h.shift(1)) & (c > e20)
    pb_trig, pb_ready = formed3 & trig_bar, formed3 & ~trig_bar
    # breakout from a tight base
    base_hi, base_lo = h.rolling(30).max(), l.rolling(30).min()
    base_ok = (((base_hi - base_lo) <= a.base_atr * a4) & (v.rolling(10).mean() < v.rolling(30).mean())
               & (c > e50) & (e20 > e50))
    volx = v >= 1.3 * v.rolling(20).mean()
    bo_trig = base_ok.shift(1, fill_value=False) & (c > base_hi.shift(1)) & (c > o) & volx
    bo_ready = base_ok & (c >= base_hi - 1.2 * a4) & ~bo_trig
    rc = reclaim_signals(h4, a4, (e50 > e50.shift(10)).fillna(False).values, a)
    ix = h4.index
    return pd.DataFrame(dict(
        a4=a4, e20=e20, e50=e50, r4=r4, hi30=hi30, volx=volx, volavg=v >= v.rolling(20).mean(),
        rc_trig=pd.Series(rc["trig"], ix), rc_ready=pd.Series(rc["ready"], ix), rc_swept=pd.Series(rc["swept"], ix),
        rc_stop=pd.Series(rc["stop"], ix), rc_level=pd.Series(rc["level"], ix),
        rc_sup=pd.Series(rc["sup"], ix), rc_depth=pd.Series(rc["depth"], ix),
        pb_trig=pb_trig, pb_ready=pb_ready, bo_trig=bo_trig, bo_ready=bo_ready,
        pb_stop=l.rolling(6).min() - .25 * a4, bo_stop=l.rolling(10).min() - .25 * a4,
        pb_level=h.rolling(2).max(), bo_level=base_hi, prev_high=h.shift(1),
        voldry=v.rolling(6).mean() < v.rolling(30).mean(), trend=trend))


# ------------------------------------------------------------------ self-check: replay of the rules on history
def simulate(h, l, c, entry, stop, N=HORIZON, rr=RR):
    """R multiple per bar: +rr if the 2R target is hit first, -1 if the stop is hit first (stop first
    when both trade in one bar), else the mark-to-market R after N bars. NaN where undefined."""
    n = len(c); risk = entry - stop; tgt = entry + rr * risk
    R = np.full(n, np.nan); done = np.zeros(n, bool)
    if n <= N + 1: return R
    for k in range(1, N + 1):
        hk, lk = np.full(n, np.nan), np.full(n, np.nan)
        hk[:-k], lk[:-k] = h[k:], l[k:]
        stp, tg = lk <= stop, hk >= tgt
        R[~done & stp] = -1.0
        R[~done & tg & ~stp] = rr
        done |= stp | tg
    cN = np.full(n, np.nan); cN[:-N] = c[N:]
    und = ~done
    R[und] = ((cN - entry) / risk)[und]
    R[~(risk > 0)] = np.nan; R[-N:] = np.nan
    return R


def dedupe(idx, gap=6):
    out, last = [], -10 ** 9
    for i in idx:
        if i - last >= gap: out.append(i); last = i
    return out


def calibrate_one(h4, S, ctx_ok):
    """Returns {kind: R array of signal episodes, 'BASE': R array of baseline bars}."""
    h, l, c = h4.High.values, h4.Low.values, h4.Close.values
    a4 = S.a4.values; res = {}
    for kind, trig, stop in (("PULLBACK", S.pb_trig, S.pb_stop), ("BREAKOUT", S.bo_trig, S.bo_stop),
                             ("RECLAIM", S.rc_trig, S.rc_stop)):
        stp = stop.values; risk = c - stp
        R = simulate(h, l, c, c, stp)
        m = (trig.values & ctx_ok & (risk >= .6 * a4) & (risk <= 3.5 * a4) & ~np.isnan(R))
        res[kind] = R[dedupe(np.flatnonzero(m))]
    Rb = simulate(h, l, c, c, c - 1.5 * a4)                    # baseline: any bar in the same context
    res["BASE"] = Rb[ctx_ok & S.trend.values & ~np.isnan(Rb)][::4]
    return res


def summarise(pool, min_n):
    base = np.concatenate(pool["BASE"]) if pool["BASE"] else np.array([])
    bavg = float(base.mean()) if len(base) else 0.0
    out = {}
    for k in KINDS:
        r = np.concatenate(pool[k]) if pool[k] else np.array([])
        n = len(r); avg = float(r.mean()) if n else 0.0
        out[k] = dict(n=n, avg=avg, hit=float((r >= RR - 1e-9).mean() * 100) if n else 0.0,
                      loss=float((r <= -1 + 1e-9).mean() * 100) if n else 0.0, base=bavg, base_n=len(base),
                      min_n=min_n, valid=bool(n >= min_n and avg > 0 and avg > bavg))
    return out


# ------------------------------------------------------------------ live ideas
def one_h_confirm(h1):
    c, l = h1.Close, h1.Low
    return bool(c.iloc[-1] > ema(c, 20).iloc[-1] and l.iloc[-4:].min() > l.iloc[-12:-4].min())


def build_ideas(sym, h1, h4, dctx, wctx, calib, gate_open, a):
    S = setups_4h(h4, a); dd, ww = align(h4.index, dctx, wctx)
    ctx = bool(dd.ok.iloc[-1] and ww.ok.iloc[-1])
    last = S.iloc[-1]; a4 = float(last.a4); px4 = float(h4.Close.iloc[-1]); px1 = float(h1.Close.iloc[-1])
    ideas, rejected = [], []                         # rejected: list of (ticker, kind, why)
    dl, wl = dd.iloc[-1], ww.iloc[-1]
    ctx_checks = [(f"Daily trend: close > 50SMA, 20EMA > 50EMA and rising", bool(dl.up)),
                  (f"Daily not extended (< {a.max_ext:g} ATR above the 20EMA)", bool(dl.notext)),
                  (f"Daily RSI < {a.max_rsi_d:g}", bool(dl.rsi_ok)),
                  ("63-day return beats QQQ", bool(dl.rs)),
                  ("Weekly close above a rising 10-week EMA", bool(wl.ok))]
    nb = 60; tail = h4.iloc[-nb:]
    bars = dict(o=[round(float(x), 2) for x in tail.Open], h=[round(float(x), 2) for x in tail.High],
                l=[round(float(x), 2) for x in tail.Low], c=[round(float(x), 2) for x in tail.Close],
                e20=[round(float(x), 2) for x in S.e20.iloc[-nb:]], e50=[round(float(x), 2) for x in S.e50.iloc[-nb:]])
    snap = [("Last 4H close", f"{px4:.2f}"), ("Last 1H close", f"{px1:.2f}"), ("4H ATR(14)", f"{a4:.2f}"),
            ("4H 20EMA / 50EMA", f"{float(last.e20):.2f} / {float(last.e50):.2f}"), ("4H RSI(14)", f"{float(last.r4):.0f}")]
    for kind, tk, rd, stp, lvl in (("PULLBACK", "pb_trig", "pb_ready", "pb_stop", "pb_level"),
                                   ("BREAKOUT", "bo_trig", "bo_ready", "bo_stop", "bo_level"),
                                   ("RECLAIM", "rc_trig", "rc_ready", "rc_stop", "rc_level")):
        trig, ready = bool(last[tk]), bool(last[rd])
        swept = kind == "RECLAIM" and bool(last.rc_swept)
        if not (trig or ready or swept): continue
        if not ctx:
            failed = [t for t, ok in ctx_checks if not ok]
            rejected.append((sym, kind, "context failed: " + "; ".join(failed))); continue
        stop = float(last[stp])
        if swept:                                    # watch only: level to win back is the support itself
            level = float(last.rc_sup); entry = level; risk = entry - stop; room = 99.0
            state = "SWEPT - wait for a 4H close back above support"
        else:
            level = float(last[lvl]) + .01
            entry = px4 if trig else level
            risk = entry - stop
            if not (.6 * a4 <= risk <= 3.5 * a4):
                rejected.append((sym, kind, f"risk {risk / a4:.2f} ATR is outside the 0.6-3.5 ATR window")); continue
            room = (float(last.hi30) - entry) / risk if kind != "BREAKOUT" and last.hi30 > entry else 99.0
            if kind != "BREAKOUT" and room < 1.2:
                rejected.append((sym, kind, f"only {room:.1f}R of room to the prior high (needs 1.2R)")); continue
        if swept: pass
        elif trig:
            ref = level if kind == "RECLAIM" else float(last.prev_high)
            state = "TRIGGERED (4H)" if px4 - ref <= .8 * a4 else "EXTENDED - wait for retest"
        elif px1 > level and px1 <= level + .8 * a4: state = "TRIGGERED (1H)"; entry = px1; risk = entry - stop
        else: state = "READY"
        h1c = one_h_confirm(h1)
        pts = [("1H higher low + above 1H 20EMA", h1c), ("volume drying up", bool(last.voldry)),
               ("4H RSI 45-68", 45 <= float(last.r4) <= 68), ("room >= 2.5R", room >= 2.5),
               ("daily close above daily 20EMA", bool(dctx.close_above.iloc[-1]) if "close_above" in dctx else True)]
        if kind == "BREAKOUT": pts[1] = ("breakout volume >= 1.3x" if trig else "base dry-up", bool(last.volx) if trig else bool(last.voldry))
        if kind == "RECLAIM":
            pts[1] = ("reclaim volume >= 20-bar average", bool(last.volavg))
            pts[2] = (f"shallow sweep ({float(last.rc_depth):.1f} ATR, <= 0.6)", bool(float(last.rc_depth) <= .6))
        score = sum(p[1] for p in pts); grade = "A" if score >= 4 else "B" if score == 3 else "C"
        st = calib.get(kind, {})
        reasons = []
        if swept: reasons.append("not reclaimed yet: price is still under support")
        if not gate_open: reasons.append("gate closed")
        if not st.get("valid"): reasons.append("setup not validated on history")
        if gate_open and a.cautious and grade != "A": reasons.append("CAUTIOUS gate: grade A only")
        actionable = not reasons and state.startswith(("TRIGGERED", "READY"))
        e20v = float(last.e20)
        facts = [("Risk per share", f"{risk:.2f}  ({risk / a4:.1f} ATR, {risk / entry * 100:.1f}% of entry)"),
                 ("Room to prior 30-bar high", "open air" if room >= 99 else f"{room:.1f}R")]
        if kind == "RECLAIM":
            facts += [("Support", f"{float(last.rc_sup):.2f}" if not np.isnan(last.rc_sup) else "n/a"),
                      ("Sweep depth", f"{float(last.rc_depth):.2f} ATR below support")]
        if kind == "BREAKOUT": facts.append(("Base high to clear", f"{float(last.bo_level):.2f}"))
        gain1, gain2 = 1.5 * risk, 3 * risk
        if swept:
            steps = [f"Do nothing yet. Price is under the support at {level:.2f}.",
                     f"If a 4H bar closes back above {level:.2f}, this becomes a READY idea within 3 bars of the sweep.",
                     "If no reclaim comes within 3 bars, or the sweep low breaks by more than 1 ATR, forget it."]
        else:
            if state.startswith("EXTENDED"): steps = [f"Price already ran more than 0.8 ATR past the trigger. Do not chase.",
                                                      f"Wait for a pullback toward {level:.2f} and a fresh 4H bar that holds it."]
            elif state.startswith("TRIGGERED"): steps = [f"Triggered. Entry zone is the trigger {level:.2f} up to the chase limit {level + .8 * a4:.2f}; above that, skip it."]
            else: steps = [f"Buy-stop at {level:.2f} (a break of this level triggers the idea). Skip it if price opens above {level + .8 * a4:.2f}."]
            steps += [f"Initial stop {stop:.2f}. If it trades there the idea is wrong: exit.",
                      f"T1 {entry + gain1:.2f} (1.5R): consider a partial and a stop at breakeven.",
                      f"T2 {entry + gain2:.2f} (3R): take more or trail the rest under the 4H 20EMA (now {e20v:.2f}) or the latest 4H higher low."]
        ideas.append(dict(ticker=sym, kind=kind, state=state, grade=grade, actionable=actionable, reasons=reasons,
                          level=level, entry=entry, stop=stop, risk=risk, t1=entry + 1.5 * risk, t2=entry + 3 * risk,
                          chase=level + .8 * a4, room=room, px4=px4, px1=px1, a4=a4,
                          evidence=[("+ " if ok else "- ") + t for t, ok in pts], stats=st,
                          facts=facts, steps=steps, ctx_checks=ctx_checks, snap=snap, bars=bars,
                          sup=(float(last.rc_sup) if kind == "RECLAIM" and not np.isnan(last.rc_sup) else None)))
    return ideas, rejected


# ------------------------------------------------------------------ management of open positions
def manage(pos, h1, h4, d):
    entry, stop = pos["entry"], pos["stop"]; risk = entry - stop
    px = float(h1.Close.iloc[-1]); a4 = float(atr(h4).iloc[-1])
    e20, e50 = ema(h4.Close, 20).iloc[-1], ema(h4.Close, 50).iloc[-1]
    R = (px - entry) / risk if risk > 0 else float("nan")
    trail = max([x for x in (e20 - .25 * a4, h4.Low.iloc[-6:].min() - .1 * a4) if x < px] + [stop])
    notes = []
    if d is not None and len(d) > 25 and d.Close.iloc[-1] < ema(d.Close, 20).iloc[-1]: notes.append("daily close below 20EMA")
    if pos.get("date"):
        try:
            days = (pd.Timestamp.now().normalize() - pd.Timestamp(pos["date"])).days
            if days > 14 and R < .5: notes.append(f"time stop: {days} days held, under +0.5R")
        except Exception: pass
    if px <= stop: act = "EXIT - price is at or below your stop"
    elif h4.Close.iloc[-1] < e50: act = "EXIT or cut - 4H closed below the 50EMA (trend damaged)"
    elif R >= 3: act = f"Take partial profit; trail tight under {trail:.2f}"
    elif R >= 1.5: act = f"Partial optional; raise stop to at least {max(trail, entry):.2f}"
    elif R >= 1: act = f"Consider a partial; stop to breakeven {entry:.2f}"
    else: act = f"HOLD; stop stays {stop:.2f}"
    nb = 60; tail = h4.iloc[-nb:]; r2 = lambda s: [round(float(x), 2) for x in s]
    bars = dict(o=r2(tail.Open), h=r2(tail.High), l=r2(tail.Low), c=r2(tail.Close),
                e20=r2(ema(h4.Close, 20).iloc[-nb:]), e50=r2(ema(h4.Close, 50).iloc[-nb:]))
    facts = [("Open risk per share", f"{risk:.2f} ({risk / a4:.1f} ATR)" if risk > 0 else "stop is not below entry"),
             ("Distance to stop", f"{(px - stop) / a4:.1f} ATR ({(px / stop - 1) * 100:.1f}%)"),
             ("4H 20EMA / 50EMA", f"{e20:.2f} / {e50:.2f}"), ("4H ATR(14)", f"{a4:.2f}"),
             ("Trail idea", f"{trail:.2f}")]
    return dict(ticker=pos["ticker"], entry=entry, stop=stop, px=px, R=R, trail=trail, action=act, notes=notes,
                t1=entry + 1.5 * risk, t2=entry + 3 * risk, bars=bars, facts=facts)


# ------------------------------------------------------------------ gate
def read_gate(a, qdate):
    if a.gate == "off": return dict(verdict="GATE OFF", open=True, note="gate disabled by --gate off")
    if a.gate in ("GO", "SELECTIVE", "CAUTIOUS", "NO-GO"):
        return dict(verdict=a.gate, open=a.gate in GATE_OPEN, note="set manually")
    path = a.gate_file or gate_log.default_path()
    rows = [r for r in gate_log.read_log(path) if r["verdict"]]
    if not rows: return dict(verdict="NO GATE DATA", open=False, note="no gate log yet: run market_scan.py first")
    r = rows[-1]; age = (pd.Timestamp(qdate) - pd.Timestamp(r["date"])).days
    if age > 3: return dict(verdict="STALE GATE", open=False, note=f"last mood scan row is {r['date']} ({age} days old)")
    return dict(verdict=r["verdict"], open=r["verdict"] in GATE_OPEN, date=r["date"], vix=r.get("vix"),
                regime=r.get("regime"), note=f"mood scanner {r['date']}")


# ------------------------------------------------------------------ output
CSS = """
:root{--bg:#0b0f14;--card:#141b24;--line:#223041;--tx:#e6edf3;--mut:#8b9bb0;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0 auto;background:var(--bg);color:var(--tx);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:14px 14px 40px;max-width:680px}
.top{display:flex;justify-content:space-between;color:var(--mut);font-size:12px;margin-bottom:10px}
h2{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin:0}
h4{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin:14px 0 6px}
details>summary{list-style:none;cursor:pointer;-webkit-tap-highlight-color:transparent}details>summary::-webkit-details-marker{display:none}
.chev{flex:none;width:8px;height:8px;border-right:2px solid var(--mut);border-bottom:2px solid var(--mut);transform:rotate(-45deg);transition:transform .15s;margin:0 4px}
details[open]>summary .chev{transform:rotate(45deg)}
.sec{margin-top:18px}.sec>summary{display:flex;align-items:center;gap:8px;padding:10px 2px;border-bottom:1px solid var(--line)}
.sec>summary h2{flex:1}.sec-body{padding-top:12px}
.cnt{font-size:11px;font-weight:700;color:var(--tx);background:#1e293b;border-radius:99px;padding:1px 8px}
.tools{display:flex;gap:8px;margin:2px 0 0}.tools button{background:#1e293b;color:var(--tx);border:1px solid var(--line);border-radius:99px;padding:5px 12px;font-size:12px}
.banner{border-radius:16px;padding:0;border:1px solid var(--c);background:linear-gradient(135deg,color-mix(in srgb,var(--c) 22%,var(--card)),var(--card))}
.banner>summary{display:flex;align-items:center;gap:8px;padding:16px 18px}.banner .bt{flex:1}
.banner .bt b{display:block;font-size:26px;color:var(--c);font-weight:700}.banner span.s2{opacity:.85;font-size:14px}.banner .more{padding:0 18px 16px;border:0;margin:0}
.card{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--c);border-radius:14px;padding:12px;margin-bottom:12px}
.card.dim{opacity:.7}.hd{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.tk{font-size:22px;font-weight:800}
.pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;background:#1e293b;color:var(--c)}.pill.g{color:var(--tx)}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}.g div{background:#0f151d;border-radius:8px;padding:6px 8px}
.g small{display:block;color:var(--mut);font-size:10px;text-transform:uppercase}.g b{font-size:16px}
.e b{color:var(--acc)}.s b{color:var(--bad)}.t b{color:var(--ok)}
.ev{color:var(--mut);font-size:12px;margin:2px 0}.why{color:var(--warn);font-size:12px;margin-top:4px}
.hint{display:flex;align-items:center;gap:4px;color:var(--mut);font-size:11px;margin-top:2px}.hint .chev{margin-left:auto}
.more{border-top:1px solid var(--line);margin-top:10px;padding-top:4px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:13px}.kv span{color:var(--mut)}.kv b{font-weight:600;text-align:right}
.chk{list-style:none;padding:0;margin:0;font-size:13px}.chk li{padding:2px 0 2px 22px;position:relative}
.chk li:before{position:absolute;left:0;font-weight:800}.chk .y:before{content:"\\2713";color:var(--ok)}.chk .n:before{content:"\\2717";color:var(--bad)}
ol.st{margin:0;padding-left:20px;font-size:13px}ol.st li{margin-bottom:4px}
svg.ch{width:100%;height:auto;display:block;background:#0f151d;border-radius:8px}
svg .up{stroke:var(--ok);fill:var(--ok)}svg .dn{stroke:var(--bad);fill:var(--bad)}svg line{stroke-width:1}
svg .e20{fill:none;stroke:var(--acc);stroke-width:1;opacity:.8}svg .e50{fill:none;stroke:#94a3b8;stroke-width:1;opacity:.7}
svg .lv{stroke-dasharray:4 3;stroke-width:1.2}svg .le{stroke:var(--acc)}svg .ls{stroke:var(--bad)}svg .lt{stroke:var(--ok)}svg .lw{stroke:var(--warn)}
svg text{font-size:9.5px;font-weight:700;stroke:none}svg text.le{fill:var(--acc)}svg text.ls{fill:var(--bad)}svg text.lt{fill:var(--ok)}svg text.lw{fill:var(--warn)}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right;color:var(--mut)}th:first-child,td:first-child{text-align:left;color:var(--tx)}
td.l{text-align:left;color:var(--mut)}
.note{color:var(--mut);font-size:12px}.empty{background:var(--card);border:1px dashed var(--line);border-radius:12px;padding:16px;color:var(--mut)}
.rules{color:var(--mut);font-size:12.5px;padding-left:18px}.rules li{margin-bottom:5px}
a{color:var(--acc)}
"""

KIND_DOC = {
    "PULLBACK": "4H uptrend (20EMA above a rising 50EMA) with an earlier impulse (RSI >= 62), then an orderly dip of 1-4 ATR into the "
                "20EMA zone that holds the 50EMA, on drying volume, with RSI cooled to 48 or lower. Trigger: a bullish 4H bar closing above "
                "the prior bar's high and the 20EMA. Stop: lowest low of the last 6 bars minus 0.25 ATR.",
    "BREAKOUT": "A tight 30-bar 4H base (no taller than {base_atr:g} ATR) under its highs on drying volume, price above a rising 50EMA. "
                "Trigger: a 4H close above the base high on at least 1.3x average volume. Stop: lowest low of the last 10 bars minus 0.25 ATR.",
    "RECLAIM": "A 4H support (the {sup_bars}-bar low, touched at least twice) is swept by {sweep_min:g}-{sweep_max:g} ATR, then a 4H bar closes back above it within "
               "3 bars. Trigger: a bullish 4H close above the reclaim bar's high. Stop: the sweep low minus 0.2 ATR. Deeper than "
               "{sweep_max:g} ATR counts as a real breakdown. Needs a rising 4H 50EMA.",
}


def kv(pairs):
    return '<div class="kv">' + "".join(f"<span>{esc(str(k))}</span><b>{esc(str(v))}</b>" for k, v in pairs) + "</div>"


def checks(items):
    return '<ul class="chk">' + "".join(f'<li class="{"y" if ok else "n"}">{esc(t)}</li>' for t, ok in items) + "</ul>"


def chart_svg(b, lines, W=360, H=176):
    """Last N 4H candles, 20/50EMA and horizontal levels. Pure SVG, no libraries."""
    n = len(b["c"])
    if n < 5: return ""
    PL, PR, PT, PB = 4, 82, 8, 8
    xs = (W - PL - PR) / n
    lines = [(lab, v, cls) for lab, v, cls in lines if v is not None and v == v]
    vals = list(b["l"]) + list(b["h"]) + [v for _, v, _ in lines]
    lo, hi = min(vals), max(vals); pad = (hi - lo) * .04 or 1.0; lo -= pad; hi += pad
    y = lambda v: PT + (hi - v) / (hi - lo) * (H - PT - PB)
    out = []
    for i in range(n):
        x = PL + (i + .5) * xs; cl = "up" if b["c"][i] >= b["o"][i] else "dn"
        top, bot = y(max(b["o"][i], b["c"][i])), y(min(b["o"][i], b["c"][i]))
        out.append(f'<line class="{cl}" x1="{x:.1f}" x2="{x:.1f}" y1="{y(b["h"][i]):.1f}" y2="{y(b["l"][i]):.1f}"/>'
                   f'<rect class="{cl}" x="{x - xs * .32:.1f}" y="{top:.1f}" width="{xs * .64:.1f}" height="{max(bot - top, 1):.1f}"/>')
    for key in ("e50", "e20"):
        pts = " ".join(f"{PL + (i + .5) * xs:.1f},{y(v):.1f}" for i, v in enumerate(b[key]))
        out.append(f'<polyline class="{key}" points="{pts}"/>')
    last_y = -99.0
    for yy, lab, v, cls in sorted(((y(v), lab, v, cls) for lab, v, cls in lines), key=lambda t: t[0]):
        out.append(f'<line class="lv {cls}" x1="{PL}" x2="{W - PR}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        ty = max(yy, last_y + 11); last_y = ty
        out.append(f'<text class="{cls}" x="{W - PR + 4}" y="{ty + 3:.1f}">{esc(lab)} {v:.2f}</text>')
    return (f'<svg class="ch" viewBox="0 0 {W} {H}" role="img" aria-label="Last {n} four-hour bars with the trade levels">'
            + "".join(out) + "</svg>"
            f'<div class="ev">Last {n} 4H bars. Blue line: 4H 20EMA. Grey line: 4H 50EMA. Dashed lines: the levels of this idea.</div>')


def sec(title, body, count=None, open_=False):
    cnt = f'<span class="cnt">{count}</span>' if count is not None else ""
    return (f'<details class="sec"{" open" if open_ else ""}><summary><h2>{esc(title)}</h2>{cnt}<span class="chev"></span></summary>'
            f'<div class="sec-body">{body}</div></details>')


def idea_card(x):
    col = "var(--ok)" if x["actionable"] else "var(--mut)"
    st = x["stats"]
    stat = (f"{st['n']} past signals, avg {st['avg']:+.2f}R, target hit {st['hit']:.0f}% / stopped {st['loss']:.0f}% "
            f"(same-context baseline {st['base']:+.2f}R)" if st else "none")
    why = f'<div class="why">Not actionable: {esc("; ".join(x["reasons"]))}</div>' if x["reasons"] else ""
    room = "open air" if x["room"] >= 99 else f'{x["room"]:.1f}R to prior high'
    swept = x["state"].startswith("SWEPT")
    if swept:
        lines = [("support", x["level"], "lw"), ("sweep stop", x["stop"], "ls")]
        top = (f'<div class="hd"><span class="tk">{esc(x["ticker"])}</span><span class="pill">{x["kind"]}</span><span class="pill">SWEPT</span></div>'
               f'<div class="g"><div class="e"><small>Support to win back (4H close)</small><b>{x["level"]:.2f}</b></div>'
               f'<div class="s"><small>Sweep low - buffer</small><b>{x["stop"]:.2f}</b></div>'
               f'<div><small>Last 4H close</small><b>{x["px4"]:.2f}</b></div></div>')
        col = "var(--warn)"
    else:
        lines = [("entry", x["level"], "le"), ("stop", x["stop"], "ls"), ("T1", x["t1"], "lt")] + ([("support", x["sup"], "lw")] if x.get("sup") else [])
        top = (f'<div class="hd"><span class="tk">{esc(x["ticker"])}</span><span class="pill">{x["kind"]}</span>'
               f'<span class="pill">{esc(x["state"])}</span><span class="pill g">grade {x["grade"]}</span></div>'
               f'<div class="g"><div class="e"><small>Entry / trigger</small><b>{x["level"]:.2f}</b></div>'
               f'<div class="s"><small>Stop</small><b>{x["stop"]:.2f}</b></div>'
               f'<div class="t"><small>T1 1.5R</small><b>{x["t1"]:.2f}</b></div>'
               f'<div><small>T2 3R</small><b>{x["t2"]:.2f}</b></div>'
               f'<div><small>Risk / share</small><b>{x["risk"]:.2f}</b></div>'
               f'<div><small>Do not chase above</small><b>{x["chase"]:.2f}</b></div></div>'
               f'<div class="ev">Last 4H {x["px4"]:.2f} &middot; last 1H {x["px1"]:.2f} &middot; {room}</div>')
    ev = [(e[2:], e.startswith("+")) for e in x["evidence"]]
    more = (chart_svg(x["bars"], lines) if x.get("bars") else "")
    more += "<h4>What to do</h4><ol class=\"st\">" + "".join(f"<li>{esc(s)}</li>" for s in x["steps"]) + "</ol>"
    more += "<h4>Context checks (daily and weekly)</h4>" + checks(x["ctx_checks"])
    more += "<h4>Grade points</h4>" + checks(ev)
    more += "<h4>Numbers</h4>" + kv(x["facts"] + x["snap"])
    more += f'<h4>History of this setup</h4><div class="ev">{esc(stat)}</div>{why}'
    return (f'<div class="card {"" if x["actionable"] else "dim"}" style="--c:{col}"><details><summary>{top}'
            f'<div class="hint">Tap for chart, steps and checks<span class="chev"></span></div></summary>'
            f'<div class="more">{more}</div></details></div>')


def manage_card(m):
    col = "var(--bad)" if m["action"].startswith("EXIT") else "var(--ok)" if m["R"] >= 1 else "var(--acc)"
    notes = f'<div class="why">{esc("; ".join(m["notes"]))}</div>' if m["notes"] else ""
    lines = [("entry", m["entry"], "le"), ("stop", m["stop"], "ls"), ("T1", m["t1"], "lt"), ("trail", m["trail"], "lw")]
    top = (f'<div class="hd"><span class="tk">{esc(m["ticker"])}</span><span class="pill">{m["R"]:+.2f}R</span></div>'
           f'<div class="ev" style="font-size:14px;color:var(--tx);margin:6px 0">{esc(m["action"])}</div>'
           f'<div class="g"><div><small>Last</small><b>{m["px"]:.2f}</b></div><div class="s"><small>Stop</small><b>{m["stop"]:.2f}</b></div>'
           f'<div class="e"><small>Trail idea</small><b>{m["trail"]:.2f}</b></div></div>{notes}')
    more = (chart_svg(m["bars"], lines) if m.get("bars") else "")
    more += ("<h4>Levels</h4>" + kv([("Entry", f'{m["entry"]:.2f}'), ("T1 1.5R", f'{m["t1"]:.2f}'), ("T2 3R", f'{m["t2"]:.2f}')])
             + "<h4>Numbers</h4>" + kv(m.get("facts", []))
             + '<div class="ev" style="margin-top:6px">Trail idea = the highest of: your stop, 4H 20EMA - 0.25 ATR, and the last 6 lows - 0.1 ATR, counting only levels under the current price.</div>')
    return (f'<div class="card" style="--c:{col}"><details><summary>{top}'
            f'<div class="hint">Tap for chart and numbers<span class="chev"></span></div></summary><div class="more">{more}</div></details></div>')


def valid_why(s):
    mn = s.get("min_n", 30)
    return [(f"Enough history: {s['n']} signals (needs {mn})", s["n"] >= mn),
            (f"Positive average: {s['avg']:+.2f}R", s["avg"] > 0),
            (f"Beats the same-context baseline: {s['avg']:+.2f}R vs {s['base']:+.2f}R", s["avg"] > s["base"])]


def render_html(gate, ideas, mgmt, calib, asof, rej, scanned, a=None):
    col = "#22c55e" if gate["open"] else "#ef4444"
    head = {"GO": "GATE OPEN", "SELECTIVE": "GATE OPEN (selective)", "CAUTIOUS": "GATE OPEN (cautious)",
            "GATE OFF": "GATE OFF"}.get(gate["verdict"], "GATE CLOSED")
    rej_list = rej if isinstance(rej, list) else []
    n_rej = len(rej_list) if isinstance(rej, list) else int(rej or 0)
    act = [x for x in ideas if x["actionable"]]; watch = [x for x in ideas if not x["actionable"]]
    par = dict(base_atr=getattr(a, "base_atr", 5.0), sup_bars=getattr(a, "sup_bars", 30),
               sweep_min=getattr(a, "sweep_min", .2), sweep_max=getattr(a, "sweep_max", 1.0))

    gpairs = [("Verdict", gate["verdict"]), ("Source", gate["note"])]
    if gate.get("vix"): gpairs.append(("VIX", gate["vix"]))
    if gate.get("regime"): gpairs.append(("VIX regime", gate["regime"]))
    gdoc = ("GO, SELECTIVE and CAUTIOUS keep the gate open. NO-GO, a missing log or a log older than 3 days closes it: ideas are then listed as watch only. "
            "CAUTIOUS (elevated but falling VIX) additionally limits actionable ideas to grade A.")
    gate_html = (f'<details class="banner" style="--c:{col}"><summary><div class="bt"><b>{head}</b><span class="s2">{esc(gate["verdict"])} &middot; {esc(gate["note"])}'
                 f'{" &middot; VIX " + esc(str(gate["vix"])) if gate.get("vix") else ""}{" &middot; " + esc(str(gate["regime"])) if gate.get("regime") else ""}</span></div>'
                 f'<span class="chev"></span></summary><div class="more">{kv(gpairs)}<div class="note" style="margin-top:8px">{esc(gdoc)}</div>'
                 f'<div class="note" style="margin-top:8px">Mood scanner pages: <a href="index.html">dashboard</a> &middot; <a href="plan.html">trade plan</a> &middot; '
                 f'<a href="gate_review.html">gate review</a></div></div></details>')

    sections = ""
    if mgmt: sections += sec("Manage open positions", "".join(manage_card(m) for m in mgmt), len(mgmt), True)
    sections += sec("Actionable ideas", "".join(idea_card(x) for x in act) or
                    '<div class="empty">None right now. No setup passed the gate, the context checks and the history check together. '
                    'Open the other sections to see what was close.</div>', len(act), True)
    if watch: sections += sec("Watch only (not actionable)", "".join(idea_card(x) for x in watch), len(watch), False)

    if rej_list:
        rows = "".join(f"<tr><td>{esc(t)}</td><td class='l'>{esc(k)}</td><td class='l'>{esc(w)}</td></tr>" for t, k, w in rej_list[:80])
        more = f'<div class="note" style="margin-top:6px">Showing the first 80 of {len(rej_list)}.</div>' if len(rej_list) > 80 else ""
        sections += sec("Rejected setups (and why)", f'<div class="note" style="margin-bottom:8px">The pattern fired on the latest 4H bar but a rule removed it.</div>'
                        f'<table><tr><th>Stock</th><th style="text-align:left">Setup</th><th style="text-align:left">Reason</th></tr>{rows}</table>{more}', len(rej_list), False)

    tb = "".join(f"<tr><td>{k}</td><td>{s['n']}</td><td>{s['avg']:+.2f}</td><td>{s['hit']:.0f}%</td><td>{s['loss']:.0f}%</td>"
                 f"<td>{s['base']:+.2f}</td><td>{'yes' if s['valid'] else 'no'}</td></tr>" for k, s in calib.items())
    per = ""
    for k, s in calib.items():
        nums = kv([("Signals replayed", s["n"]), ("Average result", "%+.2fR" % s["avg"]), ("Hit the 2R target", "%.0f%%" % s["hit"]),
                   ("Stopped out", "%.0f%%" % s["loss"]), ("Baseline (any bar, same context)", "%+.2fR on %d bars" % (s["base"], s.get("base_n", 0)))])
        rule = esc(KIND_DOC.get(k, "").format(**par))
        okc = "var(--ok)" if s["valid"] else "var(--mut)"
        lab = "VALID" if s["valid"] else "NOT VALID"
        per += (f'<details class="card" style="--c:{okc}"><summary><div class="hd"><span class="tk" style="font-size:17px">{k}</span>'
                f'<span class="pill">{lab}</span><span class="chev" style="margin-left:auto"></span></div></summary>'
                f'<div class="more"><h4>Rule</h4><div class="ev">{rule}</div>'
                f'<h4>Why {lab.lower()}</h4>{checks(valid_why(s))}<h4>Numbers</h4>{nums}</div></details>')
    sections += sec("Self-check of the rules", f'<table><tr><th>Setup</th><th>Signals</th><th>Avg R</th><th>Hit 2R</th><th>Stopped</th><th>Baseline R</th><th>Valid</th></tr>{tb}</table>'
                    f'<div class="note" style="margin:6px 0 12px">Replay on the scanned stocks, 1 year of 4H bars. Entry at the signal close, structural stop, 2R target, 20 bars. '
                    f'Valid = enough signals, positive average R and better than the baseline. In-sample on a hand-picked list, so it flatters: '
                    f'a filter that can only remove ideas, not proof. Tap a setup for its rule and why it passed or failed.</div>{per}', None, False)

    rules = ("<li>Entry only on the trigger (buy-stop above it) and never above the 'do not chase' level.</li>"
             "<li>Stop under the structure shown. If it breaks, the idea is wrong: exit.</li>"
             "<li>T1 1.5R: consider a partial and a stop at breakeven. T2 3R: trail the rest under the 4H 20EMA or the latest 4H higher low.</li>"
             "<li>Exit warnings: a 4H close below the 50EMA, a daily close below the 20EMA, a failed breakout back into its base, "
             "or (RECLAIM) a 4H close back under the support that was reclaimed.</li>"
             "<li>SWEPT cards are never actionable: they only tell you a support was undercut. Wait for the close back above it.</li>")
    sections += sec("How to use", f'<ul class="rules">{rules}</ul>', None, False)
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="theme-color" content="#0b0f14"><title>Swing Ideas</title><style>{CSS}</style></head><body>'
            f'<div class="top"><span>Swing ideas &middot; data to {asof}</span><span>generated {dt.datetime.now():%Y-%m-%d %H:%M}</span></div>'
            f'{gate_html}'
            f'<div class="note" style="margin:8px 2px">{scanned} stocks scanned &middot; {len(act)} actionable &middot; {len(watch)} watch &middot; '
            f'{n_rej} setups rejected by the context, risk or room checks.</div>'
            f'<div class="tools"><button onclick="setAll(true)">Open all</button><button onclick="setAll(false)">Close all</button></div>{sections}'
            f'<p class="note" style="margin-top:22px">Manual-entry assistant: no broker connection, no position sizing. Not financial advice.</p>'
            f'<script>function setAll(o){{document.querySelectorAll("details").forEach(function(d){{d.open=o}})}}</script></body></html>')


def out_path(p):
    if p != "auto": return p
    for d in ("/storage/emulated/0/Download", os.path.expanduser("~/storage/downloads")):
        if os.path.isdir(d) and os.access(d, os.W_OK): return os.path.join(d, "swing_ideas.html")
    return os.path.join(HERE, "swing_ideas.html")


def read_positions(path):
    if not path or not os.path.exists(path): return []
    out = []
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        try: out.append(dict(ticker=r["ticker"].upper(), entry=float(r["entry"]), stop=float(r["stop"]), date=r.get("date", "")))
        except (KeyError, ValueError): print(f"[warn] skipped position row: {r}")
    return out


def get_universe(a):
    if a.universe == "file":
        return sorted({x.strip().upper() for x in open(a.tickers_file).read().replace(",", " ").split() if x.strip()})
    try:
        import requests
        html = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
        for t in pd.read_html(io.StringIO(html)):
            if "Ticker" in t.columns and len(t) > 50: return sorted(str(x).replace(".", "-") for x in t["Ticker"])
    except Exception as e:
        print(f"[warn] Nasdaq-100 list unavailable ({e})")
    sys.exit("Use --universe file --tickers-file tickers.txt")


def parse():
    ap = argparse.ArgumentParser(description="Swing trade ideas on 4H/1H with daily+weekly confirmation")
    ap.add_argument("--universe", choices=["file", "nasdaq100"], default="file")
    ap.add_argument("--tickers-file", default=os.path.join(HERE, "tickers.txt"))
    ap.add_argument("--gate", default="auto", help="auto (read gate_log.csv) | GO|SELECTIVE|CAUTIOUS|NO-GO | off")
    ap.add_argument("--gate-file")
    ap.add_argument("--positions", help="CSV: ticker,entry,stop[,date]")
    ap.add_argument("--min-n", type=int, default=30, help="min historical signals for a setup to be actionable")
    ap.add_argument("--max-ext", type=float, default=3.0, help="[ASSUMPTION] max daily ATRs above the 20EMA")
    ap.add_argument("--max-rsi-d", type=float, default=78.0, help="[ASSUMPTION] max daily RSI")
    ap.add_argument("--base-atr", type=float, default=5.0, help="[ASSUMPTION] max base range in 4H ATRs")
    ap.add_argument("--sup-bars", type=int, default=30, help="[ASSUMPTION] RECLAIM: 4H bars defining the support (prior low)")
    ap.add_argument("--sweep-min", type=float, default=0.2, help="[ASSUMPTION] RECLAIM: min sweep below support, in 4H ATRs")
    ap.add_argument("--sweep-max", type=float, default=1.0, help="[ASSUMPTION] RECLAIM: deeper than this = real breakdown")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--html", default="auto"); ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args(sys.argv[1:] or PYDROID_ARGS)
    a.cautious = False
    return a


def main():
    a = parse()
    universe = get_universe(a)
    positions = read_positions(a.positions)
    need = sorted(set(universe) | {p["ticker"] for p in positions})
    print(f"Loading daily data for {len(need) + 1} symbols ...")
    daily = ms.load(["QQQ"] + need, a.chunk, a.pause)
    hourly = load_1h(need, a.chunk, a.pause)
    if "QQQ" not in daily: sys.exit("No market data (check internet access).")
    now = session_in_progress()
    if now is not None: print("[note] US session in progress: dropping still-forming bars. Best run after the close.")
    qret = daily["QQQ"].Close.pct_change(63)
    gate = read_gate(a, daily["QQQ"].index[-1]); a.cautious = gate["verdict"] == "CAUTIOUS"
    print(f"Gate: {gate['verdict']} ({gate['note']})")

    frames, pool = {}, {"PULLBACK": [], "BREAKOUT": [], "RECLAIM": [], "BASE": []}
    for t in need:
        if t not in hourly or t not in daily: continue
        h1 = hourly[t]; h4 = make_4h(h1); d = daily[t]
        h1, h4, d = drop_forming(h1, h4, d, now)
        if len(h4) < 120 or len(d) < 120: continue
        dctx, wctx = daily_ctx(d, qret, a), weekly_ctx(d)
        dctx["close_above"] = d.Close > ema(d.Close, 20)
        frames[t] = (h1, h4, d, dctx, wctx)
        if t in universe:
            S = setups_4h(h4, a); dd, ww = align(h4.index, dctx, wctx)
            r = calibrate_one(h4, S, (dd.ok & ww.ok).values)
            for k in pool: pool[k].append(r[k])
    calib = summarise(pool, a.min_n)
    print("\nSelf-check on history:")
    for k, s in calib.items():
        print(f"  {k:<9} signals {s['n']:>4}  avg {s['avg']:+.2f}R  hit2R {s['hit']:.0f}%  stopped {s['loss']:.0f}%  "
              f"baseline {s['base']:+.2f}R  -> {'VALID' if s['valid'] else 'not valid'}")

    ideas, rej = [], []
    for t in universe:
        if t not in frames: continue
        h1, h4, d, dctx, wctx = frames[t]
        i, r = build_ideas(t, h1, h4, dctx, wctx, calib, gate["open"], a)
        ideas += i; rej += r
    ideas.sort(key=lambda x: (not x["actionable"], x["grade"], -x["stats"].get("avg", 0) if x["stats"] else 0))
    ideas = ideas[:a.top * 2]
    mgmt = [manage(p, frames[p["ticker"]][0], frames[p["ticker"]][1], frames[p["ticker"]][2])
            for p in positions if p["ticker"] in frames]

    print(f"\n=== IDEAS ({sum(x['actionable'] for x in ideas)} actionable, {sum(not x['actionable'] for x in ideas)} watch) ===")
    for x in ideas:
        tag = "ACTION" if x["actionable"] else "watch "
        print(f"[{tag}] {x['ticker']:<6}{x['kind']:<9}{x['state']:<24}grade {x['grade']}  entry {x['level']:.2f}  stop {x['stop']:.2f}  "
              f"T1 {x['t1']:.2f}  T2 {x['t2']:.2f}  chase<= {x['chase']:.2f}" + (f"   ({'; '.join(x['reasons'])})" if x["reasons"] else ""))
    for m in mgmt: print(f"[MANAGE] {m['ticker']:<6}{m['R']:+.2f}R  {m['action']}")
    if a.html != "off":
        p = out_path(a.html)
        open(p, "w", encoding="utf-8").write(render_html(gate, ideas, mgmt, calib, str(daily["QQQ"].index[-1].date()), rej,
                                                          len([t for t in universe if t in frames]), a))
        print(f"\nPage saved: {p}")


if __name__ == "__main__":
    main()
