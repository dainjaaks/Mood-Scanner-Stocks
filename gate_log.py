"""Daily gate log: one CSV row per trading day with the market-gate inputs, the verdict and the
watchlist (ticker|setup|trigger|stop|score), written by market_scan.py and reviewed by gate_review.py."""
import csv, os

FIELDS = ["date", "source", "verdict", "qqq_state", "qqq_close", "qqq_ema20", "vix", "iwm_state",
          "breadth_pct", "adv_pct", "ind_up", "ind_above20", "ind_n", "bo_ok", "bo_fail",
          "regime", "size_mult", "vix_5d_chg", "vix_pctile", "n_cands", "cands"]
_SPECIAL = {"date", "source", "verdict", "n_cands", "cands"}


def default_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_log.csv")


def make_row(date, source, verdict, m, cands, top=15):
    row = {k: "" for k in FIELDS}
    row.update(date=date, source=source, verdict=verdict)
    for k in FIELDS:
        if k not in _SPECIAL and k in m:
            row[k] = round(m[k], 4) if isinstance(m[k], float) else m[k]
    row["n_cands"] = len(cands)
    row["cands"] = ";".join(f"{c['ticker']}|{c['setup']}|{c['trigger']:.4f}|{c['stop']:.4f}|{c['score']:.1f}"
                            for c in cands[:top])
    return row


def read_log(path):
    if not os.path.exists(path): return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(path, row):
    """Replace a same-date row, except a backfilled row never overwrites a live one."""
    rows = read_log(path)
    old = [r for r in rows if r["date"] == row["date"]]
    if old and old[0].get("source") == "live" and row["source"] == "backfill":
        return
    rows = [r for r in rows if r["date"] != row["date"]] + [row]
    rows.sort(key=lambda r: r["date"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def parse_cands(s):
    out = []
    for part in (s or "").split(";"):
        p = part.split("|")
        if len(p) == 5:
            out.append(dict(ticker=p[0], setup=p[1], trigger=float(p[2]), stop=float(p[3]), score=float(p[4])))
    return out
