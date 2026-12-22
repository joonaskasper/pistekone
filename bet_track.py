"""Vedonlyöntiseuranta: arvioi arkistoidut Pafin kertoimet (tracking/paf_YYYY-MM-DD.json) toteutuneita
ottelutilastoja (tracking/actual_YYYY-MM-DD.csv) vasten.

Käyttö:
  python bet_track.py                       # raportoi toteutuneen ROI:n ja kalibroinnin markkinoittain
  python bet_track.py --min-ev 5 --save     # tallentaa yhteenvedon tracking/bet_summary.json
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import betting as B
import sources as SRC

HERE = Path(__file__).resolve().parent
TRACK = HERE / "tracking"
MK_HIT = {
    "pts1": lambda g, a, s: (g + a) >= 1,
    "pts2": lambda g, a, s: (g + a) >= 2,
    "goal": lambda g, a, s: g >= 1,
    "sog3": lambda g, a, s: s >= 3,
    "sog4": lambda g, a, s: s >= 4,
}


def _find_expected(tdir, date):
    for pat in (f"bets_expected_{date}.csv", f"expected_{date}.csv", f"expected_{date}_*.csv"):
        hits = sorted(glob.glob(str(Path(tdir) / pat)))
        if hits:
            return Path(hits[0])
    return None


def _role_group(role):
    r = str(role or "")
    if r.startswith(("L1", "L2")):
        return "L1-L2"
    if r.startswith(("L3", "L4")):
        return "L3-L4"
    if r.startswith("P"):
        return "D"
    return "muu"


def _pick_pos(cands, role_grp):
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0][1]
    want_d = role_grp == "D"
    hit = [stat for is_d, stat in cands if is_d == want_d]
    return hit[0] if len(hit) == 1 else cands[0][1]


def _match_actual(who, club, role_grp, act_by_team):
    wn = B._norm(who)
    tmap = act_by_team.get(club, {})
    if wn in tmap:
        return _pick_pos(tmap[wn], role_grp)
    parts = wn.split(" ")
    if len(parts) >= 2:
        cands = [item for k, lst in tmap.items() if k.split(" ")[-1] == parts[-1] and k[:1] == parts[0][:1] for item in lst]
        return _pick_pos(cands, role_grp)
    return None


def _ensure_actual(tdir, date, pg):
    """Hakee puuttuvan toteumatiedoston valmiille pelipäivälle, kun ajetaan komentoriviltä."""
    import datetime as dt
    import track as T
    try:
        from zoneinfo import ZoneInfo
        et = dt.datetime.now(ZoneInfo("America/New_York"))
    except Exception:                                        # noqa: BLE001
        et = dt.datetime.utcnow() - dt.timedelta(hours=5)
    now_et = et.date() if et.hour >= 3 else et.date() - dt.timedelta(days=1)
    if dt.date.fromisoformat(date) >= now_et:
        return None
    try:
        act = T.actual_table(date)
        if not act.empty and not T._missing_teams(pg, act):
            out = Path(tdir) / f"actual_{date}.csv"
            act.to_csv(out, index=False, encoding="utf-8-sig")
            return out
    except Exception:                                        # noqa: BLE001
        pass
    return None


def evaluate(tdir=TRACK, min_avail=0.9, fetch_missing=False):
    """Palauttaa DataFrame:n kaikista arvioiduista pelaajavedoista (DNP-pelaajat pois, koska Paf mitätöi)."""
    tdir = Path(tdir)
    rows = []
    for paf_path in sorted(tdir.glob("paf_*.json")):
        date = paf_path.stem.replace("paf_", "")
        act_path = tdir / f"actual_{date}.csv"
        exp_path = _find_expected(tdir, date)
        if exp_path is None:
            continue
        pg = pd.read_csv(exp_path, encoding="utf-8-sig")
        if not act_path.exists() and fetch_missing:
            _ensure_actual(tdir, date, pg)
        if not act_path.exists():
            continue
        paf = json.loads(paf_path.read_text(encoding="utf-8"))
        act = pd.read_csv(act_path, encoding="utf-8-sig")
        players = B.player_table(pg)
        matched, _ = B.match_paf_json(paf, players, [], min_avail=min_avail)

        act_by_team = {}
        sk_act = act[~act["goalie"].astype(str).str.lower().isin(("true", "1"))] if "goalie" in act else act
        for r in sk_act.itertuples():
            tc = SRC.team_code_any(getattr(r, "teamAbbrev", ""))
            nm = B._norm(getattr(r, "name", ""))
            is_d = str(getattr(r, "positionCode", "") or "").strip().upper() == "D"
            if tc and nm:
                act_by_team.setdefault(tc, {}).setdefault(nm, []).append((
                    is_d,
                    (
                        int(getattr(r, "goals", 0) or 0),
                        int(getattr(r, "assists", 0) or 0),
                        int(getattr(r, "shots", 0) or 0),
                    ),
                ))

        for x in matched:
            if x["is_game"] or x["mk"] not in MK_HIT:
                continue
            rg = _role_group(x["role"])
            stat = _match_actual(x["who"], x["club"], rg, act_by_team)
            if stat is None:
                continue                        # ei pelannut (DNP -> mitätöidään)
            hit = int(MK_HIT[x["mk"]](*stat))
            profit = (x["odds"] - 1.0) if hit else -1.0
            rows.append({
                "date": date, "who": x["who"], "club": x["club"], "role": x["role"],
                "role_grp": rg, "mk": x["mk"], "market": x["market"],
                "p": x["p"], "p_vf": x["p_vf"], "odds": x["odds"], "ev": x["ev"],
                "edge": x["edge"], "hit": hit, "profit": profit,
            })
    return pd.DataFrame(rows)


def summarize(df):
    """Laskee yhteenvedot EV-rajoittain, markkinoittain ja rooliryhmittäin."""
    if df.empty:
        return {"days": 0, "n": 0, "by_ev": [], "by_mk": [], "by_role": []}

    def _stats(sub, label):
        n = len(sub)
        if not n:
            return None
        p = sub["p"].to_numpy(float)
        y = sub["hit"].to_numpy(float)
        ll = float(-np.mean(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))))
        return {
            "label": label, "n": int(n), "pred": round(float(p.mean()), 4), "hit": round(float(y.mean()), 4),
            "avg_odds": round(float(sub["odds"].mean()), 2), "profit": round(float(sub["profit"].sum()), 2),
            "roi": round(float(sub["profit"].mean()), 4), "brier": round(float(np.mean((p - y) ** 2)), 4),
            "logloss": round(ll, 4),
        }

    by_ev = [s for thr in (0.0, 0.05, 0.10, 0.15)
             if (s := _stats(df[df["ev"] >= thr], f"EV >= {int(thr * 100)} %")) is not None]
    pos = df[df["ev"] > 0]
    by_mk = [s for mk in ("goal", "pts1", "pts2", "sog3", "sog4")
             if (s := _stats(pos[pos["mk"] == mk], mk)) is not None]
    by_role = [s for rg in ("L1-L2", "L3-L4", "D")
               if (s := _stats(pos[pos["role_grp"] == rg], rg)) is not None]
    return {"days": int(df["date"].nunique()), "n": int(len(df)), "by_ev": by_ev, "by_mk": by_mk, "by_role": by_role}


def _print_table(title, rows):
    print(f"\n{title}")
    if not rows:
        print("  (ei vielä toteutuneita kohteita)")
        return
    print(f"  {'Ryhmä':<14}{'n':>6}{'Enn.':>8}{'Osuma':>8}{'Kerroin':>9}{'Tuotto':>9}{'ROI':>9}{'LogLoss':>9}")
    for r in rows:
        print(f"  {r['label']:<14}{r['n']:>6}{100 * r['pred']:>7.1f}%{100 * r['hit']:>7.1f}%"
              f"{r['avg_odds']:>9.2f}{r['profit']:>+9.2f}{100 * r['roi']:>+8.1f}%{r['logloss']:>9.4f}")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Vedonlyöntiseuranta: Paf-arkisto vs toteumat")
    ap.add_argument("--dir", default=str(TRACK), help="Seurantakansio (oletus tracking)")
    ap.add_argument("--save", action="store_true", help="Tallenna tracking/bet_summary.json")
    a = ap.parse_args(argv)
    df = evaluate(a.dir, fetch_missing=True)
    summ = summarize(df)
    print(f"Vedonlyöntiseuranta: {summ['days']} pelipäivää, {summ['n']} arvioitua pelaajavetoa")
    _print_table("EV-rajoittain (kaikki markkinat):", summ["by_ev"])
    _print_table("Markkinoittain (EV > 0 %):", summ["by_mk"])
    _print_table("Rooliryhmittäin (EV > 0 %):", summ["by_role"])
    if a.save:
        out = Path(a.dir) / "bet_summary.json"
        out.write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nTallennettu: {out}")


if __name__ == "__main__":
    main()
