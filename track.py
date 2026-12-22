"""
Mallin tarkkuuden seuranta: illan ennusteet talteen ja seuraavana päivänä vertailu toteutuneisiin pisteisiin.

Toteutuneet fantasypisteet lasketaan NHL:n virallisista ottelukohtaisista tilastoista (api.nhle.com) täsmälleen
samalla pisteytyksellä kuin malli (config.SCORING): maalit, syötöt, alivoimapisteet, laukaukset, blokit,
voittolaukauskilpailun maalit ja kaikki kynnysbonukset; maalivahdeilta voitto, jatkoaikatappio, päästetyt,
torjunnat, 35+ torjuntaa ja nollapeli.

run_dfs.bat ajaa tämän automaattisesti:
  python track.py evaluate                       # aiempien iltojen toteumat + yhteenveto
  python track.py record --budget 106 [--max-per-team 3]   # tämän illan ennusteet talteen
Muut:
  python track.py report                         # yhteenveto uudelleen
  python track.py ask                            # kysyy eilisen dailyjen palkkarajat (run_dfs.bat tekee tämän)
  python track.py cutline 2026-10-29 0.23 138.5 --entries 246 --winner 182.2   # palkkaraja talteen käsin
  python track.py actual 2026-10-29              # yhden illan toteutuneet pisteet (tarkistusta varten)
Tiedostot: kansio tracking\\ (expected_<pvm>.csv, actual_<pvm>.csv, log.csv, lineups.csv, cutlines.csv)
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import config as C
import model as M
import sources as SRC

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.join(HERE, "tracking")
# NHL:n vanha stats/rest-rajapinta (säilytetty välimuisti- ja testiyhteensopivuutta varten; 16.12.2026 alkaen
# api.nhle.com palauttaa gameDate-haussa 400 Unsupported request, joten ensisijainen haku käyttää api-web.nhle.comia).
API = ("https://api.nhle.com/stats/rest/en/{kind}?isAggregate=false&isGame=true&start={start}&limit={limit}"
       "&sort=%5B%7B%22property%22:%22playerId%22,%22direction%22:%22ASC%22%7D%5D&cayenneExp={exp}")
API_PAGE = 100
WEB_SCORE = "https://api-web.nhle.com/v1/score/{date}"
WEB_GAME = "https://api-web.nhle.com/v1/gamecenter/{gid}/{kind}"


# ---------------------------------------------------------------------------
# Toteutuneet tilastot ja pisteet
# ---------------------------------------------------------------------------
def _toi_sec(s):
    if not s or ":" not in str(s):
        return 0
    try:
        m, sec = str(s).split(":", 1)
        return int(m) * 60 + int(sec)
    except ValueError:
        return 0


def _cache_exists(url, cache):
    if not cache:
        return False
    return os.path.exists(os.path.join(cache, hashlib.sha1(url.encode()).hexdigest()[:16] + ".bin"))


def _fetch(kind, date, cache, fresh=False):
    exp = f'gameDate="{date}"%20and%20gameTypeId=2'
    rows, start = [], 0
    while start < 20000:
        raw = SRC.http_get(API.format(kind=kind, start=start, limit=API_PAGE, exp=exp), cache_dir=cache,
                           max_age_h=0 if fresh else 24 * 365)
        j = json.loads(raw) if raw else {}
        d = j.get("data") or []
        if not d:
            break
        rows += d
        start += len(d)
        total = j.get("total")
        if (total is not None and start >= int(total)) or (total is None and len(d) < API_PAGE):
            break
    df = pd.DataFrame(rows)
    if len(df) and {"playerId", "gameId"} <= set(df.columns):
        df = df.drop_duplicates(["playerId", "gameId"], keep="last").reset_index(drop=True)
    return df


def _fetch_rest_actuals(date, cache, fresh=False):
    sk = _fetch("skater/summary", date, cache, fresh)
    if sk.empty:
        return pd.DataFrame(), pd.DataFrame()
    rt = _fetch("skater/realtime", date, cache, fresh)
    so = _fetch("skater/shootout", date, cache, fresh)
    gl = _fetch("goalie/summary", date, cache, fresh)
    sk = sk[["playerId", "skaterFullName", "teamAbbrev", "positionCode", "gameId", "goals", "assists", "points",
             "shots", "shGoals", "shPoints", "timeOnIcePerGame"]].copy()
    if not rt.empty:
        sk = sk.merge(rt[["playerId", "gameId", "blockedShots"]], on=["playerId", "gameId"], how="left")
    else:
        sk["blockedShots"] = 0
    if not so.empty:
        sk = sk.merge(so[["playerId", "gameId", "shootoutGoals"]], on=["playerId", "gameId"], how="left")
    else:
        sk["shootoutGoals"] = 0
    sk = sk.fillna({"blockedShots": 0, "shootoutGoals": 0, "shGoals": 0, "shPoints": 0})
    if not gl.empty:
        gl = gl[["playerId", "goalieFullName", "teamAbbrev", "gameId", "gamesStarted", "wins", "losses", "otLosses",
                 "goalsAgainst", "saves", "shotsAgainst", "shutouts", "timeOnIce"]].copy().fillna(0)
    return sk, gl


def _fetch_web_actuals(date, cache, fresh=False):
    """Hakee yhden NHL-pelipäivän toteutuneet tilastot api-web.nhle.com-rajapinnasta (score + boxscore + landing + pbp)."""
    sc_raw = SRC.http_get(WEB_SCORE.format(date=date), cache_dir=cache, max_age_h=0 if fresh else 1)
    sc = json.loads(sc_raw) if sc_raw else {}
    games = [g for g in (sc.get("games") or []) if g.get("gameType") == 2 and g.get("gameState") in ("OFF", "FINAL")]
    if not games:
        return pd.DataFrame(), pd.DataFrame()
    age = 0 if fresh else 24 * 365
    sk_rows, gl_rows = [], []
    for g in games:
        gid = int(g["id"])
        bs = json.loads(SRC.http_get(WEB_GAME.format(gid=gid, kind="boxscore"), cache_dir=cache, max_age_h=age))
        ld = json.loads(SRC.http_get(WEB_GAME.format(gid=gid, kind="landing"), cache_dir=cache, max_age_h=age))
        full_names = {}
        try:
            pbp = json.loads(SRC.http_get(WEB_GAME.format(gid=gid, kind="play-by-play"), cache_dir=cache, max_age_h=age))
            for rs in pbp.get("rosterSpots") or []:
                fn = (rs.get("firstName") or {}).get("default", "")
                ln = (rs.get("lastName") or {}).get("default", "")
                full_names[int(rs["playerId"])] = f"{fn} {ln}".strip()
        except Exception:                                        # noqa: BLE001
            pass
        sh_g, sh_p = {}, {}
        scoring = (ld.get("summary") or {}).get("scoring") or []
        for per in scoring:
            for gl in per.get("goals") or []:
                if gl.get("strength") == "sh" and gl.get("playerId"):
                    pid = int(gl["playerId"])
                    sh_g[pid] = sh_g.get(pid, 0) + 1
                    sh_p[pid] = sh_p.get(pid, 0) + 1
                    for ast in gl.get("assists") or []:
                        if ast.get("playerId"):
                            apid = int(ast["playerId"])
                            sh_p[apid] = sh_p.get(apid, 0) + 1
        so_g = {}
        so_obj = (ld.get("summary") or {}).get("shootout") or {}
        events = so_obj.get("events", []) if isinstance(so_obj, dict) else (so_obj if isinstance(so_obj, list) else [])
        for ev in events:
            if ev.get("result") == "goal" and ev.get("playerId"):
                pid = int(ev["playerId"])
                so_g[pid] = so_g.get(pid, 0) + 1
        pbg = bs.get("playerByGameStats") or {}
        for side in ("homeTeam", "awayTeam"):
            abbrev = (bs.get(side) or {}).get("abbrev", "")
            ts = pbg.get(side) or {}
            for p in (ts.get("forwards") or []) + (ts.get("defense") or []):
                pid = int(p["playerId"])
                nm = full_names.get(pid) or (p.get("name") or {}).get("default", "")
                sk_rows.append({
                    "playerId": pid, "skaterFullName": nm, "teamAbbrev": abbrev,
                    "positionCode": p.get("position", ""), "gameId": gid,
                    "goals": int(p.get("goals", 0) or 0), "assists": int(p.get("assists", 0) or 0),
                    "points": int(p.get("points", 0) or 0), "shots": int(p.get("sog", 0) or 0),
                    "blockedShots": int(p.get("blockedShots", 0) or 0),
                    "shGoals": sh_g.get(pid, 0), "shPoints": sh_p.get(pid, 0),
                    "shootoutGoals": so_g.get(pid, 0), "timeOnIcePerGame": _toi_sec(p.get("toi")),
                })
            played_gl = [x for x in (ts.get("goalies") or []) if _toi_sec(x.get("toi")) > 0]
            opp_reg_ot_goals = sum(
                1 for per in scoring if (per.get("periodDescriptor") or {}).get("periodType") != "SO"
                for gl in per.get("goals") or []
                if ((gl.get("teamAbbrev") or {}).get("default") if isinstance(gl.get("teamAbbrev"), dict)
                    else gl.get("teamAbbrev")) != abbrev
            )
            for x in played_gl:
                pid = int(x["playerId"])
                nm = full_names.get(pid) or (x.get("name") or {}).get("default", "")
                dec = str(x.get("decision") or "").upper()
                ga = int(x.get("goalsAgainst", 0) or 0)
                shutout = 1 if (len(played_gl) == 1 and ga == 0 and opp_reg_ot_goals == 0) else 0
                gl_rows.append({
                    "playerId": pid, "goalieFullName": nm, "teamAbbrev": abbrev, "gameId": gid,
                    "gamesStarted": 1 if x.get("starter") else 0,
                    "wins": 1 if dec == "W" else 0, "losses": 1 if dec == "L" else 0,
                    "otLosses": 1 if dec == "O" else 0,
                    "goalsAgainst": ga, "saves": int(x.get("saves", 0) or 0),
                    "shotsAgainst": int(x.get("shotsAgainst", 0) or 0), "shutouts": shutout,
                    "timeOnIce": _toi_sec(x.get("toi")),
                })
    sk = pd.DataFrame(sk_rows)
    gl = pd.DataFrame(gl_rows)
    if len(sk):
        sk = sk.drop_duplicates(["playerId", "gameId"], keep="last").reset_index(drop=True)
    if len(gl):
        gl = gl.drop_duplicates(["playerId", "gameId"], keep="last").reset_index(drop=True)
    return sk, gl


def fetch_actuals(date, cache=None, fresh=False):
    """Yhden NHL-pelipäivän toteutuneet tilastot: (kenttäpelaajat, maalivahdit). fresh=True ohittaa välimuistin."""
    cache = cache or os.path.join(TRACK, "raw")
    rest_url = API.format(kind="skater/summary", start=0, limit=API_PAGE, exp=f'gameDate="{date}"%20and%20gameTypeId=2')
    if not fresh and not _cache_exists(WEB_SCORE.format(date=date), cache) and _cache_exists(rest_url, cache):
        return _fetch_rest_actuals(date, cache, fresh)
    return _fetch_web_actuals(date, cache, fresh)


def skater_points(sk, S=None):
    S = S or C.SCORING
    d = pd.DataFrame(index=sk.index)
    d["a_goals"] = S["goal"] * sk["goals"]
    d["a_assists"] = S["assist"] * sk["assists"]
    d["a_sh"] = S["sh_point_bonus"] * sk["shPoints"]
    d["a_shots"] = S["shot_on_goal"] * sk["shots"]
    d["a_blocks"] = S["blocked_shot"] * sk["blockedShots"]
    d["a_so"] = S["shootout_goal"] * sk["shootoutGoals"]
    d["a_bonus"] = (S["shots_5plus_bonus"] * (sk["shots"] >= 5) + S["blocks_3plus_bonus"] * (sk["blockedShots"] >= 3)
                    + S["points_3plus_bonus"] * (sk["points"] >= 3) + S["hat_trick_bonus"] * (sk["goals"] >= 3))
    d["actual"] = d.sum(axis=1)
    return d


def goalie_points(gl, S=None):
    S = S or C.SCORING
    d = pd.DataFrame(index=gl.index)
    d["a_win"] = S["g_win"] * gl["wins"]
    d["a_otl"] = S["g_otl"] * gl["otLosses"]
    d["a_ga"] = S["g_goal_against"] * gl["goalsAgainst"]
    d["a_saves"] = S["g_save"] * gl["saves"]
    d["a_bonus"] = S["g_saves_35plus_bonus"] * (gl["saves"] >= 35) + S["g_shutout"] * gl["shutouts"]
    d["actual"] = d.sum(axis=1)
    return d


def actual_table(date, cache=None, fresh=False):
    sk, gl = fetch_actuals(date, cache, fresh)
    if sk.empty:
        return pd.DataFrame()
    a = pd.concat([sk[["playerId", "skaterFullName", "teamAbbrev", "positionCode", "goals", "assists", "shots", "blockedShots",
                       "shPoints", "shootoutGoals"]].rename(columns={"skaterFullName": "name"}), skater_points(sk)], axis=1)
    a["goalie"] = False
    if not gl.empty:
        g = pd.concat([gl[["playerId", "goalieFullName", "teamAbbrev", "gamesStarted", "wins", "otLosses", "goalsAgainst",
                           "saves", "shutouts"]].rename(columns={"goalieFullName": "name"}), goalie_points(gl)], axis=1)
        g["goalie"] = True
        a = pd.concat([a, g], ignore_index=True)
    a["date"] = date
    return a


# ---------------------------------------------------------------------------
# Ennusteiden talletus ja vertailu
# ---------------------------------------------------------------------------
def _rules_file():
    """Dailyn sääntötiedosto: ympäristömuuttuja DFS_RULES (run_dfs.bat ... 6p asettaa rules_6.json),
    muuten rules_daily.json, muuten rules.json."""
    e = os.environ.get("DFS_RULES", "").strip()
    if e:
        p = e if os.path.isabs(e) else os.path.join(HERE, e)
        if os.path.exists(p):
            return p
    p = os.path.join(HERE, "rules_daily.json")
    return p if os.path.exists(p) else os.path.join(HERE, "rules.json")


def _rules(budget=None, max_team=None):
    r = json.load(open(_rules_file(), encoding="utf-8"))
    if budget is not None:
        r["budget"] = budget
    if max_team is not None:
        r["max_per_team"] = max_team or None
    return r


def _slate(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) or str(x) == "nan" else str(x)


def _tag(date, slate):
    return f"{date}_{slate}" if slate else date


def _split_tag(name):
    """'2026-10-31_ilta' -> ('2026-10-31', 'ilta'); '2026-10-30' -> ('2026-10-30', '')."""
    return name[:10], name[11:]


def _clean_full_name(s):
    """Poistaa Pafin omistuslistojen toistetun etukirjaimen ("Jack J. Hughes" -> "Jack Hughes",
    "Marcus M.Foligno" -> "Marcus Foligno", "Albert Al.Johansson" -> "Albert Johansson")."""
    s = str(s or "").strip()
    m = re.match(r"^([^\W\d_]{2,})\s+([^\W\d_]{1,3})\.\s*(\S.*)$", s)
    if m and m.group(1).lower().startswith(m.group(2).lower()):
        return f"{m.group(1)} {m.group(3)}"
    return s


def _norm_own_name(s):
    return M.norm_name(_clean_full_name(s))


def _canon_club(t):
    return SRC.team_code_any(t) or str(t or "").strip().upper()


def _slate_names(slate):
    return {"ilta": "illan", "yo": "yön"}.get(slate, slate)


def record(out_dir, budget=None, max_team=None):
    pg = pd.read_csv(os.path.join(out_dir, "expected_points_per_game.csv"), encoding="utf-8-sig")
    dates = sorted(pg["date"].astype(str).unique())
    if len(dates) != 1:
        print(f"  Seuranta: ohitetaan ({len(dates)} päivää yhdessä ajossa)")
        return
    date = dates[0]
    if dt.date.fromisoformat(date) < SRC.nhl_today():
        print(f"  Seuranta: {date} on jo mennyt, ennusteita ei tallenneta (ne eivät olisi ennen ottelua tehtyjä)")
        return
    slate = _slate(pg["slate"].iloc[0]) if "slate" in pg and len(pg) else ""
    os.makedirs(TRACK, exist_ok=True)
    pg.to_csv(os.path.join(TRACK, f"expected_{_tag(date, slate)}.csv"), index=False, encoding="utf-8-sig")
    try:                                                     # mallin paras kokoonpano illalle
        import optimize as OPT
        pr = pd.read_csv(os.path.join(out_dir, "expected_points_rounds.csv"), encoding="utf-8-sig")
        sols = OPT.solve(pr, _rules(budget, max_team), alternatives=1)
        if sols:
            ids = [int(x) for x in sols[0][0]["PlayerID"]]
            lp = os.path.join(TRACK, "lineups.csv")
            old = pd.read_csv(lp, encoding="utf-8-sig") if os.path.exists(lp) else pd.DataFrame()
            if len(old):
                osl = old["slate"].map(_slate) if "slate" in old else pd.Series("", index=old.index)
                old = old[~((old["date"].astype(str) == date) & (osl == slate))]
            row = pd.DataFrame([{"date": date, "slate": slate, "budget": budget, "players": " ".join(map(str, ids)),
                                 "expected": round(sols[0][3], 2)}])
            pd.concat([old, row], ignore_index=True).to_csv(lp, index=False, encoding="utf-8-sig")
    except Exception as e:                                   # noqa: BLE001
        print(f"  Seuranta: kokoonpanoa ei tallennettu ({e})")
    print(f"  Seuranta: {date}{' (' + _slate_names(slate) + ' daily)' if slate else ''} ennusteet tallennettu ({len(pg)} pelaajaa)")


def _match(exp, act):
    """Ennusteet ja toteumat yhteen: ensin NHL-tunnuksella, sitten nimellä + joukkueella."""
    e = exp.copy()
    a = act.copy()
    a["n"] = a["name"].map(M.norm_name)
    a["tm"] = a["teamAbbrev"].map(SRC.canon_team)
    e["n"] = (e["FName"].fillna("") + " " + e["Name"].fillna("").map(M._strip_initial)).map(M.norm_name)
    e["tm"] = e["Club"].map(SRC.team_code_any)
    e["is_g"] = e["Position"] == "goalkeeper"
    by_id = {(int(r.playerId), bool(r.goalie)): i for i, r in a.iterrows()}
    by_name, by_last = {}, {}
    a["ln"] = a["name"].astype(str).str.split().str[-1].map(M.norm_name)
    for i, r in a.iterrows():
        by_name.setdefault((r.n, r.tm, bool(r.goalie)), []).append(i)
        by_last.setdefault((r.ln, r.tm, bool(r.goalie)), []).append(i)
    pc = a["positionCode"] if "positionCode" in a else pd.Series(np.nan, index=a.index)

    def pick(c, pos, first=False):
        """Saman niminen pelaaja samassa joukkueessa (esim. kaksi Elias Petterssonia): pelipaikka ratkaisee.
        Vanhoissa toteumatiedostoissa pelipaikkaa ei ole: first=True ottaa ensimmäisen (aiempi toiminta)."""
        if len(c) <= 1:
            return c[0] if c else None
        want_d = pos == "defender"
        hit = [i for i in c if pd.notna(pc.get(i)) and (str(pc.get(i)) == "D") == want_d]
        if len(hit) == 1:
            return hit[0]
        return c[0] if first and not any(pd.notna(pc.get(i)) for i in c) else None
    idx = []
    for r in e.itertuples():
        j = None
        if "nhl_id" in e and pd.notna(getattr(r, "nhl_id", np.nan)):
            j = by_id.get((int(r.nhl_id), bool(r.is_g)))
        if j is None:
            j = pick(by_name.get((r.n, r.tm, bool(r.is_g)), []), r.Position, first=True)
        if j is None:                                        # etunimen kirjoitusasu eri (Josh / Joshua)
            j = pick(by_last.get((M.norm_name(str(r.Name)), r.tm, bool(r.is_g)), []), r.Position)
        idx.append(j)
    e["_a"] = idx
    m = e.merge(a.drop(columns=["n", "tm", "ln", "date"], errors="ignore"), left_on="_a", right_index=True, how="left")
    m["played"] = m["_a"].notna()
    m["actual"] = m["actual"].fillna(0.0)
    return m


def _missing_teams(exp, act):
    """Ennustetiedoston joukkueet, joiden pelaajia ei ole toteumissa (ottelu kesken tai tilastot päivittymättä)."""
    if act is None or act.empty or "teamAbbrev" not in act or "Club" not in exp:
        return set()
    sk = act[~act["goalie"].astype(bool)] if "goalie" in act else act
    n = sk["teamAbbrev"].dropna().map(SRC.team_code_any).value_counts()
    # joukkue pelaa 18 kenttäpelaajalla: alle 12 rivin joukkue on vajaa (katkennut haku, ks. API_PAGE)
    have = set(n[n >= int(getattr(C, "TRACK_MIN_SKATERS", 12))].index)
    want = {SRC.team_code_any(t) for t in exp["Club"].dropna().unique()}
    return want - have


def evaluate(cache=None, today=None, log=print):
    if not os.path.isdir(TRACK):
        return 0
    if today is None:
        try:
            from zoneinfo import ZoneInfo
            et = dt.datetime.now(ZoneInfo("America/New_York"))
        except Exception:                                    # noqa: BLE001
            et = dt.datetime.utcnow() - dt.timedelta(hours=5)
        now_et = et.date() if et.hour >= 3 else et.date() - dt.timedelta(days=1)   # länsirannikon pelit päättyneet
                                                                                    # (klo 3 ET = 10 Suomen aikaa)
    else:
        now_et = today
    files = sorted(f for f in os.listdir(TRACK) if f.startswith("expected_") and f.endswith(".csv"))
    lp = os.path.join(TRACK, "log.csv")
    done = set()
    if os.path.exists(lp):
        L0 = pd.read_csv(lp, encoding="utf-8-sig", usecols=lambda c: c in ("date", "slate"))
        sl0 = L0["slate"].map(_slate) if "slate" in L0 else pd.Series("", index=L0.index)
        done = set(zip(L0["date"].astype(str), sl0))
    new = 0
    for f in files:
        date, slate = _split_tag(f[len("expected_"):-4])
        if (date, slate) in done or dt.date.fromisoformat(date) >= now_et:
            continue
        exp = pd.read_csv(os.path.join(TRACK, f), encoding="utf-8-sig")
        ap_ = os.path.join(TRACK, f"actual_{date}.csv")
        act = pd.read_csv(ap_, encoding="utf-8-sig") if os.path.exists(ap_) else None   # toinen saman päivän erä
        if act is None or _missing_teams(exp, act):
            try:
                act = actual_table(date, cache)
                if not act.empty and _missing_teams(exp, act):   # välimuistissa keskeneräinen haku: uudelleen
                    act = actual_table(date, cache, fresh=True)
            except Exception as e:                           # noqa: BLE001
                log(f"  Seuranta: illan {date} tilastoja ei saatu ({e})")
                continue
            if act.empty:
                continue
            miss = _missing_teams(exp, act)
            if miss:                                         # ottelu kesken tai tilastot päivittymättä: ei tallenneta
                log(f"  Seuranta: illan {date} tilastot ovat vielä kesken (puuttuu {', '.join(sorted(miss))}); "
                    "arvioidaan seuraavalla ajolla")
                continue
            act.to_csv(ap_, index=False, encoding="utf-8-sig")
        m = _match(exp, act)
        cols = ["date", "PlayerID", "FName", "Name", "Club", "Position", "Price", "avail", "p_start", "e_pts",
                "e_pts_if_plays", "e_pts_if_starts", "pts_goals", "pts_assists", "pts_assists_raw", "def_kg", "def_ka", "pts_shots",
                "pts_blocks", "pts_bonus", "pts_sh", "pts_so", "pts_win", "pts_otl", "pts_saves", "pts_ga",
                "played", "gamesStarted", "actual", "a_goals", "a_assists",
                "a_shots", "a_blocks", "a_bonus", "a_sh", "a_so", "a_win", "a_otl", "a_saves", "a_ga"]
        m["date"] = date
        m["slate"] = slate
        m = m[[c for c in cols + ["slate"] if c in m.columns]]
        old = pd.read_csv(lp, encoding="utf-8-sig") if os.path.exists(lp) else pd.DataFrame()
        if len(old):
            osl = old["slate"].map(_slate) if "slate" in old else pd.Series("", index=old.index)
            old = old[~((old["date"].astype(str) == date) & (osl == slate))]
        pd.concat([old, m], ignore_index=True).to_csv(lp, index=False, encoding="utf-8-sig")
        done.add((date, slate))
        new += 1
        log(f"  Seuranta: {date}{' ' + _slate_names(slate) + ' daily' if slate else ''} arvioitu "
            f"({int(m['played'].sum())}/{len(m)} pelaajaa pelasi)")
    return new


# ---------------------------------------------------------------------------
# Yhteenveto
# ---------------------------------------------------------------------------
def _line(lab, e, a, n):
    se = np.std(a - e, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return f"  {lab:28} n={n:5d}  ennuste {e.mean():6.2f}  toteuma {a.mean():6.2f}  ero {a.mean() - e.mean():+6.2f} (±{1.96 * se:4.2f})"


def report(log=print):
    lp = os.path.join(TRACK, "log.csv")
    if not os.path.exists(lp):
        log("Seurannassa ei ole vielä arvioituja iltoja.")
        return
    L = pd.read_csv(lp, encoding="utf-8-sig")
    days = L["date"].nunique()
    log(f"\nMALLIN TARKKUUS: {days} iltaa, {len(L)} pelaajaa ({L['date'].min()} – {L['date'].max()})")
    log("  Ero = toteuma - ennuste (± = 95 %:n epävarmuus). Kenttäpelaajat: vain pelanneet, ennuste 'jos pelaa'.")
    sk = L[(L["Position"] != "goalkeeper") & L["played"]]
    if len(sk):
        log(_line("Kenttäpelaajat yhteensä", sk["e_pts_if_plays"], sk["actual"], len(sk)))
        for pos, lab in (("center", "Keskushyökkääjät"), ("winger", "Laitahyökkääjät"), ("defender", "Puolustajat")):
            s = sk[sk["Position"] == pos]
            if len(s):
                log(_line(lab, s["e_pts_if_plays"], s["actual"], len(s)))
        q = pd.qcut(sk["e_pts_if_plays"], 5, labels=False, duplicates="drop")
        log("  Kalibrointi (ennusteen viidennekset):")
        for k in sorted(q.unique()):
            s = sk[q == k]
            log(_line(f"  {s['e_pts_if_plays'].min():.1f}–{s['e_pts_if_plays'].max():.1f} xPTS", s["e_pts_if_plays"], s["actual"], len(s)))
        log("  Komponentit (ennuste / toteuma keskimäärin):")
        for e, a, lab in (("pts_goals", "a_goals", "maalit"), ("pts_assists", "a_assists", "syötöt"), ("pts_shots", "a_shots", "laukaukset"),
                          ("pts_blocks", "a_blocks", "blokit"), ("pts_sh", "a_sh", "alivoima"), ("pts_bonus", "a_bonus", "bonukset")):
            if e in sk and a in sk:
                log(f"    {lab:12} {sk[e].mean():6.2f} / {sk[a].mean():6.2f}")
        all_sk = L[L["Position"] != "goalkeeper"]
        log(f"  Pelaamisen ennuste: ennustettu {all_sk['avail'].mean():.1%}, toteutui {all_sk['played'].mean():.1%}")
        r = np.corrcoef(sk["e_pts_if_plays"], sk["actual"])[0, 1] if len(sk) > 2 else np.nan
        log(f"  Korrelaatio ennuste-toteuma (yksittäiset illat, paljon sattumaa): {r:.3f}")
    gl = L[L["Position"] == "goalkeeper"]
    if len(gl):
        st = gl[gl["gamesStarted"].fillna(0) > 0]
        log(f"  Maalivahdit: aloitusennuste {gl['p_start'].sum():.1f} aloitusta, toteutui {int(gl['gamesStarted'].fillna(0).sum())}")
        if len(st):
            log(_line("Aloittaneet maalivahdit", st["e_pts_if_starts"], st["actual"], len(st)))
            for e, a, lab in (("pts_win", "a_win", "voitto"), ("pts_saves", "a_saves", "torjunnat"), ("pts_ga", "a_ga", "päästetyt")):
                if e in st and a in st:
                    log(f"    {lab:12} {st[e].mean():6.2f} / {st[a].mean():6.2f}")
            if {"pts_win", "pts_saves", "pts_ga", "a_win", "a_saves", "a_ga"} <= set(st.columns):
                re_ = st["e_pts_if_starts"] - (st["pts_win"] + st["pts_saves"] + st["pts_ga"])
                ra_ = st["actual"] - (st["a_win"] + st["a_saves"] + st["a_ga"])
                log(f"    {'ja+bonukset':12} {re_.mean():6.2f} / {ra_.mean():6.2f}")
    lp2 = os.path.join(TRACK, "lineups.csv")
    if os.path.exists(lp2):
        lu = pd.read_csv(lp2, encoding="utf-8-sig")
        Lsl = L["slate"].map(_slate) if "slate" in L else pd.Series("", index=L.index)
        rows = []
        for r in lu.itertuples():
            ids = [int(x) for x in str(r.players).split()]
            rs = _slate(getattr(r, "slate", ""))
            d = L[(L["date"].astype(str) == str(r.date)) & (Lsl == rs) & L["PlayerID"].isin(ids)]
            if len(d) == len(ids):
                tag = f"{r.date} ({rs})" if rs else str(r.date)
                rows.append((tag, r.expected, _lineup_actual(L, d)))
        if rows:
            log("  Mallin paras kokoonpano:")
            for d_, e, a in rows:
                log(f"    {d_}: ennuste {e:6.1f}  toteuma {a:6.1f}")
            log(f"    keskimäärin: ennuste {np.mean([x[1] for x in rows]):.1f}, toteuma {np.mean([x[2] for x in rows]):.1f}")
    cp = os.path.join(TRACK, "cutlines.csv")
    if os.path.exists(cp):
        log(f"  Kisojen palkkarajoja tallennettu: {len(read_cutlines(log=log)[0])}")


def _stat(e, a):
    e, a = np.asarray(e, float), np.asarray(a, float)
    n = len(e)
    se = float(np.std(a - e, ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"n": int(n), "exp": round(float(e.mean()), 3) if n else None, "act": round(float(a.mean()), 3) if n else None,
            "diff": round(float(a.mean() - e.mean()), 3) if n else None, "ci": round(1.96 * se, 3) if se else None}


def _lineup_actual(L, d):
    """Kokoonpanon toteutuneet pisteet dailyn vaihtosäännöllä: jos valittu maalivahti ei aloittanut,
    lasketaan saman joukkueen aloittaneen maalivahdin pisteet (samalta päivältä ja erältä)."""
    tot = float(d["actual"].sum())
    if "gamesStarted" not in L:
        return tot
    has_sl = "slate" in L and "slate" in d
    Lsl = L["slate"].map(_slate) if has_sl else None
    Ltm = L["Club"].map(_canon_club)
    for g in d[d["Position"] == "goalkeeper"].itertuples():
        if (g.gamesStarted if pd.notna(g.gamesStarted) else 0) > 0:
            continue
        cond = (L["date"] == g.date) & (Ltm == _canon_club(g.Club)) & (L["Position"] == "goalkeeper") & (L["gamesStarted"].fillna(0) > 0)
        if has_sl:
            cond = cond & (Lsl == _slate(getattr(g, "slate", "")))
        m = L[cond]
        if len(m):
            tot += float(m["actual"].iloc[0]) - float(g.actual)
    return tot


def summary():
    """Seurannan yhteenveto sivua varten (Pistekoneen Seuranta-välilehti)."""
    lp = os.path.join(TRACK, "log.csv")
    if not os.path.exists(lp):
        return None
    L = pd.read_csv(lp, encoding="utf-8-sig")
    L["date"] = L["date"].astype(str)
    out = {"kind": "tracking", "updated": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"), "days": int(L["date"].nunique()),
           "rows": int(len(L)), "first": L["date"].min(), "last": L["date"].max()}
    sk = L[(L["Position"] != "goalkeeper") & L["played"]]
    if len(sk):
        out["skaters"] = _stat(sk["e_pts_if_plays"], sk["actual"])
        out["skaters"]["corr"] = round(float(np.corrcoef(sk["e_pts_if_plays"], sk["actual"])[0, 1]), 3) if len(sk) > 2 else None
        out["by_pos"] = [{"lab": lab, **_stat(s["e_pts_if_plays"], s["actual"])}
                         for pos, lab in (("center", "Keskushyökkääjät"), ("winger", "Laitahyökkääjät"), ("defender", "Puolustajat"))
                         for s in [sk[sk["Position"] == pos]] if len(s)]
        q = pd.qcut(sk["e_pts_if_plays"], 5, labels=False, duplicates="drop") if len(sk) >= 10 else pd.Series(0, index=sk.index)
        out["calib"] = [{"lab": f"{s['e_pts_if_plays'].min():.1f}–{s['e_pts_if_plays'].max():.1f}", **_stat(s["e_pts_if_plays"], s["actual"])}
                        for k in sorted(q.unique()) for s in [sk[q == k]]]
        out["comps"] = [{"lab": lab, "exp": round(float(sk[e].mean()), 3), "act": round(float(sk[a].mean()), 3)}
                        for e, a, lab in (("pts_goals", "a_goals", "Maalit"), ("pts_assists", "a_assists", "Syötöt"),
                                          ("pts_shots", "a_shots", "Laukaukset"), ("pts_blocks", "a_blocks", "Blokit"),
                                          ("pts_sh", "a_sh", "Alivoima"), ("pts_bonus", "a_bonus", "Bonukset"))
                        if e in sk and a in sk]
        all_sk = L[L["Position"] != "goalkeeper"]
        out["play"] = {"pred": round(float(all_sk["avail"].mean()), 4), "act": round(float(all_sk["played"].mean()), 4)}
        out["daily"] = [{"date": d, **_stat(s["e_pts_if_plays"], s["actual"])} for d, s in sk.groupby("date")]
    gl = L[L["Position"] == "goalkeeper"]
    if len(gl):
        st = gl[gl["gamesStarted"].fillna(0) > 0]
        g_comps = [{"lab": lab, "exp": round(float(st[e].mean()), 3), "act": round(float(st[a].mean()), 3)}
                   for e, a, lab in (("pts_win", "a_win", "Voitto"), ("pts_saves", "a_saves", "Torjunnat"),
                                     ("pts_ga", "a_ga", "Päästetyt")) if len(st) and e in st and a in st]
        if len(st) and {"pts_win", "pts_saves", "pts_ga", "a_win", "a_saves", "a_ga"} <= set(st.columns):
            re_ = st["e_pts_if_starts"] - (st["pts_win"] + st["pts_saves"] + st["pts_ga"])
            ra_ = st["actual"] - (st["a_win"] + st["a_saves"] + st["a_ga"])
            g_comps.append({"lab": "JA + bonukset", "exp": round(float(re_.mean()), 3), "act": round(float(ra_.mean()), 3)})
        out["goalies"] = {"starts_pred": round(float(gl["p_start"].sum()), 2), "starts_act": int(gl["gamesStarted"].fillna(0).sum()),
                          **(_stat(st["e_pts_if_starts"], st["actual"]) if len(st) else {"n": 0}),
                          "comps": g_comps}
    cuts = _cuts()
    lp2 = os.path.join(TRACK, "lineups.csv")
    out["lineups"] = []
    if os.path.exists(lp2):
        Lsl = L["slate"].map(_slate) if "slate" in L else pd.Series("", index=L.index)
        csl = cuts["slate"].map(_slate) if len(cuts) and "slate" in cuts else pd.Series("", index=cuts.index)
        for r in pd.read_csv(lp2, encoding="utf-8-sig").itertuples():
            ids = [int(x) for x in str(r.players).split()]
            rs = _slate(getattr(r, "slate", ""))
            d = L[(L["date"] == str(r.date)) & (Lsl == rs) & L["PlayerID"].isin(ids)]
            act = _lineup_actual(L, d)
            row = {"date": str(r.date), "slate": rs, "exp": round(float(r.expected), 2),
                   "act": round(act, 2) if len(d) == len(ids) else None,
                   "players": [f"{p.FName} {p.Name}" for p in d.itertuples()]}
            if len(cuts):
                c = cuts[(cuts["date"].astype(str) == str(r.date)) & (csl == rs)]
                row["cuts"] = [{"contest": str(x.contest), "cutline": float(x.cutline),
                                "winner": None if pd.isna(x.winner) else float(x.winner)} for x in c.itertuples()]
            out["lineups"].append(row)
    wp = os.path.join(TRACK, "win_lineups.csv")              # voittokokoonpano (win.py) samoille illoille
    if os.path.exists(wp) and out["lineups"]:
        Wl = pd.read_csv(wp, encoding="utf-8-sig")
        Wsl = Wl["slate"].map(_slate) if "slate" in Wl else pd.Series("", index=Wl.index)
        for row in out["lineups"]:
            m = Wl[(Wl["date"].astype(str) == row["date"]) & (Wsl == row["slate"])]
            if not len(m):
                continue
            keys = _win_keys(m)
            for k, w in zip(keys, (r for _, r in m.iterrows())):
                ids = [int(x) for x in str(w["players"]).split()]
                d = L[(L["date"] == row["date"]) & (Lsl == row["slate"]) & L["PlayerID"].isin(ids)]
                e = {"key": k, "contest": str(w.get("contest", "")), "exp": round(float(w["expected"]), 2),
                     "act": round(_lineup_actual(L, d), 2) if len(d) == len(ids) else None,
                     "p_win": None if pd.isna(w.get("p_win")) else float(w["p_win"]),
                     "p_cash": None if pd.isna(w.get("p_cash")) else float(w["p_cash"]),
                     "players": [f"{p.FName} {p.Name}" for p in d.itertuples()]}
                if k == "a1":
                    row["win"] = e                         # ensimmäinen 0,23 €:n kokoonpano (V)
                else:
                    row.setdefault("more", []).append(e)   # a2, a3 (0,23 €) ja b (5,75 €)
    out["cutlines"] = int(len(cuts))
    try:
        out["cut_stats"] = cut_stats(cuts)
    except Exception as e:                                   # noqa: BLE001
        out["cut_stats"] = []
        print(f"  Seuranta: palkkarajojen keskiarvot epäonnistuivat ({e})")
    try:
        out["own_players"] = ownership_players(L)
    except Exception as e:                                   # noqa: BLE001
        out["own_players"] = []
        print(f"  Seuranta: pelaajien omistuskeskiarvot epäonnistuivat ({e})")
    try:
        import ownpred as OP
        bt = OP.backtest()
        try:
            out["price_check"] = OP.price_check()
        except Exception as e:                               # noqa: BLE001
            out["price_check"] = None
            print(f"  Seuranta: hinta-vertailu epäonnistui ({e})")
        out["own_pred"] = {"nights": OP.evaluate(),
                           "backtest": {k: round(float(np.nanmean([b[k] for b in bt if b[k] is not None])), 3)
                                        for k in ("corr", "mae_fav", "top5")} if bt else None,
                           "backtest_n": len(bt)}
    except Exception as e:                                   # noqa: BLE001
        out["own_pred"] = None
        print(f"  Seuranta: omistusennusteen osuvuus epäonnistui ({e})")
    try:
        out["ownership"] = ownership_summary(L, cuts)
    except Exception as e:                                   # noqa: BLE001
        out["ownership"] = []
        print(f"  Seuranta: omistusyhteenveto epäonnistui ({e})")
    return out


def _win_keys(m):
    """win_lineups.csv-rivien tunnukset: sarake key, vanhoissa riveissä tyhjä = a1."""
    if "key" not in m:
        return ["a1"] * len(m)
    return [str(k) if isinstance(k, str) and k else "a1" for k in m["key"]]


def cut_stats(cuts):
    """Palkkarajojen, voittajien ja osallistujamäärien keskiarvot kisoittain ja kokoonpanon koon mukaan
    (9 pelaajan kisat; kahden ottelun illan 6 pelaajan kisat erikseen, koko omistuslistasta)."""
    if cuts is None or cuts.empty:
        return []
    c = cuts.assign(date=cuts["date"].astype(str), slate=cuts["slate"].map(_slate))
    size = {}
    try:
        import levels as LV
        ce = LV._align(LV.ceilings(), c)
        size = {(d, s): int(z) for d, s, z in zip(ce["date"], ce["slate"], ce["size"])}
    except Exception:                                        # noqa: BLE001
        pass
    c["size"] = [size.get((d, s), 9) for d, s in zip(c["date"], c["slate"])]
    out = []
    for (contest, sz), g in c.groupby([c["contest"].astype(float).round(2), "size"]):
        w = pd.to_numeric(g["winner"], errors="coerce")
        e = pd.to_numeric(g["entries"], errors="coerce")
        out.append({"contest": float(contest), "size": int(sz), "n": int(len(g)),
                    "cut": round(float(g["cutline"].mean()), 1),
                    "winner": round(float(w.mean()), 1) if w.notna().any() else None,
                    "entries": round(float(e.mean())) if e.notna().any() else None,
                    "cut7": round(float(g.sort_values("date")["cutline"].tail(7).mean()), 1),
                    "winner7": round(float(w[g.sort_values("date").index].tail(7).mean()), 1) if w.notna().any() else None})
    return sorted(out, key=lambda r: (-r["size"], r["contest"]))


def ownership_players(L):
    """Pelaajien keskimääräinen omistus kisoittain (vain illat, joina pelaaja oli kisan pelaajalistalla),
    sekä keskimääräinen mallin xPTS ja Pafin pisteet samoilta illoilta."""
    op = os.path.join(TRACK, "ownership.csv")
    if not os.path.exists(op):
        return []
    O = pd.read_csv(op, encoding="utf-8-sig")
    O["date"] = O["date"].astype(str)
    O["slate"] = O["slate"].map(_slate) if "slate" in O else ""
    O["n"] = O["name"].map(_norm_own_name)
    O["tm"] = O["team"].map(_canon_club)
    cols_d = ["date", "FName", "Name", "Club", "e_pts"] + (["slate"] if "slate" in L else [])
    d = L[cols_d].copy()
    d["date"] = d["date"].astype(str)
    d["slate"] = d["slate"].map(_slate) if "slate" in d else ""
    d["n"] = (d["FName"].fillna("") + " " + d["Name"].fillna("")).map(_norm_own_name)
    d["tm"] = d["Club"].map(_canon_club)
    ds = d.drop_duplicates(["date", "slate", "n", "tm"])
    O = O.merge(ds[["date", "slate", "n", "tm", "e_pts"]], on=["date", "slate", "n", "tm"], how="left")
    if O["e_pts"].isna().any():
        dd = d.drop_duplicates(["date", "n", "tm"])[["date", "n", "tm", "e_pts"]].rename(columns={"e_pts": "_e2"})
        O = O.merge(dd, on=["date", "n", "tm"], how="left")
        O["e_pts"] = O["e_pts"].fillna(O["_e2"])
        O = O.drop(columns=["_e2"])
    out = []
    for (name, team), g in O.groupby(["name", "team"]):
        row = {"name": name, "team": team, "pos": g["pos"].iloc[0], "price": round(float(g["price"].mean()), 1),
               "nights": int(g["date"].nunique())}
        for c, k in ((0.23, "a"), (5.75, "b")):
            x = g[g["contest"].astype(float).round(2) == c]
            row[f"own_{k}"] = round(float(x["own"].mean()), 1) if len(x) else None
            row[f"n_{k}"] = int(len(x))
        u = g.drop_duplicates("date")
        row["xp"] = round(float(u["e_pts"].mean()), 1) if u["e_pts"].notna().any() else None
        row["res"] = round(float(u["result"].mean()), 1) if u["result"].notna().any() else None
        out.append(row)
    out.sort(key=lambda r: -max(r["own_a"] or 0, r["own_b"] or 0))
    return out[:400]


def ownership_summary(L, cuts):
    """Omistusprosentit illoittain ja kisoittain: kentän keskimääräinen kokoonpano (omistus x Pafin tulos),
    mallin kokoonpanojen omistus, suosituimmat pelaajat ja vähän valitut onnistujat."""
    op = os.path.join(TRACK, "ownership.csv")
    if not os.path.exists(op):
        import_ownership(log=lambda *a: None)
    if not os.path.exists(op):
        return []
    O = pd.read_csv(op, encoding="utf-8-sig")
    O["date"], O["slate"] = O["date"].astype(str), O["slate"].map(_slate)
    O["n"] = O["name"].map(_norm_own_name)
    O["tm"] = O["team"].map(_canon_club)
    lin = {}
    for fname, key in (("lineups.csv", "opt"), ("win_lineups.csv", "win")):
        p = os.path.join(TRACK, fname)
        if os.path.exists(p):
            D = pd.read_csv(p, encoding="utf-8-sig")
            ks = _win_keys(D) if key == "win" else [key] * len(D)
            for k, r in zip(ks, D.itertuples()):
                kk = key if key == "opt" or k == "a1" else ("win_b" if k == "b" else None)
                if kk:
                    lin.setdefault((str(r.date), _slate(getattr(r, "slate", ""))), {})[kk] = [int(x) for x in str(r.players).split()]
    res = []
    for (date, slate, contest), o in O.groupby(["date", "slate", "contest"]):
        d = L[L["date"] == date].copy()
        if slate:
            d = d[d["slate"].map(_slate) == slate] if "slate" in d else d
        d["n"] = (d["FName"].fillna("") + " " + d["Name"].fillna("")).map(_norm_own_name)
        d["tm"] = d["Club"].map(_canon_club)
        key = dict(zip(zip(o["n"], o["tm"]), o.index))
        d["oi"] = [key.get((n, t)) for n, t in zip(d["n"], d["tm"])]
        m = d.dropna(subset=["oi"]).copy()
        m["own"] = o.loc[m["oi"].astype(int), "own"].to_numpy()
        m["res"] = o.loc[m["oi"].astype(int), "result"].fillna(0).to_numpy()
        row = {"date": date, "slate": slate, "contest": float(contest), "players": int(len(o)),
               "field": round(float((o["own"] * o["result"].fillna(0)).sum() / 100), 1),
               "field_exp": round(float((m["own"] * m["e_pts"]).sum() / 100), 1) if len(m) else None}
        c = cuts[(cuts["date"].astype(str) == date) & (cuts["contest"].astype(float).round(2) == round(float(contest), 2))] if len(cuts) else cuts
        if len(c) and "slate" in c:
            c_sl = c[c["slate"].map(_slate) == slate]
            c = c_sl if len(c_sl) else (c if len(c) == 1 and (not slate or not _slate(c["slate"].iloc[0])) else c.iloc[0:0])
        if len(c):
            row["cutline"], row["winner"] = float(c["cutline"].iloc[0]), (None if pd.isna(c["winner"].iloc[0]) else float(c["winner"].iloc[0]))
            row["entries"] = None if pd.isna(c["entries"].iloc[0]) else int(c["entries"].iloc[0])
        sl_l = lin.get((date, slate)) or next((v for (dd, ss), v in lin.items() if dd == date), {})
        wk = "win_b" if round(float(contest), 2) == 5.75 and sl_l.get("win_b") else "win"   # kisan oma kokoonpano
        for k, ids in (("opt", sl_l.get("opt")), ("win", sl_l.get(wk))):
            if ids:
                x = m[m["PlayerID"].isin(ids)]
                if len(x):                                   # ei vielä arvioitu ilta: ei nollarivejä
                    row[k] = {"own": round(float(x["own"].sum()), 1), "res": round(float(x["res"].sum()), 1), "n": int(len(x))}
        if len(m) > 5:
            row["corr"] = round(float(np.corrcoef(m["own"], m["e_pts"])[0, 1]), 2)
        top = m.sort_values("own", ascending=False).head(6)
        row["top"] = [{"name": f"{r.FName} {r.Name}", "own": round(float(r.own), 1), "xp": round(float(r.e_pts), 1),
                       "res": round(float(r.res), 1)} for r in top.itertuples()]
        sleep = m[m["own"] < 5].sort_values("res", ascending=False).head(4)
        row["sleepers"] = [{"name": f"{r.FName} {r.Name}", "own": round(float(r.own), 1), "xp": round(float(r.e_pts), 1),
                            "res": round(float(r.res), 1)} for r in sleep.itertuples()]
        res.append(row)
    return res


def write_summary(out_dir=None):
    s = summary()
    if s is None:
        return None
    txt = json.dumps(s, ensure_ascii=False, separators=(",", ":"))
    paths = [os.path.join(TRACK, "summary.json"), os.path.join(out_dir or os.path.join(HERE, "output_daily"), "seuranta.json")]
    for p in paths:
        try:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(txt)
        except OSError:
            pass
    return s


CONTESTS = (5.75,)               # pelaamasi dailyt (osallistumismaksu €; 0,23 € lopetettiin 22.11.2026); config.py: CONTESTS = (...)


def _cut_path():
    return os.path.join(TRACK, "cutlines.csv")


CUT_COLS = ["date", "contest", "cutline", "entries", "winner", "slate"]


def _cut_fields(f):
    """Yksi cutlines.csv-rivi kenttinä -> sanakirja tai None (ei kelpaa)."""
    if len(f) != 6:
        return None
    d, c, cut, ent, win, sl = (x.strip() for x in f)
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            return None
        c, cut = float(c), float(cut)
        ent = None if ent == "" else float(ent)
        if ent is not None and (ent != int(ent) or ent < 0):
            return None
        win = None if win == "" else float(win)
    except ValueError:
        return None
    sl = {"yö": "yo", "yo": "yo", "ilta": "ilta", "": ""}.get(sl.lower())
    if cut <= 0 or (win is not None and win < cut) or sl is None:
        return None
    return {"date": d, "contest": c, "cutline": cut, "entries": None if ent is None else int(ent), "winner": win,
            "slate": sl}


def _cut_repair(f):
    """Rivi, jossa desimaalipilkku on tehnyt ylimääräisiä kenttiä (esim. voittaja 132,1): kokeillaan kaikki tavat
    yhdistää vierekkäiset numerokentät desimaaliluvuksi. Palauttaa korjatun rivin vain, jos tulkintoja on täsmälleen yksi."""
    import itertools
    extra = len(f) - 6
    if extra < 1 or extra > 3:
        return None
    found = {}
    for js in itertools.combinations(range(2, len(f) - 1), extra):
        if any(b - a < 2 for a, b in zip(js, js[1:])):
            continue                                        # päällekkäiset yhdistämiset
        if not all(f[j].strip().isdigit() and f[j + 1].strip().isdigit() for j in js):
            continue
        g, skip = [], set(j + 1 for j in js)
        for i, x in enumerate(f):
            if i in skip:
                continue
            g.append(f"{x.strip()}.{f[i + 1].strip()}" if i in js else x)
        r = _cut_fields(g)
        if r:
            found[tuple(sorted((k, str(v)) for k, v in r.items()))] = r
    return next(iter(found.values())) if len(found) == 1 else None


def read_cutlines(path=None, log=print, quiet=False):
    """cutlines.csv luettuna sietävästi. Palauttaa (taulukko, ongelmat). Desimaalipilkun aiheuttamat ylimääräiset
    kentät korjataan, jos tulkinta on yksiselitteinen; muut virheelliset rivit jätetään pois ja niistä kerrotaan
    (ongelmat = [(rivinumero, rivi, syy)]). Ei kaada ajoa käsin syötettyyn virheeseen."""
    import csv
    cp = path or _cut_path()
    if not os.path.exists(cp):
        return pd.DataFrame(columns=CUT_COLS), []
    rows, probs, fixed = [], [], []
    with open(cp, encoding="utf-8-sig", newline="") as fh:
        for n, f in enumerate(csv.reader(fh), 1):
            if n == 1 or not any(x.strip() for x in f):
                continue
            r = _cut_fields(f)
            if r is None and len(f) > 6:
                r = _cut_repair(f)
                if r:
                    fixed.append((n, ",".join(f), r))
            if r is None:
                why = ("liikaa kenttiä (desimaalipilkku?)" if len(f) > 6 else "liian vähän kenttiä" if len(f) < 6
                       else "voittaja pienempi kuin palkkaraja" if _win_below(f) else "luku tai päivämäärä ei kelpaa")
                probs.append((n, ",".join(f), why))
                continue
            rows.append(r)
    if not quiet:
        for n, txt, r in fixed:
            log(f"  cutlines.csv rivi {n}: '{txt}' luettu: palkkaraja {r['cutline']:g}"
                + (f", {r['entries']} joukkuetta" if r["entries"] is not None else "")
                + (f", voittaja {r['winner']:g}" if r["winner"] is not None else "") + " (desimaalipilkku korjattu)")
        for n, txt, why in probs:
            log(f"  ! cutlines.csv rivi {n} ohitettu: '{txt}' ({why}). Korjaa rivi: muoto pvm,kisa,palkkaraja,joukkueita,voittaja,erä ja desimaalit pisteellä (132.8, ei 132,8)")
    df = pd.DataFrame(rows, columns=CUT_COLS)
    df["entries"] = df["entries"].astype("Int64")
    return df, probs


def _win_below(f):
    try:
        return f[4].strip() != "" and float(f[4]) < float(f[2])
    except ValueError:
        return False


def _cuts(quiet=True):
    return read_cutlines(quiet=quiet)[0]


def _cut_key(old, date, contest, slate=""):
    sl = old["slate"].map(_slate) if "slate" in old else pd.Series("", index=old.index)
    return ((old["date"].astype(str) == str(date)) & (old["contest"].astype(float).round(2) == round(float(contest), 2))
            & (sl == _slate(slate)))


def _has_cut(old, date, contest, slate=""):
    return False if old.empty else bool(_cut_key(old, date, contest, slate).any())


def cutline(date, contest, score, entries=None, winner=None, log=print, slate=""):
    """Kisan palkkaraja talteen; saman illan, erän ja kisan aiempi rivi korvataan."""
    os.makedirs(TRACK, exist_ok=True)
    slate = _slate(slate)
    old, probs = read_cutlines(quiet=True)
    if probs:                                           # ei kirjoiteta: virheelliset rivit katoaisivat tiedostosta
        log(f"  ! Palkkarajaa ei tallennettu: cutlines.csv:ssä on {len(probs)} virheellistä riviä "
            f"(rivi {', '.join(str(p[0]) for p in probs)}). Korjaa ne ensin, niin tallennus toimii.")
        return False
    if len(old):
        old = old[~_cut_key(old, date, contest, slate)]
    row = pd.DataFrame([{"date": str(date), "contest": float(contest), "cutline": float(score), "entries": entries,
                         "winner": winner, "slate": slate}])
    out = pd.concat([old, row], ignore_index=True) if len(old) else row
    out["entries"] = out["entries"].astype("Int64")
    out["slate"] = out["slate"].map(_slate)
    out.sort_values(["date", "slate", "contest"]).to_csv(_cut_path(), index=False, encoding="utf-8-sig")
    log(f"  Tallennettu: {date}{' ' + _slate_names(slate) + ' daily' if slate else ''} kisa {float(contest):.2f} €: palkkaraja {float(score):g}"
        + (f", {entries} joukkuetta" if entries else "") + (f", voittaja {float(winner):g}" if winner is not None else ""))
    return True


def parse_cut(txt):
    """'138,5 246 182,2' -> (138.5, 246, 182.2). Tyhjä -> None. Virhe -> ValueError."""
    parts = txt.replace(";", " ").split()
    if not parts:
        return None
    if len(parts) > 3:
        raise ValueError("anna enintään kolme lukua välilyönnein erotettuna")
    nums = [float(x.replace(",", ".")) for x in parts]
    score = nums[0]
    entries = int(round(nums[1])) if len(nums) > 1 else None
    winner = nums[2] if len(nums) > 2 else None
    if not 0 < score < 500:
        raise ValueError("palkkaraja näyttää oudolta")
    if entries is not None and not 2 <= entries <= 100000:
        raise ValueError("joukkuemäärä näyttää oudolta")
    if winner is not None and winner < score:
        raise ValueError("voittajan pisteet ovat pienemmät kuin palkkaraja")
    return score, entries, winner


def _slates_for(date):
    slates = sorted({_split_tag(f[len("expected_"):-4])[1] for f in (os.listdir(TRACK) if os.path.isdir(TRACK) else [])
                     if f.startswith(f"expected_{date}") and f.endswith(".csv")}) or [""]
    return sorted(slates, key=lambda x: {"ilta": 0, "yo": 1}.get(x, 2))


def last_played_date(today=None):
    """Viimeisin tätä päivää edeltävä päivä, jolle on tallennettu ennusteet (expected_<pvm>*.csv) eli dailyt ajettiin.
    Näin peliton päivä (esim. 20.11.2026) ei kysy lukemia; jos tallennuksia ei ole, eilinen."""
    today = today or SRC.nhl_today()
    import re
    days = sorted({m.group(1) for f in (os.listdir(TRACK) if os.path.isdir(TRACK) else [])
                   for m in [re.match(r"^expected_(\d{4}-\d{2}-\d{2})", f)] if m and m.group(1) < today.isoformat()})
    return days[-1] if days else (today - dt.timedelta(days=1)).isoformat()


def recent_played_dates(today=None, max_age_days=3):
    """Viimeisimmän max_age_days päivän sisällä ajetut dailyt, jotta yhden välipäivän yli hypätty ilta ei jää kysymättä
    (mutta vanhoja tarkoituksella ohitettuja iltoja ei kysytä loputtomasti). Tyhjänä: last_played_date."""
    today = today or SRC.nhl_today()
    lo = (today - dt.timedelta(days=max_age_days)).isoformat()
    hi = today.isoformat()
    days = sorted({m.group(1) for f in (os.listdir(TRACK) if os.path.isdir(TRACK) else [])
                   for m in [re.match(r"^expected_(\d{4}-\d{2}-\d{2})", f)] if m and lo <= m.group(1) < hi})
    return days if days else [last_played_date(today)]


def ask(date=None, contests=None, inp=input, log=print, clip=None):
    """Kysyy edellisten NHL-pelipäivien kisojen palkkarajat ja omistuslistat. Palauttaa tallennettujen määrän."""
    dates = [date] if date is not None else recent_played_dates()
    contests = contests or getattr(C, "CONTESTS", CONTESTS)
    n = 0
    for d in dates:
        n += _ask_cuts(d, contests, inp, log)
        if getattr(C, "ASK_OWNERSHIP", True):
            n += ask_ownership(d, contests, inp=inp, log=log, clip=clip)
    return n


def _ask_cuts(date, contests, inp, log):
    slates = _slates_for(date)
    old, probs = read_cutlines(log=log)
    if probs:
        log("  Palkkarajoja ei kysytä ennen kuin cutlines.csv:n virheelliset rivit on korjattu (muuten ne katoaisivat).")
        return 0
    todo = [(sl, c) for sl in slates for c in contests if not _has_cut(old, date, c, sl)]
    if not todo:
        return 0
    log(f"\nIllan {date} dailyjen tulokset seurantaan. Kirjoita: palkkaraja osallistujat voittaja")
    log("  esim. 138,5 246 182,2   (pelkkä palkkaraja riittää; Enter = ohita)")
    n = 0
    for sl, c in todo:
        lab = f"{c:.2f} € daily".replace(".", ",") + (f" ({_slate_names(sl)} pelit)" if sl else "")
        while True:
            try:
                txt = inp(f"  {lab}: ")
            except EOFError:
                return n
            try:
                v = parse_cut(txt)
            except ValueError as e:
                log(f"    Ei kelpaa ({e}), yritä uudelleen tai paina Enter.")
                continue
            if v:
                cutline(date, c, *v, log=log, slate=sl)
                n += 1
            break
    return n


# ---------------------------------------------------------------------------
# Omistusprosentit (Pafin pelaajalista kisan jälkeen, kopioitu leikepöydältä)
# ---------------------------------------------------------------------------
OWN_DIR = os.path.join(HERE, "omistus")
OWN_POS = {"MV": "goalkeeper", "P": "defender", "CEN": "center", "WIN": "winger"}


def _num_fi(x):
    x = str(x).strip().replace(",", ".").rstrip("%").rstrip("M").strip()
    try:
        return float(x)
    except ValueError:
        return None


def parse_ownership(text):
    """Pafin pelaajalistan teksti (Ctrl+A, Ctrl+C) -> DataFrame: name, pos, team, price, own, form, result.
    Rivit: nimi, pelipaikka (MV/P/CEN/WIN), joukkue, hinta (14.7M), omistus (2.44% tai N/A), kunto, tulos."""
    tok = [t.strip() for t in str(text).replace("\r", "\n").split("\n") if t.strip()]
    rows, i = [], 0
    while i + 6 < len(tok):
        name, pos, team, price, own, form, res = tok[i:i + 7]
        if pos in OWN_POS and price.upper().endswith("M") and _num_fi(price) is not None and (own.endswith("%") or own == "N/A"):
            rows.append({"name": name, "pos": OWN_POS[pos], "team": team, "price": _num_fi(price),
                         "own": _num_fi(own) if own != "N/A" else 0.0, "form": _num_fi(form), "result": _num_fi(res)})
            i += 7
        else:
            i += 1
    return pd.DataFrame(rows, columns=["name", "pos", "team", "price", "own", "form", "result"])


def check_ownership(df):
    """Onko teksti oikea omistuslista: riittävästi pelaajia ja omistukset yhteensä noin kokoonpanon koko x 100 %
    (9 pelaajan kisa noin 900 %, kahden ottelun illan 6 pelaajan kisa noin 600 %)."""
    if len(df) < 30:
        return False, f"vain {len(df)} pelaajaa tunnistettu"
    tot = float(df["own"].sum())
    if not 550 <= tot <= 1000:
        return False, f"omistukset yhteensä {tot:.0f} % (pitäisi olla noin 600-900 %)"
    return True, f"{len(df)} pelaajaa, omistukset yhteensä {tot:.0f} %"


def _own_name(date, contest, slate=""):
    return f"{date}{'_' + slate if slate else ''}_{int(round(float(contest) * 100)):03d}.txt"


def read_clipboard():
    """Leikepöydän teksti (Windows: PowerShell, muuten tkinter)."""
    import subprocess
    if os.name == "nt":
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-Clipboard -Raw"],
                               capture_output=True, timeout=15)
            if r.returncode == 0:
                return r.stdout.decode("utf-8", "replace")
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import tkinter
        root = tkinter.Tk(); root.withdraw()
        t = root.clipboard_get(); root.destroy()
        return t
    except Exception:                                        # noqa: BLE001
        return ""


def save_ownership(text, date, contest, slate="", log=print):
    os.makedirs(OWN_DIR, exist_ok=True)
    p = os.path.join(OWN_DIR, _own_name(date, contest, slate))
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    import_ownership(log=lambda *a: None)
    return p


def ask_ownership(date, contests, inp=input, log=print, clip=None):
    """Kysyy eilisen kisojen omistuslistat leikepöydältä (vain puuttuvat)."""
    clip = clip or read_clipboard
    todo = [(sl, c) for sl in _slates_for(date) for c in contests
            if not os.path.exists(os.path.join(OWN_DIR, _own_name(date, c, sl)))]
    if not todo:
        return 0
    log(f"\nIllan {date} omistusprosentit: kopioi kisan pelaajalista Pafista (Ctrl+A, Ctrl+C) ja paina Enter.")
    log("  o + Enter = ohita tämä kisa")
    n, prev = 0, None
    for sl, c in todo:
        lab = f"{c:.2f} € daily".replace(".", ",") + (f" ({_slate_names(sl)} pelit)" if sl else "")
        while True:
            try:
                ans = inp(f"  {lab}, omistuslista leikepöydällä? ").strip().lower()
            except EOFError:
                return n
            if ans in ("o", "ohita", "s"):
                break
            text = clip() or ""
            df = parse_ownership(text)
            ok, msg = check_ownership(df)
            if not ok:
                log(f"    Leikepöydällä ei ole omistuslistaa ({msg}). Kopioi lista ja paina Enter, tai o + Enter.")
                continue
            if prev is not None and text.strip() == prev:
                log("    Sama lista kuin edellisessä kisassa. Kopioi tämän kisan lista ja paina Enter, tai o + Enter.")
                continue
            p = save_ownership(text, date, c, sl, log=log)
            log(f"    Luettu {msg} -> {os.path.relpath(p, HERE)}")
            prev, n = text.strip(), n + 1
            break
    return n


def import_ownership(log=print):
    """Kaikki omistus/-kansion listat -> tracking/ownership.csv (date, slate, contest, name, pos, team, price, own, ...)."""
    if not os.path.isdir(OWN_DIR):
        return 0
    import re
    parts = []
    for f in sorted(os.listdir(OWN_DIR)):
        m = re.match(r"^(\d{4}-\d{2}-\d{2})(?:_(ilta|yo))?_(\d{3})\.txt$", f)
        if not m:
            continue
        try:
            text = open(os.path.join(OWN_DIR, f), encoding="utf-8").read()
        except UnicodeDecodeError:
            text = open(os.path.join(OWN_DIR, f), encoding="cp1252", errors="replace").read()
        df = parse_ownership(text)
        if not check_ownership(df)[0]:
            log(f"  Omistus: {f} ei näytä omistuslistalta, ohitetaan")
            continue
        df.insert(0, "contest", int(m.group(3)) / 100)
        df.insert(0, "slate", m.group(2) or "")
        df.insert(0, "date", m.group(1))
        parts.append(df)
    if not parts:
        return 0
    os.makedirs(TRACK, exist_ok=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(os.path.join(TRACK, "ownership.csv"), index=False, encoding="utf-8-sig")
    return len(parts)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Mallin tarkkuuden seuranta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record"); r.add_argument("--dir", default=os.path.join(HERE, "output_daily"))
    r.add_argument("--budget", type=float); r.add_argument("--max-per-team", type=int)
    sub.add_parser("evaluate"); sub.add_parser("report")
    k = sub.add_parser("ask"); k.add_argument("date", nargs="?")
    o = sub.add_parser("ownership", help="omistuslista leikepöydältä tai omistus/-kansion listat seurantaan")
    o.add_argument("date", nargs="?"); o.add_argument("contest", nargs="?", type=float)
    o.add_argument("--slate", default="")
    c = sub.add_parser("cutline"); c.add_argument("date"); c.add_argument("contest"); c.add_argument("score", type=float)
    c.add_argument("--entries", type=int); c.add_argument("--winner", type=float)
    c.add_argument("--slate", default="", help="ilta / yo, kun päivän pelit on jaettu kahteen dailyyn")
    a1 = sub.add_parser("actual"); a1.add_argument("date"); a1.add_argument("--name", default="")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        record(a.dir, a.budget, a.max_per_team)
    elif a.cmd == "evaluate":
        import_ownership(log=lambda *a_: None)
        if evaluate():
            report()
        write_summary()
    elif a.cmd == "report":
        report()
        write_summary()
    elif a.cmd == "ask":
        if sys.stdin is not None and sys.stdin.isatty() and ask(a.date):
            write_summary()
    elif a.cmd == "ownership":
        if a.date and a.contest:
            text = read_clipboard()
            ok, msg = check_ownership(parse_ownership(text))
            if not ok:
                print(f"Leikepöydällä ei ole omistuslistaa ({msg})")
                return
            print(f"Luettu {msg} -> {os.path.relpath(save_ownership(text, a.date, a.contest, a.slate), HERE)}")
        else:
            print(f"Omistuslistoja seurannassa: {import_ownership()} kisaa (tracking\\ownership.csv)")
    elif a.cmd == "cutline":
        cutline(a.date, a.contest, a.score, a.entries, a.winner, slate=a.slate)
        write_summary()
    elif a.cmd == "actual":
        t = actual_table(a.date)
        if a.name:
            t = t[t["name"].str.contains(a.name, case=False)]
        print(t.sort_values("actual", ascending=False).head(40).to_string(index=False))


if __name__ == "__main__":
    main()
