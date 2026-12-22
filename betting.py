"""
Vedonlyöntinäkymä mallin luvuista: otteluiden maaliodottamat ja pelaajien tehopiste-, maali- ja laukaustodennäköisyydet
reiluina kertoimina (1 / todennäköisyys). Lukee model.py:n tulosteet (expected_games.csv, expected_points_per_game.csv).

Käyttö (mallin ajon jälkeen):
  python betting.py                          # oletuskansio output_daily (tai output)
  python betting.py --dir output_daily --html output_daily\\betting.html
  python betting.py --odds kertoimet.csv     # vertaa vedonvälittäjän kertoimiin -> arvo %

Kerroin-CSV (vapaaehtoinen), sarakkeet: pelaaja,markkina,kerroin   (erotin , tai ;  desimaali . tai ,)
  markkina: piste (yli 0.5 pistettä), 2pistetta (yli 1.5), maali, 3laukausta (yli 2.5), 4laukausta (yli 3.5)
  ottelut:  pelaaja-sarakkeeseen ottelu muodossa "EDM-VAN", markkina koti / vieras / yli5.5 / alle5.5 / yli6.5 / alle6.5

Tärkeää:
- Pelaajien todennäköisyydet ovat EHDOLLISIA sille, että pelaaja pelaa (vedot yleensä mitätöidään, jos ei pelaa).
- Jos malli ajettiin Pinnaclen kertoimilla (win_probs.csv), ottelun "markkina"-luvut toistavat markkinaa; vertailuun
  käytä sarakkeita "malli" (mallin oma näkemys ilman kertoimia).
- Kalibrointi (NHL:n pelikohtainen data 2025-26): maalintekijä ja 3+ laukausta osuivat kokonaismäärissä +-1 %:iin,
  vähintään 1 piste ja 2+ pistettä malli arvioi 2-6 % alakanttiin. Ei ole sijoitus- tai peliohje.
"""
import argparse
import datetime as dt
import html
import json
import math
import re
import sys
import unicodedata
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import scoring as SC
import sources as SRC

PLAYER_MARKETS = {            # avain: (tilasto, kynnys, nimi)
    "piste": ("mu_pts", 1, "Piste (yli 0.5)"),
    "2pistetta": ("mu_pts", 2, "2+ pistettä (yli 1.5)"),
    "maali": ("mu_g", 1, "Maali"),
    "3laukausta": ("mu_sog", 3, "3+ laukausta (yli 2.5)"),
    "4laukausta": ("mu_sog", 4, "4+ laukausta (yli 3.5)"),
}
# Laukausvetojen hajonta: seurannassa (9 615 pelaajaottelua) 3+ / 4+ laukauksen vedot osuivat tarkimmin
# negatiivisella binomijakaumalla r = 30 (4+ ennuste 9,60 % vs toteuma 9,61 %).
# Piste (yli 0,5): Poisson (r = 1e6) parantaa sekä kalibrointia että LogLossia vs r = 12;
# 2+ pistettä pitää r = PTS_R (12). Asetukset: BET_SOG_R, BET_PTS1_R, BET_PTS2_R.
BET_SOG_R = 30.0
DISP = {"mu_pts": lambda: C.PTS_R, "mu_g": lambda: 1e6, "mu_sog": lambda: float(getattr(C, "BET_SOG_R", BET_SOG_R))}
MARKET_DISP = {
    "piste": lambda: float(getattr(C, "BET_PTS1_R", 1e6)),
    "2pistetta": lambda: float(getattr(C, "BET_PTS2_R", C.PTS_R)),
    "maali": lambda: 1e6,
    "3laukausta": lambda: float(getattr(C, "BET_SOG_R", BET_SOG_R)),
    "4laukausta": lambda: float(getattr(C, "BET_SOG_R", BET_SOG_R)),
}
PAF_MK = {"pts1": "piste", "pts2": "2pistetta", "goal": "maali", "sog3": "3laukausta", "sog4": "4laukausta"}


def _norm(s):
    s = re.sub(r"\s*\([^)]*\)", "", str(s or ""))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _byear(s):
    m = re.search(r"\((\d{4})\)", str(s or ""))
    return int(m.group(1)) if m else None


MK_LABEL = {"koti": "Kotivoitto (sis. jatkoaika)", "vieras": "Vierasvoitto (sis. jatkoaika)", "yli55": "Yli 5.5 maalia",
            "alle55": "Alle 5.5 maalia", "yli65": "Yli 6.5 maalia", "alle65": "Alle 6.5 maalia"}


def fair(p):
    return 1.0 / p if p > 1e-9 else np.inf


# ---------------------------------------------------------------------------
# Ottelut
# ---------------------------------------------------------------------------
def game_rows(games):
    rows = []
    for g in games.itertuples():
        su = getattr(g, "start_utc", "")
        out = {"date": g.date, "home": g.home, "away": g.away, "market": bool(g.market),
               "start_utc": str(su) if su is not None and pd.notna(su) else ""}
        for tag, lh, la in (("malli", g.lam_home_model, g.lam_away_model), ("markkina", g.lam_home, g.lam_away)):
            if tag == "markkina" and not g.market:
                continue
            gp = SC.game_probs(lh, la)
            out[f"{tag}_lam"] = (lh, la)
            out[f"{tag}_koti"] = gp["p_home_win"]
            out[f"{tag}_vieras"] = gp["p_away_win"]
            out[f"{tag}_jatkoaika"] = gp["p_tie"]
            for line in (5.5, 6.5):
                out[f"{tag}_yli{line}"] = SC.p_total_over(lh, la, line)
        rows.append(out)
    return rows


# ---------------------------------------------------------------------------
# Pelaajat
# ---------------------------------------------------------------------------
def player_table(pg):
    sk = pg[pg["Position"] != "goalkeeper"].copy()
    agg_kw = dict(
        FName=("FName", "first"), Name=("Name", "first"), Club=("Club", "first"), Position=("Position", "first"),
        opp=("opp_str", "first") if "opp_str" in sk else ("opp", "first"), games=("date", "count"),
        avail=("avail", "mean"), mu_pts=("mu_pts", "mean"), mu_g=("mu_g", "mean"), mu_a=("mu_a", "mean"),
        mu_sog=("mu_sog", "mean"), line=("line", "first"), pair=("pair", "first"), pp=("pp", "first"),
    )
    if "birth_year" in sk:
        agg_kw["birth_year"] = ("birth_year", "first")
    if "role_source" in sk:
        agg_kw["role_source"] = ("role_source", "first")
    agg = sk.groupby("PlayerID").agg(**agg_kw).reset_index()
    agg = agg[agg["games"] == 1].copy()          # yksittäinen ottelu (useampi peli = kierros, ei vedonlyöntiä)
    for key, (col, th, _) in PLAYER_MARKETS.items():
        r = MARKET_DISP[key]()
        agg[f"p_{key}"] = SC.tail_ge_nb(th, agg[col].clip(lower=1e-6), r)
    return agg


def read_odds(path):
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [_norm(c) for c in df.columns]
    name = next(c for c in df.columns if c in ("pelaaja", "player", "nimi", "ottelu", "name"))
    mk = next(c for c in df.columns if c in ("markkina", "market"))
    od = next(c for c in df.columns if c in ("kerroin", "odds", "price"))
    df[od] = pd.to_numeric(df[od].astype(str).str.replace(",", "."), errors="coerce")
    return [(str(r[name]), _norm(r[mk]).replace(" ", ""), float(r[od]), str(r[mk])) for _, r in df.iterrows() if pd.notna(r[od])]


def match_odds(odds, players, games):
    """Palauttaa listan: (kohde, markkina, todennäköisyys, kerroin, arvo)."""
    pn, last_init = {}, {}
    for r in players.itertuples():
        fn, ln = _norm(r.FName), _norm(r.Name)
        pn.setdefault(_norm(f"{r.FName} {r.Name}"), []).append(r)
        if ln:
            last_init.setdefault((ln.split(" ")[-1], fn[:1]), []).append(r)
    out, miss = [], []
    gmap = {f"{g['home']}-{g['away']}".lower(): g for g in games}
    gmap.update({f"{g['away']}-{g['home']}".lower(): g for g in games})
    for who, mk, k, raw_mk in odds:
        key = mk.replace(".", "").replace("yli", "yli").lower()
        g = gmap.get(who.replace(" ", "").lower())
        if g is not None:
            tag = "malli"
            p = None
            if key in ("koti", "home"):
                p = g[f"{tag}_koti"]
            elif key in ("vieras", "away"):
                p = g[f"{tag}_vieras"]
            else:
                m = re.match(r"(yli|alle|over|under)(\d)(\d)?", key)
                if m:
                    line = float(m.group(2) + "." + (m.group(3) or "5"))
                    po = g.get(f"{tag}_yli{line}")
                    if po is None:
                        po = SC.p_total_over(*g[f"{tag}_lam"], line)
                    p = po if m.group(1) in ("yli", "over") else 1 - po
            if p is None:
                miss.append(f"{who} / {mk}")
                continue
            out.append((f"{g['home']}–{g['away']}", MK_LABEL.get(key, raw_mk), p, k, p * k - 1))
            continue
        wn = _norm(who)
        cand = pn.get(wn, [])
        r = cand[0] if len(cand) == 1 else None
        if r is None and not cand and wn:
            parts = wn.split(" ")
            c2 = last_init.get((parts[-1], parts[0][:1]), []) if len(parts) >= 2 else []
            r = c2[0] if len(c2) == 1 else None
        col = f"p_{mk}" if f"p_{mk}" in players else None
        if r is None or col is None:
            miss.append(f"{who} / {mk}")
            continue
        p = float(getattr(r, col))
        out.append((f"{r.FName} {r.Name}", PLAYER_MARKETS[mk][2], p, k, p * k - 1))
    return out, miss


def _role_tag(r):
    parts = []
    if pd.notna(getattr(r, "line", np.nan)):
        parts.append(f"L{int(r.line)}")
    elif pd.notna(getattr(r, "pair", np.nan)):
        parts.append(f"P{int(r.pair)}")
    pp = getattr(r, "pp", np.nan)
    if pd.notna(pp) and float(pp) > 0:
        parts.append(f"PP{int(pp)}")
    return " ".join(parts)


def match_paf_json(paf, players, games, min_avail=0.9):
    """Täsmää paf_odds.json-rakenteen joukkue-, ottelu- ja syntymävuositietoisesti.
    Palauttaa (rivit_dict_listana, tunnistamattomat). Suodattaa pois pelaajat, joiden avail < min_avail."""
    full, last_init, by_full, by_li, has_by = {}, {}, {}, {}, False
    for r in players.itertuples():
        t = SRC.team_code_any(r.Club)
        fn, ln = _norm(r.FName), _norm(r.Name)
        fn_full = _norm(f"{r.FName} {r.Name}")
        full.setdefault((t, fn_full), []).append(r)
        if ln:
            last_init.setdefault((t, ln.split(" ")[-1], fn[:1]), []).append(r)
        bv = getattr(r, "birth_year", None)
        if bv is not None and pd.notna(bv):
            try:
                bi = int(float(bv))
                has_by = True
                by_full[(t, fn_full, bi)] = r
                if ln:
                    by_li.setdefault((t, ln.split(" ")[-1], fn[:1], bi), []).append(r)
            except (ValueError, TypeError):
                pass

    gmap = {f"{SRC.team_code_any(g['home'])}-{SRC.team_code_any(g['away'])}": g for g in games}
    year_groups = {}
    for row in paf.get("rows", []):
        if row.get("mk") in PAF_MK:
            by = _byear(row.get("who"))
            if by is not None:
                year_groups.setdefault((row.get("g", ""), _norm(row.get("who"))), set()).add(by)
    colliding = {k for k, ys in year_groups.items() if len(ys) > 1}

    out, miss, col_buckets = [], [], {}

    def _emit_player(r, mk_paf, o, ov, g_str=""):
        if float(r.avail) < min_avail:
            return
        bmk = PAF_MK[mk_paf]
        p = float(getattr(r, f"p_{bmk}"))
        p_vf = (1.0 / o) / (1.0 / o + 1.0 / ov) if ov else None
        pos_map = {"center": "C", "winger": "W", "defender": "D"}
        line_v = getattr(r, "line", np.nan)
        pair_v = getattr(r, "pair", np.nan)
        pp_v = getattr(r, "pp", np.nan)
        out.append({
            "id": int(float(r.PlayerID)),
            "who": f"{r.FName} {r.Name}".strip(),
            "club": SRC.team_code_any(r.Club),
            "pos": pos_map.get(str(getattr(r, "Position", "")).lower(), "W"),
            "opp": str(r.opp),
            "game": g_str,
            "avail": float(r.avail),
            "line": int(line_v) if pd.notna(line_v) else None,
            "pair": int(pair_v) if pd.notna(pair_v) else None,
            "pp": int(pp_v) if pd.notna(pp_v) and float(pp_v) > 0 else 0,
            "rsrc": str(getattr(r, "role_source", "") or ""),
            "role": _role_tag(r),
            "mk": mk_paf,
            "market": PLAYER_MARKETS[bmk][2],
            "p": p,
            "p_vf": p_vf,
            "odds": o,
            "ov": ov,
            "ev": p * o - 1.0,
            "edge": (p - p_vf) if p_vf is not None else None,
            "is_game": False,
        })

    for row in paf.get("rows", []):
        mk = row.get("mk")
        o = float(row["o"])
        ov = float(row["ov"]) if row.get("ov") else None
        if mk not in PAF_MK:
            g = gmap.get(str(row.get("who", "")))
            if g is None:
                continue
            key = mk.replace(".", "")
            p = None
            if key == "koti":
                p = g["malli_koti"]
            elif key == "vieras":
                p = g["malli_vieras"]
            elif mk.startswith("yli"):
                p = g.get(f"malli_{mk}", SC.p_total_over(*g["malli_lam"], float(mk[3:])))
            elif mk.startswith("alle"):
                p = 1.0 - g.get(f"malli_yli{mk[4:]}", SC.p_total_over(*g["malli_lam"], float(mk[4:])))
            if p is None:
                continue
            p_vf = (1.0 / o) / (1.0 / o + 1.0 / ov) if ov else None
            out.append({
                "who": f"{g['home']}–{g['away']}",
                "club": "",
                "opp": "",
                "role": "ottelu",
                "mk": mk,
                "market": MK_LABEL.get(key, mk),
                "p": float(p),
                "p_vf": p_vf,
                "odds": o,
                "ov": ov,
                "ev": float(p) * o - 1.0,
                "edge": (float(p) - p_vf) if p_vf is not None else None,
                "is_game": True,
            })
            continue

        g_str = str(row.get("g", ""))
        teams = g_str.split("-")
        wn = _norm(row.get("who"))
        by = _byear(row.get("who"))
        if by is not None and has_by:
            r = next((by_full[(t, wn, by)] for t in teams if (t, wn, by) in by_full), None)
            if r is None and wn:
                parts = wn.split(" ")
                c = [x for t in teams for x in by_li.get((t, parts[-1], parts[0][:1], by), ())] if len(parts) >= 2 else []
                r = c[0] if len(c) == 1 else None
            if r is not None:
                _emit_player(r, mk, o, ov, g_str)
                continue
            parts = wn.split(" ") if wn else []
            any_same = [x for t in teams for x in last_init.get((t, parts[-1], parts[0][:1]), ())] if len(parts) >= 2 else []
            if any_same and all(getattr(x, "birth_year", None) is not None and pd.notna(getattr(x, "birth_year", None)) for x in any_same):
                miss.append(f"{row['who']} / {mk}")
                continue
        if (g_str, wn) in colliding:
            col_buckets.setdefault((g_str, mk, wn), []).append((o, ov, row))
            continue
        exact_cands = [x for t in teams for x in full.get((t, wn), ())]
        r = exact_cands[0] if len(exact_cands) == 1 else None
        if r is None and not exact_cands and wn:
            parts = wn.split(" ")
            c2 = [x for t in teams for x in last_init.get((t, parts[-1], parts[0][:1]), ())] if len(parts) >= 2 else []
            r = c2[0] if len(c2) == 1 else None
        if r is None:
            miss.append(f"{row['who']} / {mk}")
            continue
        _emit_player(r, mk, o, ov, g_str)

    for (g_str, mk, wn), rlist in col_buckets.items():
        teams = g_str.split("-")
        parts = wn.split(" ") if wn else []
        cands = [x for t in teams for x in last_init.get((t, parts[-1], parts[0][:1]), ())] if len(parts) >= 2 else []
        cands.sort(key=lambda x: -float(getattr(x, "mu_g", 0.0)))
        rlist.sort(key=lambda t_: t_[0])
        if len(cands) == 1 and len(rlist) > 1:
            p0 = cands[0]
            mu0 = max(float(getattr(p0, "mu_g", 0.05)), 0.02)
            fair_o = 1.0 / (1.0 - math.exp(-mu0))
            best = min(rlist, key=lambda t_: abs(math.log(t_[0] / fair_o)))
            _emit_player(p0, mk, best[0], best[1], g_str)
        else:
            for p0, (o, ov, _) in zip(cands, rlist):
                _emit_player(p0, mk, o, ov, g_str)

    return out, miss


# ---------------------------------------------------------------------------
# Valmiit laput (automaattinen lappugeneraattori)
# ---------------------------------------------------------------------------
def _parse_utc(s):
    s = str(s or "").strip()
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return t if t.tzinfo is not None else t.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def _hel_hhmm(start_utc):
    t = _parse_utc(start_utc)
    if t is None:
        return ""
    try:
        from zoneinfo import ZoneInfo
        return t.astimezone(ZoneInfo("Europe/Helsinki")).strftime("%H.%M")
    except Exception:                                        # noqa: BLE001
        return (t + dt.timedelta(hours=2)).strftime("%H.%M")


def _is_suspicious_bet(x):
    """Hylkää räikeät malli vs. Paf -ristiriidat (johtuvat yleensä puuttuvasta ketjumuutoksesta)."""
    if x["ev"] > 0.45:
        return True
    p_vf = x.get("p_vf")
    if p_vf is not None:
        return (x["p"] - p_vf) > 0.14
    p_imp = 1.0 / max(float(x["odds"]), 1.01)
    return (x["p"] / p_imp) > 1.55 and (x["p"] - p_imp) > 0.12


def _pick_ticket_legs(primary, fallback, score_fn, n_legs):
    """Valitsee enintään yhden kohteen per ottelu (ensisijaisesti primary-joukosta, täydennys fallbackista)
    sekä 1–2 varakohdetta."""
    def _best_per_game(pool):
        by_g = {}
        for x in pool:
            sc = score_fn(x)
            g = x["game"]
            if g not in by_g or sc > by_g[g][0]:
                by_g[g] = (sc, x)
        return sorted(by_g.values(), key=lambda t: -t[0])

    prim_g = _best_per_game(primary)
    chosen = [x for _, x in prim_g[:n_legs]]
    used_games = {x["game"] for x in chosen}
    used_ids = {(x.get("id"), x["who"], x["mk"]) for x in chosen}

    if len(chosen) < n_legs and fallback:
        for _, x in _best_per_game(fallback):
            if x["game"] in used_games:
                continue
            chosen.append(x)
            used_games.add(x["game"])
            used_ids.add((x.get("id"), x["who"], x["mk"]))
            if len(chosen) >= n_legs:
                break

    # Varakohteet: ensin parhaat käyttämättömistä otteluista, sitten muista (ensin primary, tarvittaessa fallback)
    backups = []
    for pool_src in (primary, fallback or ()):
        ranked = sorted(pool_src, key=lambda x: -score_fn(x))
        for prefer_new_game in (True, False):
            for x in ranked:
                key = (x.get("id"), x["who"], x["mk"])
                if key in used_ids:
                    continue
                if prefer_new_game and x["game"] in used_games:
                    continue
                backups.append(x)
                used_ids.add(key)
                if len(backups) >= 2:
                    break
            if len(backups) >= 2:
                break
        if len(backups) >= 2:
            break
    return chosen, backups


def _leg_dict(x):
    return {
        "id": x.get("id"),
        "who": x["who"],
        "club": x["club"],
        "pos": x.get("pos", ""),
        "opp": x["opp"],
        "game": x["game"],
        "role": x["role"],
        "mk": x["mk"],
        "market": x["market"],
        "p": round(float(x["p"]), 4),
        "p_vf": round(float(x["p_vf"]), 4) if x.get("p_vf") is not None else None,
        "odds": round(float(x["odds"]), 2),
        "ev": round(float(x["ev"]), 4),
        "start_utc": x.get("start_utc", ""),
        "time_fi": _hel_hhmm(x.get("start_utc", "")),
        "game_lam": round(float(x.get("game_lam", 0.0)), 2),
        "team_lam": round(float(x.get("team_lam", 0.0)), 2),
    }


def build_tickets(value_rows, games, n_legs=3, only_upcoming=True, now_utc=None, pts1_forwards_only=False):
    """Rakentaa 4 valmista vedonlyöntilappua Pafin kertoimista ja mallin odotuksista:
    1) 3+ laukausta (yli 2,5), 2) Piste (yli 0,5), 3) Maalintekijä, 4) Yli 1,5 pistettä (lotto).
    Enintään 1 kohde per ottelu, vain varmat pelaajat (avail >= 0.95), hylkää isot mallipoikkeamat."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)

    ginfo = {}
    team_to_game = {}
    date_str = ""
    for g in games:
        date_str = date_str or str(g.get("date") or "")
        h = SRC.team_code_any(g["home"])
        a = SRC.team_code_any(g["away"])
        gkey = f"{h}-{a}"
        lh, la = g.get("markkina_lam") or g.get("malli_lam") or (3.0, 3.0)
        su = str(g.get("start_utc") or "")
        st = _parse_utc(su)
        up = (st > now) if st is not None else True
        info = {"game": gkey, "home": h, "away": a, "lh": float(lh), "la": float(la),
                "total": float(lh) + float(la), "start_utc": su, "upcoming": up}
        ginfo[gkey] = info
        ginfo[f"{a}-{h}"] = info
        team_to_game[h] = (info, float(lh))
        team_to_game[a] = (info, float(la))

    total_games = len({v["game"] for v in ginfo.values()})
    upcoming_games = len({v["game"] for v in ginfo.values() if v["upcoming"]})
    fell_back_all = False
    use_upcoming = bool(only_upcoming)
    if use_upcoming and total_games > 0 and upcoming_games == 0:
        use_upcoming = False
        fell_back_all = True

    pool = []
    for raw in value_rows:
        if raw.get("is_game"):
            continue
        if float(raw.get("avail", 1.0)) < 0.95:
            continue
        if _is_suspicious_bet(raw):
            continue
        g_raw = str(raw.get("game") or "")
        club = SRC.team_code_any(raw.get("club") or "")
        gi = ginfo.get(g_raw)
        t_lam = None
        if gi is not None:
            t_lam = gi["lh"] if club == gi["home"] else gi["la"]
        elif club in team_to_game:
            gi, t_lam = team_to_game[club]
        if gi is not None and use_upcoming and not gi["upcoming"]:
            continue
        x = dict(raw)
        x["game"] = gi["game"] if gi is not None else (g_raw or f"{club}-{raw.get('opp', '')}")
        x["start_utc"] = gi["start_utc"] if gi is not None else ""
        x["game_lam"] = gi["total"] if gi is not None else 6.0
        x["team_lam"] = t_lam if t_lam is not None else 3.0
        pool.append(x)

    def _not_depth(x):
        if x.get("pp", 0) > 0:
            return True
        if x.get("line") == 4 or x.get("pair") == 3:
            return False
        return True

    specs = [
        (
            "sog3", "3+ laukausta (yli 2,5)",
            "Korkea osumatodennäköisyys ja paras arvo eri otteluista",
            "sog3",
            [x for x in pool if x["mk"] == "sog3" and x["p"] >= 0.44 and x["ev"] >= -0.04
             and ((x["edge"] >= 0.0) if x.get("edge") is not None else x["ev"] >= -0.02)],
            [x for x in pool if x["mk"] == "sog3" and x["p"] >= 0.42 and x["ev"] >= -0.09],
            lambda x: x["ev"] + 0.25 * (x["p"] - 0.50),
        ),
        (
            "pts1", "Piste (yli 0,5)",
            ("Vain hyökkääjät · paras arvo ja osuma" if pts1_forwards_only
             else "Paras arvo ja osumatodennäköisyys"),
            "pts1",
            [x for x in pool if x["mk"] == "pts1" and _not_depth(x)
             and (not pts1_forwards_only or x.get("pos") != "D")
             and x["p"] >= (0.38 if pts1_forwards_only else 0.35) and x["ev"] >= -0.005],
            [x for x in pool if x["mk"] == "pts1" and _not_depth(x)
             and (not pts1_forwards_only or x.get("pos") != "D")
             and x["p"] >= 0.38 and x["ev"] >= -0.08],
            lambda x: x["ev"] + 0.06 * (x["p"] - 0.50),
        ),
        (
            "goal", "Maalintekijä",
            "Parhaat arvokohteet kärki- ja YV-rooleista",
            "goal",
            [x for x in pool if x["mk"] == "goal"
             and (x.get("pos") != "D" or x.get("pp") == 1)
             and (x.get("line") in (1, 2) or x.get("pp") in (1, 2) or x["p"] >= 0.28)
             and x["p"] >= 0.18 and x["ev"] >= 0.0],
            [x for x in pool if x["mk"] == "goal"
             and (x.get("pos") != "D" or x.get("pp") == 1)
             and (x.get("line") in (1, 2) or x.get("pp") in (1, 2) or x["p"] >= 0.28)
             and x["p"] >= 0.18 and x["ev"] >= -0.05],
            lambda x: x["ev"] + 0.15 * (x["p"] - 0.25),
        ),
        (
            "pts2", "Yli 1,5 pistettä (lotto)",
            "Korkean maaliodottaman pelit · isoin osumatodennäköisyys (ei vaadi plussa-EV:tä)",
            "pts2",
            [x for x in pool if x["mk"] == "pts2"
             and (x.get("line") in (1, 2) or x.get("pp") == 1)
             and x["p"] >= 0.18 and x["ev"] >= -0.18
             and (x["team_lam"] >= 3.05 or x["game_lam"] >= 6.15)],
            [x for x in pool if x["mk"] == "pts2"
             and (x.get("line") in (1, 2) or x.get("pp") == 1)
             and x["p"] >= 0.18 and x["ev"] >= -0.18],
            lambda x: x["p"] + 0.08 * max(0.0, x["game_lam"] - 6.0) + 0.15 * x["ev"],
        ),
    ]

    tickets = []
    for tid, title, sub, mk, prim, fall, sc_fn in specs:
        legs, backups = _pick_ticket_legs(prim, fall, sc_fn, n_legs)
        odds_tot = 1.0
        prob_tot = 1.0
        for x in legs:
            odds_tot *= float(x["odds"])
            prob_tot *= float(x["p"])
        ev_tot = (odds_tot * prob_tot - 1.0) if legs else None
        tickets.append({
            "id": tid,
            "title": title,
            "sub": sub,
            "mk": mk,
            "legs": [_leg_dict(x) for x in legs],
            "backups": [_leg_dict(x) for x in backups],
            "odds": round(odds_tot, 2) if legs else None,
            "prob": round(prob_tot, 4) if legs else None,
            "ev": round(ev_tot, 4) if ev_tot is not None else None,
        })

    return {
        "kind": "tickets",
        "date": date_str,
        "generated": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"),
        "n_legs": n_legs,
        "only_upcoming": use_upcoming,
        "fell_back_all": fell_back_all,
        "total_games": total_games,
        "upcoming_games": upcoming_games,
        "tickets": tickets,
    }


def print_tickets(bundle):
    if not bundle or not any(t["legs"] for t in bundle.get("tickets", [])):
        return
    hdr = f"\nVALMIIT LAPUT ({bundle.get('date')}, {bundle.get('n_legs')} kohdetta / lappu, 1 per ottelu)"
    if bundle.get("fell_back_all"):
        hdr += " — kaikki pelit jo alkaneet, näytetään koko kierros"
    print(hdr)
    for t in bundle["tickets"]:
        if not t["legs"]:
            continue
        print(f"\n  [{t['title']}]  kerroin {t['odds']:.2f}  |  osuma {100 * t['prob']:.1f} %  |  EV {100 * t['ev']:+.1f} %")
        for x in t["legs"]:
            tm = f" {x['time_fi']}" if x.get("time_fi") else ""
            vf = f" (Paf {100 * x['p_vf']:.0f} %)" if x.get("p_vf") is not None else ""
            print(f"    - {x['who']:<22} {x['club']:<3} {x['role']:<7} {x['opp']:<7}{tm:<6}  "
                  f"{x['odds']:5.2f}  malli {100 * x['p']:4.1f} %{vf}  EV {100 * x['ev']:+.1f} %")
        if t["backups"]:
            bk = ", ".join(f"{b['who']} ({b['club']} {b['odds']:.2f}, {100 * b['ev']:+.0f}%)" for b in t["backups"])
            print(f"    Varakohteet: {bk}")


# ---------------------------------------------------------------------------
# Tuloste
# ---------------------------------------------------------------------------
def pct(p):
    return f"{100 * p:.0f} %"


def print_games(rows):
    print("\nOTTELUT (malli = mallin oma näkemys; markkina = Pinnaclen kertoimiin sovitettu)")
    print(f"{'Ottelu':<12}{'Maalit (malli)':>16}{'Koti':>8}{'Vieras':>8}{'Yli 5.5':>9}{'Yli 6.5':>9}   Reilut kertoimet koti / vieras / yli 5.5 / yli 6.5")
    for g in rows:
        lh, la = g["malli_lam"]
        print(f"{g['home'] + '-' + g['away']:<12}{lh:>7.2f}–{la:<8.2f}{pct(g['malli_koti']):>8}{pct(g['malli_vieras']):>8}"
              f"{pct(g['malli_yli5.5']):>9}{pct(g['malli_yli6.5']):>9}   "
              f"{fair(g['malli_koti']):.2f} / {fair(g['malli_vieras']):.2f} / {fair(g['malli_yli5.5']):.2f} / {fair(g['malli_yli6.5']):.2f}"
              + (f"   (markkina {g['markkina_lam'][0]:.2f}–{g['markkina_lam'][1]:.2f}, koti {pct(g['markkina_koti'])})" if g.get("market") else ""))
    if any(g.get("market") for g in rows):
        print("  Huom: kun malli poikkeaa paljon Pinnaclesta, syy on useammin mallin virhe kuin markkinan.")


def print_players(t, top):
    print(f"\nPELAAJAT (todennäköisyys, jos pelaa; reilu kerroin suluissa) – {top} suurinta pisteodottamaa")
    print(f"{'Pelaaja':<26}{'Jouk':<5}{'Pisteet':>8}{'Piste':>14}{'2+ pist.':>14}{'Maali':>14}{'3+ lauk.':>14}")
    for r in t.sort_values("mu_pts", ascending=False).head(top).itertuples():
        cell = lambda p: f"{pct(p):>5} ({fair(p):5.2f})"
        print(f"{(r.FName + ' ' + r.Name)[:25]:<26}{r.Club:<5}{r.mu_pts:>8.2f}{cell(r.p_piste):>14}{cell(r.p_2pistetta):>14}"
              f"{cell(r.p_maali):>14}{cell(r.p_3laukausta):>14}" + ("  epävarma" if r.avail < 0.9 else ""))


PAGE = """<!doctype html><html lang="fi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vedonlyönti – mallin todennäköisyydet</title>
<link href="https://fonts.googleapis.com/css2?family=Saira+Condensed:wght@600;700&family=Saira:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--page:#e4eaef;--panel:#fff;--ink:#16202a;--mut:#5b6976;--line:#d2dce3;--blue:#2152a3;--bar:#d6e2f2;--good:#1f7a4d;--bad:#b23b3b;
--cond:"Saira Condensed","Arial Narrow",system-ui,sans-serif;--body:"Saira",system-ui,"Segoe UI",sans-serif}
@media (prefers-color-scheme:dark){:root{--page:#0f1b26;--panel:#152535;--ink:#e6edf2;--mut:#93a4b3;--line:#25394b;--blue:#7fa8ff;--bar:#22406a;--good:#5fd39a;--bad:#ff8a80}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:14px/1.5 var(--body)}
.wrap{max-width:1180px;margin:0 auto;padding:28px 16px 40px}
h1{margin:0;font:700 clamp(28px,5vw,40px)/1 var(--cond)}h2{margin:28px 0 10px;font:600 22px/1.2 var(--cond)}
.sub{color:var(--mut);margin:6px 0 0;max-width:80ch}
.box{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:6px 8px;overflow-x:auto}
table{border-collapse:collapse;width:100%}th,td{padding:7px 9px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mut);font-weight:500;font-size:13px;cursor:pointer;user-select:none}th.l,td.l{text-align:left}
tbody tr:last-child td{border-bottom:0}td.n{font-weight:600}
.p{font:600 15px/1.1 var(--cond);font-variant-numeric:tabular-nums}.o{display:block;color:var(--mut);font-size:12px;font-variant-numeric:tabular-nums}
.big{font:700 18px/1 var(--cond);font-variant-numeric:tabular-nums}
.tools{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 10px}input,select{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink)}
.pos{color:var(--good);font-weight:600}.neg{color:var(--bad)}.warn{color:#a86a12;font-size:12px}
.tgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin:10px 0 6px}
.tcard{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px;display:flex;flex-direction:column;gap:8px}
.tcard h3{margin:0;font:700 20px/1.1 var(--cond)}.tmeta{font-size:12px;color:var(--mut)}
.tkpi{display:flex;gap:16px;flex-wrap:wrap;font-variant-numeric:tabular-nums;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:6px 0}
.tleg{display:flex;justify-content:space-between;gap:8px;font-size:13px;border-bottom:1px solid var(--line);padding:4px 0}
.tleg:last-of-type{border-bottom:0}.talt{font-size:12px;color:var(--mut)}
footer{color:var(--mut);font-size:13px;margin-top:24px;max-width:85ch}
</style></head><body><div class="wrap">
<h1>Ottelut ja pelaajat vedonlyöntiin</h1>
<p class="sub">Mallin todennäköisyydet ja reilut kertoimet (1 / todennäköisyys), päivitetty __STAMP__. Vetoa kannattaa harkita vain,
jos vedonvälittäjän kerroin on selvästi reilua korkeampi. Pelaajien luvut olettavat, että pelaaja pelaa.
Pinnacle on tarkka markkina: kun malli poikkeaa siitä paljon, syy on useammin mallin virhe kuin markkinan.</p>
__TICKETS__
__VALUE__
<h2>Ottelut</h2><div class="box"><table class="sortable"><thead><tr><th class="l">Ottelu</th><th>Maalit (malli)</th><th>Koti voittaa</th><th>Vieras voittaa</th><th>Jatkoaika</th><th>Yli 5.5</th><th>Yli 6.5</th><th>Markkina: maalit</th><th>Markkina: koti</th><th>Ero (malli − markkina)</th></tr></thead><tbody>__GAMES__</tbody></table></div>
<h2>Pelaajat</h2>
<div class="tools"><input id="q" placeholder="Hae pelaajaa tai joukkuetta" aria-label="Hae pelaajaa tai joukkuetta"><select id="team" aria-label="Joukkue"><option value="">Kaikki joukkueet</option>__TEAMS__</select></div>
<div class="box"><table class="sortable" id="pl"><thead><tr><th class="l">Pelaaja</th><th class="l">Joukkue</th><th class="l">Ottelu</th><th>Pisteet</th><th>Piste (yli 0.5)</th><th>2+ pistettä</th><th>Maali</th><th>3+ laukausta</th><th>4+ laukausta</th></tr></thead><tbody>__PLAYERS__</tbody></table></div>
<footer>Kalibrointi NHL:n pelikohtaisella datalla (kausi 2025-26): maalintekijä ja laukausrajat osuivat kokonaismäärissä noin ±1 %:iin;
vähintään yksi piste ja 2+ pistettä arvioitiin 2–6 % alakanttiin. Ottelun maalimäärä sisältää jatkoajan/voittolaukauskilpailun voittomaalin,
kuten vedonlyönnin maalimäärissä. Tämä ei ole sijoitus- tai peliohje; vedonlyönnissä voi hävitä rahaa.</footer>
</div><script>
document.querySelectorAll("table.sortable").forEach(t=>{t.querySelectorAll("th").forEach((th,i)=>{th.addEventListener("click",()=>{
const tb=t.tBodies[0],rows=[...tb.rows],asc=th.dataset.asc!=="1";th.dataset.asc=asc?"1":"0";
rows.sort((a,b)=>{const x=a.cells[i].dataset.v??a.cells[i].innerText,y=b.cells[i].dataset.v??b.cells[i].innerText;const nx=parseFloat(x),ny=parseFloat(y);
return (isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny)*(asc?1:-1)});rows.forEach(r=>tb.appendChild(r));});});});
const q=document.getElementById("q"),tm=document.getElementById("team");function f(){const s=q.value.toLowerCase(),t=tm.value;
document.querySelectorAll("#pl tbody tr").forEach(r=>{r.hidden=!(r.innerText.toLowerCase().includes(s)&&(!t||r.dataset.t===t))});}
q.addEventListener("input",f);tm.addEventListener("change",f);
</script></body></html>"""


def pcell(p):
    return f'<td data-v="{p:.4f}"><span class="p">{pct(p)}</span><span class="o">{fair(p):.2f}</span></td>'


def render_html(games, players, value_rows, stamp, tickets=None):
    g_html = []
    for g in games:
        lh, la = g["malli_lam"]
        mk = f'{g["markkina_lam"][0]:.2f}–{g["markkina_lam"][1]:.2f}' if g.get("market") else "–"
        mkp = f'<td data-v="{g["markkina_koti"]:.4f}">{pct(g["markkina_koti"])}</td>' if g.get("market") else '<td data-v="-1">–</td>'
        dif = (g["malli_koti"] - g["markkina_koti"]) if g.get("market") else None
        dtxt = "" if dif is None else ("0" if round(100 * dif) == 0 else f"{round(100 * dif):+d}")
        dcell = (f'<td data-v="{dif:.4f}">{dtxt} %-yks.</td>' if dif is not None else '<td data-v="-9">–</td>')
        g_html.append(f'<tr><td class="l n">{g["home"]}–{g["away"]}</td><td data-v="{lh + la:.3f}"><span class="big">{lh:.2f}–{la:.2f}</span></td>'
                      + pcell(g["malli_koti"]) + pcell(g["malli_vieras"])
                      + f'<td data-v="{g["malli_jatkoaika"]:.4f}">{pct(g["malli_jatkoaika"])}</td>'
                      + pcell(g["malli_yli5.5"]) + pcell(g["malli_yli6.5"]) + f'<td>{mk}</td>' + mkp + dcell + '</tr>')
    p_html = []
    for r in players.sort_values("mu_pts", ascending=False).itertuples():
        warn = ' <span class="warn">epävarma</span>' if r.avail < 0.9 else ""
        p_html.append(f'<tr data-t="{html.escape(str(r.Club))}"><td class="l n">{html.escape(f"{r.FName} {r.Name}")}{warn}</td>'
                      f'<td class="l">{html.escape(str(r.Club))}</td><td class="l">{html.escape(str(r.opp))}</td>'
                      f'<td data-v="{r.mu_pts:.3f}"><span class="big">{r.mu_pts:.2f}</span></td>'
                      + pcell(r.p_piste) + pcell(r.p_2pistetta) + pcell(r.p_maali) + pcell(r.p_3laukausta) + pcell(r.p_4laukausta) + "</tr>")
    teams = "".join(f'<option>{html.escape(t)}</option>' for t in sorted(players["Club"].astype(str).unique()))
    val = ""
    if value_rows:
        if isinstance(value_rows[0], dict):
            vr = "".join(
                f'<tr><td class="l n">{html.escape(x["who"])}'
                + (f' <span class="warn">{html.escape(x["club"])} {html.escape(x["role"])}</span>' if x.get("club") else "")
                + f'</td><td class="l">{html.escape(x["market"])}</td><td>{pct(x["p"])}</td>'
                + f'<td>{pct(x["p_vf"]) if x.get("p_vf") is not None else "–"}</td>'
                + f'<td>{fair(x["p"]):.2f}</td><td>{x["odds"]:.2f}</td>'
                + f'<td data-v="{x["ev"]:.4f}" class="{"pos" if x["ev"] > 0 else "neg"}">{100 * x["ev"]:+.1f} %</td></tr>'
                for x in sorted(value_rows, key=lambda x: -x["ev"])
            )
            val = ('<h2>Kertoimet vs. malli</h2><p class="sub">Pelaajavedoissa näytetään vain varmat/todennäköiset '
                   '(avail ≥ 0,90). Otteluvedoissa Pinnacle on seurannassa (289 ottelua) mallia tarkempi — keskity '
                   'pelaajavetoihin.</p><div class="box"><table class="sortable"><thead><tr><th class="l">Kohde</th>'
                   '<th class="l">Markkina</th><th>Mallin tod.</th><th>Paf (katteeton)</th><th>Reilu kerroin</th>'
                   '<th>Kerroin</th><th>Arvo</th></tr></thead><tbody>' + vr + '</tbody></table></div>')
        else:
            vr = "".join(f'<tr><td class="l n">{html.escape(w)}</td><td class="l">{html.escape(m)}</td><td>{pct(p)}</td><td>{fair(p):.2f}</td>'
                         f'<td>{k:.2f}</td><td data-v="{e:.4f}" class="{"pos" if e > 0 else "neg"}">{100 * e:+.1f} %</td></tr>'
                         for w, m, p, k, e in sorted(value_rows, key=lambda x: -x[4]))
            val = ('<h2>Kertoimet vs. malli</h2><div class="box"><table class="sortable"><thead><tr><th class="l">Kohde</th><th class="l">Markkina</th>'
                   '<th>Mallin tod.</th><th>Reilu kerroin</th><th>Kerroin</th><th>Arvo</th></tr></thead><tbody>' + vr + '</tbody></table></div>')
    tk_html = ""
    if tickets and any(t.get("legs") for t in tickets.get("tickets", [])):
        cards = []
        for t in tickets["tickets"]:
            if not t.get("legs"):
                continue
            ev_cls = "pos" if (t["ev"] or 0) > 0 else "neg"
            legs_s = "".join(
                f'<div class="tleg"><div><b>{html.escape(x["who"])}</b> '
                f'<span class="tmeta">{html.escape(x["club"])} {html.escape(x["role"])} · {html.escape(x["opp"])}'
                f'{(" " + html.escape(x["time_fi"])) if x.get("time_fi") else ""}</span></div>'
                f'<div style="text-align:right;white-space:nowrap"><b>{x["odds"]:.2f}</b> '
                f'<span class="tmeta">{100 * x["p"]:.0f}% · '
                f'<span class="{"pos" if x["ev"] > 0 else "neg"}">{100 * x["ev"]:+.0f}%</span></span></div></div>'
                for x in t["legs"]
            )
            bk_s = ""
            if t.get("backups"):
                bk = ", ".join(f'{html.escape(b["who"])} ({html.escape(b["club"])} {b["odds"]:.2f})' for b in t["backups"])
                bk_s = f'<div class="talt">Varakohteet: {bk}</div>'
            cards.append(
                f'<div class="tcard"><div><h3>{html.escape(t["title"])}</h3><div class="tmeta">{html.escape(t["sub"])}</div></div>'
                f'<div class="tkpi"><div><span class="tmeta">Kerroin</span> <b>{t["odds"]:.2f}</b></div>'
                f'<div><span class="tmeta">Osuma</span> <b>{100 * t["prob"]:.1f} %</b></div>'
                f'<div><span class="tmeta">EV</span> <b class="{ev_cls}">{100 * t["ev"]:+.1f} %</b></div></div>'
                + legs_s + bk_s + '</div>'
            )
        if cards:
            tk_html = ('<h2>Illan valmiit laput</h2><p class="sub">Automaattisesti kootut 3 kohteen laput '
                       '(enintään 1 kohde per ottelu, varmat pelaajat avail ≥ 0,95).</p>'
                       '<div class="tgrid">' + "".join(cards) + '</div>')
    return (PAGE.replace("__STAMP__", stamp).replace("__GAMES__", "".join(g_html)).replace("__PLAYERS__", "".join(p_html))
            .replace("__TEAMS__", teams).replace("__TICKETS__", tk_html).replace("__VALUE__", val))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Otteluiden ja pelaajien todennäköisyydet vedonlyöntiin")
    ap.add_argument("--dir", help="model.py:n tulostekansio (oletus output_daily tai output)")
    ap.add_argument("--config", help="Sama lisäasetustiedosto kuin model.py:ssä (hajontaparametrit)")
    ap.add_argument("--odds", help="CSV: pelaaja,markkina,kerroin -> arvo-%%")
    ap.add_argument("--paf", help="paf_odds.json -> joukkue- ja syntymävuositietoinen arvo-%% + katteeton Paf")
    ap.add_argument("--archive-expected", action="store_true",
                    help="Kopioi expected_points_per_game.csv kansioon tracking/bets_expected_YYYY-MM-DD.csv")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--min-pts", type=float, default=0.25, help="Näytä pelaajat, joiden pisteodottama vähintään tämä")
    ap.add_argument("--html", nargs="?", const="", metavar="TIEDOSTO", help="Kirjoita nettisivu (oletus betting.html tulostekansioon)")
    ap.add_argument("--csv", help="Tallenna pelaajataulukko CSV:ksi")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)
    if a.config:
        import model as M
        M.apply_config(a.config)
    d = Path(a.dir) if a.dir else next((Path(x) for x in ("output_daily", "output") if (Path(x) / "expected_games.csv").exists()),
                                        Path("output_daily"))
    gpath, ppath = d / "expected_games.csv", d / "expected_points_per_game.csv"
    if not gpath.exists() or not ppath.exists():
        sys.exit(f"Tiedostoja ei löydy kansiosta {d}. Aja ensin model.py (päivittäin: run_dfs.bat).")
    games = pd.read_csv(gpath, encoding="utf-8-sig")
    pg = pd.read_csv(ppath, encoding="utf-8-sig")
    grows = game_rows(games)
    all_players = player_table(pg)
    players = all_players[all_players["mu_pts"] >= a.min_pts]
    print_games(grows)
    print_players(players, a.top)
    value = []
    tickets = None
    if a.paf and Path(a.paf).exists():
        paf_data = json.loads(Path(a.paf).read_text(encoding="utf-8"))
        value, miss = match_paf_json(paf_data, all_players, grows)
        pl_val = [x for x in value if not x["is_game"]]
        print("\nPAF VS. MALLI — PELAAJAT (avail >= 0.90, top 20 arvon mukaan)")
        for x in sorted(pl_val, key=lambda r: -r["ev"])[:20]:
            vf = f"  paf {pct(x['p_vf']):>5}" if x["p_vf"] is not None else ""
            print(f"  {x['who']:<24}{x['club']:<4}{x['role']:<8}{x['market']:<24}malli {pct(x['p']):>5}{vf}  "
                  f"kerroin {x['odds']:5.2f}  arvo {100 * x['ev']:+.1f} %")
        if miss:
            print(f"  Ei tunnistettu ({len(miss)}): " + "; ".join(miss[:8]))
        tickets = build_tickets(value, grows, n_legs=3, only_upcoming=True)
        print_tickets(tickets)
        (d / "tickets.json").write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
    elif a.odds:
        value, miss = match_odds(read_odds(a.odds), players, grows)
        print("\nKERTOIMET VS. MALLI (arvo = todennäköisyys x kerroin - 1)")
        for w, m, p, k, e in sorted(value, key=lambda x: -x[4]):
            print(f"  {w:<26}{m:<24}malli {pct(p):>5}  reilu {fair(p):5.2f}  kerroin {k:5.2f}  arvo {100 * e:+.1f} %")
        if miss:
            print("  Ei tunnistettu: " + "; ".join(miss[:10]))
    if a.archive_expected and len(pg):
        day = str(pg["date"].dropna().iloc[0])[:10]
        tdir = Path(__file__).resolve().parent / "tracking"
        tdir.mkdir(exist_ok=True)
        pg.to_csv(tdir / f"bets_expected_{day}.csv", index=False, encoding="utf-8-sig")
        if tickets is not None:
            (tdir / f"tickets_{day}.json").write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.csv:
        players.to_csv(a.csv, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    if a.html is not None:
        p = Path(a.html) if a.html else d / "betting.html"
        p.write_text(render_html(grows, players, value, dt.datetime.now().strftime("%d.%m.%Y klo %H.%M"), tickets=tickets), encoding="utf-8")
        print(f"\nNettisivu: {p.resolve()}")
        if not a.no_open:
            webbrowser.open(p.resolve().as_uri())


if __name__ == "__main__":
    main()
