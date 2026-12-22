"""
Kisojen tasot illan katosta.

Illan katto = paras jälkikäteen mahdollinen kokoonpano ilman budjettia ja joukkuerajaa illan toteutuneilla
pisteillä (kisan pelipaikat: 9 pelaajan kisassa rules.json, kahden ottelun illan 6 pelaajan kisassa 1 MV, 2 P, 1 KH,
2 LH). Katto kuvaa, kuinka pisterikas ilta oli. Voittajan pisteet ja palkkarajat ovat siihen nähden vakaita, joten
niiden suhde kattoon voidaan arvioida KAIKISTA kirjatuista illoista (tracking\\cutlines.csv), myös niistä, joilta
mallin ennusteita ei ole.

Katon lähde:
  1. omistuslista (omistus\\-kansio -> tracking\\ownership.csv): Pafin omat tulokset juuri sen kisan pelaajille;
     kokoonpanon koko ja pelipaikat päätellään omistusprosenttien summista (MV yhteensä 100 % = 1 maalivahti jne.)
  2. muuten NHL:n viralliset tilastot (sama haku kuin seurannassa), tallennetaan tracking\\ceilings.csv:hen.
     Erän (ilta / yo) otteluita ei voi päätellä kellonajasta, joten erälle tarvitaan omistuslista tai mallin ajo.

Simuloinnissa (win.py) sama katto lasketaan jokaiselle simuloidulle illalle, ja tavoitetaso = suhde x katto.
Suhde sovitetaan illan otteluiden määrään (isona iltana katto kasvaa enemmän kuin voittajan pisteet).

Käyttö: python levels.py      (laskee puuttuvat illat ja tulostaa taulukon ja suhteet)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.join(HERE, "tracking")
CEIL_FILE = "ceilings.csv"
MIN_NIGHTS = 5                          # näin monta saman kokoonpanokoon iltaa ennen kuin kattoa käytetään
POS4 = {"goalkeeper": "G", "g": "G", "defender": "D", "d": "D", "center": "C", "c": "C",
        "winger": "W", "w": "W", "l": "W", "r": "W"}


# ---------------------------------------------------------------------------
# Katto
# ---------------------------------------------------------------------------
def _rules():
    e = os.environ.get("DFS_RULES", "").strip()             # run_dfs.bat ... 6p
    fs = ([e] if e else []) + ["rules_daily.json", "rules.json"]
    for f in fs:
        p = f if os.path.isabs(f) else os.path.join(HERE, f)
        if os.path.exists(p):
            try:
                return json.load(open(p, encoding="utf-8"))
            except Exception:                                    # noqa: BLE001
                pass
    return {"slots": {"G": 1, "D": [2, 3], "F": [5, 6], "C": [2, 3], "W": [3, 4]}, "size": 9}


def _rg(sl, k, default):
    v = sl.get(k, default)
    return (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)


def combos(rules=None):
    """Sallitut (MV, P, KH, LH) -määrät, esim. 9 pelaajan kisassa [(1, 2, 2, 4), (1, 2, 3, 3), (1, 3, 2, 3)]."""
    r = rules or _rules()
    sl = r["slots"]
    g0, g1 = _rg(sl, "G", 1)
    d0, d1 = _rg(sl, "D", [0, 9])
    c0, c1 = _rg(sl, "C", [0, 9])
    w0, w1 = _rg(sl, "W", [0, 9])
    f0, f1 = _rg(sl, "F", [0, 18])
    size = r.get("size")
    out = [(g, d, c, w) for g in range(g0, g1 + 1) for d in range(d0, d1 + 1) for c in range(c0, c1 + 1)
           for w in range(w0, w1 + 1) if f0 <= c + w <= f1 and (not size or g + d + c + w == int(size))]
    return out or [(1, 2, 2, 4)]


def size_of(rules=None):
    r = rules or _rules()
    return int(r.get("size") or sum(combos(r)[0]))


def pos_group(position):
    """Mallin / Pafin pelipaikka tai NHL:n positionCode -> 'G', 'D', 'C' tai 'W'."""
    return POS4.get(str(position).strip().lower(), "W")


def ceiling(pts, groups, rules=None):
    """Katto pisteistä. pts: (pelaajat,) tai (simulaatiot, pelaajat); groups: 'G'/'D'/'C'/'W' pelaajittain.
    Palauttaa luvun tai simulaatioittaisen taulukon."""
    P = np.atleast_2d(np.asarray(pts, float))
    g = np.asarray(groups)
    cb = combos(rules)
    cum = {}
    for i, k in enumerate("GDCW"):
        m = max(c[i] for c in cb)
        X = P[:, g == k]
        if X.shape[1] < m:
            X = np.concatenate([X, np.zeros((len(P), m - X.shape[1]))], axis=1)
        top = -np.sort(-X, axis=1)[:, :m]
        cum[k] = np.concatenate([np.zeros((len(P), 1)), np.cumsum(top, axis=1)], axis=1)
    best = np.max([cum["G"][:, a] + cum["D"][:, b] + cum["C"][:, c] + cum["W"][:, w] for a, b, c, w in cb], axis=0)
    return float(best[0]) if np.ndim(pts) == 1 else best


# ---------------------------------------------------------------------------
# Katto omistuslistoista (Pafin tulokset)
# ---------------------------------------------------------------------------
def list_rules(own_by_pos, base=None):
    """Kisan pelipaikat omistusprosenttien summista: 600 % (1/2/1/2) = kiinteät määrät; 9 pelaajan kisa = rules.json."""
    base = base or _rules()
    tot = sum(own_by_pos.values())
    size = int(round(tot / 100))
    if size == size_of(base):
        return base
    n = {k: int(round(own_by_pos.get(k, 0) / 100)) for k in "GDCW"}
    return {"slots": {k: n[k] for k in "GDCW"}, "size": sum(n.values())}


def ownership_ceilings():
    """Katto jokaiselle omistuslistalle: date, slate, ceiling, games, size, source='paf'."""
    cols = ["date", "slate", "ceiling", "games", "size", "source"]
    p = os.path.join(TRACK, "ownership.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=cols)
    O = pd.read_csv(p, encoding="utf-8-sig", dtype={"date": str})
    O["slate"] = O["slate"].fillna("").astype(str)
    rows = []
    for (d, s), x in O.groupby(["date", "slate"]):
        x = x[x["contest"] == x["contest"].min()]               # sama pelaajalista kummassakin kisassa
        grp = x["pos"].map(pos_group).to_numpy()
        r = list_rules(x.groupby(x["pos"].map(pos_group))["own"].sum().to_dict())
        res = pd.to_numeric(x["result"], errors="coerce").fillna(0).to_numpy(float)
        if not (res > 0).any():
            continue                                            # tulokset puuttuvat (lista ennen otteluita)
        rows.append({"date": d, "slate": s, "ceiling": round(ceiling(res, grp, r), 2),
                     "games": int(round(x["team"].nunique() / 2)), "size": size_of(r), "source": "paf"})
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Katto NHL:n tilastoista (kun omistuslistaa ei ole)
# ---------------------------------------------------------------------------
def slate_teams(date, slate):
    """Erän joukkueet (NHL-koodit) seurannan ennustetiedostosta tracking\\expected_<pvm>_<erä>.csv; None = kaikki
    päivän ottelut (tavallinen daily); tyhjä joukko = erän otteluita ei tiedetä."""
    if not slate:
        return None
    import sources as SRC
    p = os.path.join(TRACK, f"expected_{date}_{slate}.csv")
    if not os.path.exists(p):
        return set()
    e = pd.read_csv(p, encoding="utf-8-sig", usecols=lambda c: c == "Club")
    return {SRC.team_code_any(c) for c in e["Club"].dropna().unique()}


def actual_ceiling(date, slate="", cache=None, rules=None):
    """Illan katto NHL:n tilastoista: {"ceiling", "games", "size"}; ceiling NaN = erän otteluita ei tiedetä;
    None = tilastoja ei saatu (yritetään myöhemmin uudelleen)."""
    import track as T
    import sources as SRC
    rules = rules or _rules()
    teams = slate_teams(date, slate)
    blank = {"ceiling": np.nan, "games": 0, "size": size_of(rules)}
    if teams is not None and not teams:
        return blank
    sk, gl = T.fetch_actuals(date, cache or os.path.join(TRACK, "raw"))
    if sk.empty:
        return None
    if teams is not None:
        sk = sk[sk["teamAbbrev"].map(SRC.team_code_any).isin(teams)]
        gl = gl[gl["teamAbbrev"].map(SRC.team_code_any).isin(teams)] if len(gl) else gl
        if sk.empty:
            return blank
    games = int(sk["gameId"].nunique())
    if games <= 2 and size_of(rules) == 9:                       # kahden ottelun ilta: 6 pelaajan kisa
        rules = {"slots": {"G": 1, "D": 2, "C": 1, "W": 2}, "size": 6}
    pts = list(T.skater_points(sk)["actual"])
    grp = [pos_group(p) for p in sk["positionCode"]]
    if len(gl):
        pts += list(T.goalie_points(gl)["actual"])
        grp += ["G"] * len(gl)
    return {"ceiling": round(ceiling(np.array(pts), np.array(grp), rules), 2), "games": games, "size": size_of(rules)}


def _read_cache():
    cols = ["date", "slate", "ceiling", "games", "size", "source"]
    p = os.path.join(TRACK, CEIL_FILE)
    if not os.path.exists(p):
        return pd.DataFrame(columns=cols)
    c = pd.read_csv(p, encoding="utf-8-sig", dtype={"date": str})
    c["slate"] = c["slate"].fillna("").astype(str)
    return c


def update(log=print, today=None, cache=None):
    """Hakee NHL:n tilastoista katon kirjatuille illoille, joilta ei ole omistuslistaa eikä tallennettua kattoa.
    Palauttaa uusien määrän."""
    import track as T
    import sources as SRC
    try:
        T.import_ownership(log=lambda *a: None)                 # omistus\\-kansion listat ajan tasalle
    except Exception:                                            # noqa: BLE001
        pass
    cuts = T.read_cutlines(quiet=True)[0]
    if cuts.empty:
        return 0
    today = today or SRC.nhl_today().isoformat()
    have = _read_cache()
    cuts = cuts.assign(date=cuts["date"].astype(str), slate=cuts["slate"].fillna("").astype(str))
    own = _align(ownership_ceilings(), cuts)
    done = set(zip(have["date"], have["slate"])) | set(zip(own["date"], own["slate"]))
    todo = sorted({(str(d), str(s or "")) for d, s in zip(cuts["date"], cuts["slate"])} - done)
    todo = [x for x in todo if x[0] < today]
    if not todo:
        return 0
    log(f"  Illan katto: haetaan NHL:n tilastot {len(todo)} illalle, joilta ei ole omistuslistaa "
        f"(kerran, tallentuu tracking\\{CEIL_FILE})")
    rows = []
    for d, s in todo:
        try:
            r = actual_ceiling(d, s, cache)
        except Exception as e:                                   # noqa: BLE001
            log(f"    {d}{' ' + s if s else ''}: ei saatu ({str(e)[:80]}...)")
            continue
        if r:
            rows.append({"date": d, "slate": s, **r, "source": "nhl"})
    skip = [f"{r['date']} {r['slate']}" for r in rows if not r["ceiling"] > 0]
    if skip:
        log(f"    ohitettu (erän otteluita ei tiedetä: tallenna erän omistuslista): {', '.join(skip)}")
    if rows:
        out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True).sort_values(["date", "slate"])
        os.makedirs(TRACK, exist_ok=True)
        out.to_csv(os.path.join(TRACK, CEIL_FILE), index=False, encoding="utf-8-sig")
    return len(rows)


def ceilings():
    """Kaikkien iltojen katto: omistuslistasta, muuten NHL:n tilastoista."""
    own, nhl = ownership_ceilings(), _read_cache()
    c = pd.concat([x for x in (own, nhl) if len(x)], ignore_index=True) if len(own) or len(nhl) else own
    c = c.drop_duplicates(["date", "slate"], keep="first")
    return c[pd.to_numeric(c["ceiling"], errors="coerce") > 0]


def _align(c, cuts):
    """Erämerkintä voi puuttua toisesta (esim. omistuslista 2026-10-31_023.txt, palkkaraja erällä ilta): kun päivälle
    on vain yksi katto ja yksi palkkarajaerä, ne yhdistetään."""
    c = c.copy()
    have = set(zip(c["date"], c["slate"]))
    for d, g in cuts.groupby("date"):
        sl = set(g["slate"])
        cd = c[c["date"] == d]
        if len(sl) == 1 and len(cd) == 1 and (d, next(iter(sl))) not in have:
            c.loc[cd.index, "slate"] = next(iter(sl))
    return c


def table(size=None):
    """Kirjatut illat ja niiden katto (size = vain saman kokoonpanokoon kisat)."""
    import track as T
    cuts = T.read_cutlines(quiet=True)[0]
    c = ceilings()
    if cuts.empty or c.empty:
        return pd.DataFrame()
    cuts = cuts.assign(date=cuts["date"].astype(str), slate=cuts["slate"].fillna("").astype(str))
    c = _align(c, cuts)
    m = cuts.merge(c[["date", "slate", "ceiling", "games", "size", "source"]], on=["date", "slate"], how="inner")
    if size:
        m = m[m["size"].astype(int) == int(size)]
    return m


def _fit(y, games, at):
    """Suhde illan otteluiden määrän funktiona: log(suhde) = a + b log(ottelut). Sovitus, kun iltoja on vähintään 8
    ja otteluiden määrä vaihtelee; muuten mediaani. Ennuste rajataan havaittujen suhteiden väliin."""
    y, g = np.asarray(y, float), np.asarray(games, float)
    ok = np.isfinite(y) & (y > 0) & (g > 0)
    y, g = y[ok], g[ok]
    if not len(y):
        return None, None
    if at is None or len(y) < 8 or len(np.unique(g)) < 3:
        return float(np.median(y)), None
    b, a = np.polyfit(np.log(g), np.log(y), 1)
    return float(np.clip(np.exp(a + b * np.log(at)), y.min(), y.max())), float(b)


def ratios(contest, games=None, size=None, log=None):
    """Voittajan ja palkkarajan suhde illan kattoon kaikista saman kokoonpanokoon illoista (games = tämän illan
    otteluiden määrä) tai None, jos iltoja on alle MIN_NIGHTS. {"win", "cash", "n", "slope_win", "slope_cash"}"""
    m = table(size or size_of())
    if m.empty:
        return None
    m = m[m["contest"].astype(float).round(2) == round(float(contest), 2)]
    if len(m) < MIN_NIGHTS:
        return None
    mw = m.dropna(subset=["winner"])
    win, bw = _fit(mw["winner"] / mw["ceiling"], mw["games"], games) if len(mw) >= MIN_NIGHTS else (None, None)
    cash, bc = _fit(m["cutline"] / m["ceiling"], m["games"], games)
    out = {"win": win, "cash": cash, "n": int(len(m)), "slope_win": bw, "slope_cash": bc}
    if log:
        lab = f"{float(contest):.2f} €".replace(".", ",")
        w = f"voittaja {win:.2f} x katto, " if win else ""
        how = f", sovitettu {games} ottelun iltaan" if bc is not None else ", mediaani"
        log(f"    {lab}: {w}palkkaraja {cash:.2f} x katto ({out['n']} illasta{how})")
    return out


class Level:
    """Tavoitetaso simulaatioittain: suhde x simuloidun illan katto (ratio + groups) tai kiinteä taso skaalattuna
    illan kokonaispisteillä (base)."""

    def __init__(self, ratio=None, groups=None, base=None, rules=None, keep=None):
        self.ratio, self.groups, self.base, self.rules, self.keep = ratio, groups, base, rules, keep
        self._cache = {}

    def __call__(self, M):
        key = id(M)
        if key not in self._cache:
            if self.ratio is not None and self.groups is not None:
                v = self.ratio * ceiling(M, self.groups, self.rules)
            else:
                night = (M[:, self.keep] if self.keep is not None else M).sum(1)
                v = self.base * night / max(float(night.mean()), 1e-9)
            self._cache[key] = (M, v)                            # M mukana: id ei vapaudu uudelleenkäyttöön
        return self._cache[key][1]


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    update()
    m = table()
    if m.empty:
        print("Ei iltoja, joilla on sekä palkkaraja että katto.")
        return
    m = m.assign(cut_r=m["cutline"] / m["ceiling"], win_r=m["winner"] / m["ceiling"])
    print(m[["date", "slate", "contest", "size", "games", "source", "ceiling", "cutline", "winner", "cut_r", "win_r"]]
          .sort_values(["date", "slate", "contest"]).round(3).to_string(index=False))
    sz = size_of()
    for g in (None, 4, 8, 12):
        print(f"\n{sz} pelaajan kisa, ilta jossa {g} ottelua:" if g else f"\n{sz} pelaajan kisa, kaikki illat (mediaani):")
        for c in (0.23, 5.75):
            ratios(c, games=g, log=print)


if __name__ == "__main__":
    main()
