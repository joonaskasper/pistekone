"""
Valitsee parhaan kokoonpanon (suurin xPTS) budjetin ja pelipaikkasääntöjen rajoissa.
Kokonaislukuoptimointi (scipy.optimize.milp / HiGHS): tulos on taatusti paras mahdollinen annetuilla säännöillä.

TÄYTÄ OMAN PELISI SÄÄNNÖT tiedostoon rules.json (mallipohja: examples/rules_example.json):
  budget             kokonaisbudjetti
  slots              pelipaikkojen määrät: G (maalivahti), D (puolustaja), F (hyökkääjä = C+W) tai erikseen C ja W;
                     määrä voi olla tarkka (2) tai väli [min, max], esim. "C": [2, 3]
  size               pelaajia yhteensä (esim. 9), kun pelipaikkojen määrät ovat välejä (2-3 P ja 5-6 H)
  max_per_team       enintään näin monta pelaajaa samasta joukkueesta (null = ei rajaa)
  captain_multiplier kapteenin kerroin (esim. 2), null = ei kapteenia

Käyttö (malliajon jälkeen):
  python optimize.py --rules rules.json
  python optimize.py --rules rules.json --alternatives 3 --exclude "McDavid,Kucherov" --include "Celebrini"
"""
import argparse
import datetime as dt
import html
import json
import re
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {"G": ["goalkeeper"], "D": ["defender"], "F": ["center", "winger"], "C": ["center"], "W": ["winger"]}
POS_SHORT = {"center": "C", "winger": "W", "defender": "D", "goalkeeper": "G"}


def goalie_rule_on(rules):
    """Maalivahtisääntö: maalivahti ei pelaa omia kenttäpelaajia vastaan. rules.json "avoid_goalie_vs_opp"
    tai config.AVOID_GOALIE_VS_OPP (oletus päällä)."""
    if "avoid_goalie_vs_opp" in rules and rules["avoid_goalie_vs_opp"] is not None:
        return bool(rules["avoid_goalie_vs_opp"])
    try:
        import config
        return bool(getattr(config, "AVOID_GOALIE_VS_OPP", True))
    except Exception:
        return True


def _canon(x):
    try:
        import sources
        return sources.team_code_any(x)
    except Exception:
        return str(x).strip().upper()


def opp_codes(d):
    """Joukkue ja vastustaja yhtenäisinä koodeina (NHL-lyhenteet). Vastustaja None, jos tuntematon
    tai pelejä on useita (kierros, jossa joukkue pelaa useammin kuin kerran)."""
    clubs = [_canon(c) for c in d["Club"]]
    col = "opp" if "opp" in d else ("opp_str" if "opp_str" in d else None)
    opps = []
    for o in (d[col] if col else [None] * len(d)):
        if o is None or (isinstance(o, float) and np.isnan(o)) or "," in str(o) or not str(o).strip():
            opps.append(None)
            continue
        t = re.sub(r"^(vs\.?|@)\s*", "", str(o).strip(), flags=re.I)
        opps.append(_canon(t) if t else None)
    return np.array(clubs, dtype=object), np.array(opps, dtype=object)


def goalie_conflicts(team):
    """Lista: maalivahti ja hänen vastustajansa kenttäpelaajat samassa kokoonpanossa."""
    clubs, opps = opp_codes(team)
    pos = team["Position"].to_numpy()
    names = team["Name"].astype(str).to_numpy() if "Name" in team else np.array([""] * len(team))
    out = []
    for i in np.flatnonzero(pos == "goalkeeper"):
        if opps[i] is None:
            continue
        vs = [names[j] for j in range(len(team)) if pos[j] != "goalkeeper" and clubs[j] == opps[i]]
        if vs:
            out.append(f"{names[i]} vastaan {', '.join(vs)}")
    return out


def _match(df, names):
    full = (df["FName"].fillna("") + " " + df["Name"]).str.lower()
    hit = pd.Series(False, index=df.index)
    for n in names:
        n = n.strip().lower()
        if n:
            hit |= full.str.contains(n, regex=False)
    return hit


def _price_units(prices, budget):
    """Hinnat ja budjetti kokonaislukuyksiköiksi (esim. 7.4 -> 74). Palauttaa (hinnat, budjetti, yksikkö)."""
    for scale in (1, 10, 100):
        pu = np.round(np.asarray(prices, float) * scale)
        if np.allclose(pu / scale, np.asarray(prices, float), atol=1e-9):
            break
    pu = pu.astype(np.int64)
    bu = int(np.floor(float(budget) * scale + 1e-9))
    g = int(np.gcd.reduce(np.append(pu[pu > 0], bu))) if bu > 0 else 1
    return pu // max(g, 1), bu // max(g, 1), max(g, 1) / scale


def _slot_dims(rules):
    """Paikkamäärien ylärajat laskureille G, D, C, W (F = C + W)."""
    sl = rules["slots"]
    hi = lambda g: (sl[g][1] if isinstance(sl[g], (list, tuple)) else sl[g]) if g in sl else None
    f = hi("F")
    out = {}
    for g in ("G", "D"):
        out[g] = hi(g) or 0
    for g in ("C", "W"):
        out[g] = hi(g) if hi(g) is not None else (f or 0)
        if f is not None:
            out[g] = min(out[g], f)
    return out


def _size(rules):
    """Pelaajien kokonaismäärä: rules['size'] tai pelipaikkojen alarajojen summa."""
    if rules.get("size"):
        return int(rules["size"])
    return sum((v[0] if isinstance(v, (list, tuple)) else v) for k, v in rules["slots"].items() if k in ("G", "D", "F"))


def _counts_ok(rules, g, dd, c, w):
    if rules.get("size") and g + dd + c + w != int(rules["size"]):
        return False
    cnt = {"G": g, "D": dd, "C": c, "W": w, "F": c + w}
    for k, v in rules["slots"].items():
        lo, hi = (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)
        if not lo <= cnt[k] <= hi:
            return False
    return True


def verify(df, rules, value="e_pts", include=(), exclude=(), max_nodes=3_000_000):
    """RIIPPUMATON tarkistus ilman lineaarista optimointia: haarautuva haku, jonka ylärajana on tarkka
    dynaamisen ohjelmoinnin taulukko (budjetti x pelipaikat, joukkueraja höllennetty). Haku käy läpi kaikki
    vaihtoehdot, joita raja ei todistetusti sulje pois, joten tulos on taatusti paras mahdollinen.
    Palauttaa (paras arvo, valittujen indeksit, valmis). valmis=False: haku keskeytettiin max_nodes-rajaan.
    (None, None, True) = sääntöjä ei voi täyttää."""
    if (rules.get("captain_multiplier") or 1.0) > 1.0:
        raise ValueError("Tarkistus ei tue kapteenia")
    d = df[~_match(df, exclude)] if exclude else df
    must = set(d.index[_match(d, include)]) if include else set()
    pos = d["Position"].map(POS_SHORT).to_numpy()
    keep = np.isin(pos, ["G", "D", "C", "W"])
    d, pos = d[keep], pos[keep]
    vals = d[value].fillna(0.0).to_numpy(float)
    pu, B, _ = _price_units(d["Price"], rules["budget"])
    dims = _slot_dims(rules)
    # Varmasti turha pelaaja pois: jos riittävän moni saman pelipaikan pelaaja on halvempi (tai yhtä kallis) ja
    # vähintään yhtä hyvä, hänet voi aina vaihtaa johonkin niistä menettämättä pisteitä, vaikka kokoonpanossa
    # olisi jo osa niistä ja joukkuerajat täynnä. Tämä on todistetusti turvallista, eikä muuta tulosta.
    if len(vals):
        size = _size(rules)
        capn = rules.get("max_per_team")
        full = (size - 1) // capn if capn else 0
        rank = np.empty(len(vals), int)
        rank[np.lexsort((np.arange(len(vals)), pu, -vals))] = np.arange(len(vals))
        clubs_all = d["Club"].to_numpy()
        alive = np.ones(len(vals), bool)
        is_must = d.index.isin(list(must))
        grule = goalie_rule_on(rules)
        for j in range(len(vals)):
            if is_must[j]:
                continue                                 # pakollista pelaajaa ei poisteta
            if grule and pos[j] == "G":
                continue                                 # maalivahtisäännössä maalivahteja ei karsita
            dom = (pos == pos[j]) & (pu <= pu[j]) & (vals >= vals[j]) & (rank < rank[j])
            in_lineup = dims[pos[j]] - 1                 # muut saman pelipaikan pelaajat kokoonpanossa (enintään)
            if dom.sum() <= in_lineup:
                continue
            tc_ = np.sort(pd.Series(clubs_all[dom]).value_counts().to_numpy())[::-1]
            blocked = full + (1 if grule else 0)          # maalivahtisääntö voi sulkea vielä yhden joukkueen
            if dom.sum() - tc_[:blocked].sum() - in_lineup >= 1:
                alive[j] = False
        d, pos, vals, pu = d[alive], pos[alive], vals[alive], pu[alive]
    verify.last_pool = len(vals)
    mustp = set(np.flatnonzero(d.index.isin(list(must))))       # pakolliset sijainteina
    shape = (B + 1, dims["G"] + 1, dims["D"] + 1, dims["C"] + 1, dims["W"] + 1)
    axis = {"G": 1, "D": 2, "C": 3, "W": 4}
    order = np.argsort(-vals, kind="stable")
    n = len(order)
    NEG = -1e18
    base = np.full(shape[1:], NEG, dtype=np.float32)
    for g, dd, c, w in np.ndindex(*shape[1:]):
        if _counts_ok(rules, g, dd, c, w):
            base[g, dd, c, w] = 0.0
    V = [None] * (n + 1)
    V[n] = np.broadcast_to(base, shape).copy()
    for k in range(n - 1, -1, -1):                      # V[k][b, laskurit] = paras arvo pelaajista k.. (ilman joukkuerajaa)
        i = order[k]
        nxt = V[k + 1]
        take = np.full(shape, NEG, dtype=np.float32)
        p, ax = int(pu[i]), axis[pos[i]]
        if p <= B and shape[ax] > 1:
            src = [slice(0, B + 1 - p)] + [slice(None)] * 4
            dst = [slice(p, B + 1)] + [slice(None)] * 4
            src[ax], dst[ax] = slice(1, None), slice(0, -1)
            take[tuple(dst)] = nxt[tuple(src)] + vals[i]
        V[k] = take if i in mustp else np.maximum(nxt, take)       # pakollinen pelaaja: vain ottava haara
    if V[0][B, 0, 0, 0, 0] < -1e17:
        return None, None, True
    cap = rules.get("max_per_team") or 10 ** 9
    clubs = d["Club"].to_numpy()
    gr = goalie_rule_on(rules)
    cc, oc = opp_codes(d) if gr else (None, None)
    need = _size(rules)
    if pd.Series(clubs).value_counts().clip(upper=cap).sum() < need:
        return None, None, True                         # joukkueraja tekee kokoonpanon mahdottomaksi
    nodes = [0]
    best = [-np.inf, None]
    chosen, tc = [], {}
    gopp = []                                           # valitun maalivahdin vastustaja (maalivahtisääntö)

    def clash(i):
        if not gr:
            return False
        if pos[i] == "G":
            return oc[i] is not None and any(pos[j] != "G" and cc[j] == oc[i] for j in chosen)
        return any(o is not None and cc[i] == o for o in gopp)

    def dfs(k, b, cnt, acc):
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return
        ub = V[k][(b,) + cnt]
        if ub < -1e17 or acc + float(ub) + 1e-3 <= best[0]:      # 1e-3: varmuusmarginaali float32-taulukolle
            return                                      # raja: tältä haaralta ei voi löytyä parempaa
        if k == n:
            if acc > best[0]:
                best[0], best[1] = acc, list(chosen)
            return
        i = order[k]
        ax = axis[pos[i]] - 1
        if pu[i] <= b and cnt[ax] < shape[ax + 1] - 1 and tc.get(clubs[i], 0) < cap and not clash(i):
            c2 = list(cnt); c2[ax] += 1
            chosen.append(i); tc[clubs[i]] = tc.get(clubs[i], 0) + 1
            isg = gr and pos[i] == "G"
            if isg:
                gopp.append(oc[i])
            dfs(k + 1, b - int(pu[i]), tuple(c2), acc + vals[i])
            if isg:
                gopp.pop()
            chosen.pop(); tc[clubs[i]] -= 1
        if i not in mustp:
            dfs(k + 1, b, cnt, acc)

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 4 * n + 100))
    try:
        dfs(0, B, (0, 0, 0, 0), 0.0)
    finally:
        sys.setrecursionlimit(old)
        V.clear()                                       # vapauttaa taulukon heti (dfs viittaa itseensä)
    done = nodes[0] <= max_nodes
    if best[1] is None:
        return None, None, done
    return best[0], [d.index[j] for j in best[1]], done


def check_lineup(team, rules, value="e_pts"):
    """Tarkistaa, että kokoonpano täyttää kaikki säännöt. Palauttaa listan rikkeistä (tyhjä = kunnossa)."""
    errs = []
    pu, bu, _ = _price_units(team["Price"], rules["budget"])
    if pu.sum() > bu:
        errs.append(f"budjetti ylittyy ({team['Price'].sum():.2f} > {rules['budget']})")
    p = team["Position"].map(POS_SHORT)
    c = {"G": (p == "G").sum(), "D": (p == "D").sum(), "C": (p == "C").sum(), "W": (p == "W").sum()}
    c["F"] = c["C"] + c["W"]
    for k, v in rules["slots"].items():
        lo, hi = (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)
        if not lo <= c[k] <= hi:
            errs.append(f"pelipaikka {k}: {c[k]} (sallittu {lo}–{hi})")
    if rules.get("size") and len(team) != int(rules["size"]):
        errs.append(f"pelaajia {len(team)} (pitää olla {rules['size']})")
    if rules.get("max_per_team") and team["Club"].value_counts().max() > rules["max_per_team"]:
        errs.append("liikaa pelaajia samasta joukkueesta")
    if team["PlayerID"].duplicated().any() if "PlayerID" in team else False:
        errs.append("sama pelaaja kahdesti")
    if goalie_rule_on(rules):
        for c in goalie_conflicts(team):
            errs.append("maalivahti omia pelaajia vastaan: " + c)
    return errs


def solve(df, rules, include=(), exclude=(), alternatives=1, value="e_pts"):
    """df: pelaajat (Position, Club, Price, e_pts ...). Palauttaa listan ratkaisuja (DataFrame, captain-indeksi)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    d = df[~_match(df, exclude)].reset_index(drop=True) if exclude else df.reset_index(drop=True)
    n = len(d)
    v = d[value].fillna(0.0).to_numpy(float)
    mult = rules.get("captain_multiplier") or 1.0
    cap = mult > 1.0
    nv = 2 * n if cap else n
    c = -np.concatenate([v, (mult - 1.0) * v]) if cap else -v
    A, lo, hi = [], [], []

    def row(coef_x, coef_y=None):
        r = np.zeros(nv)
        r[:n] = coef_x
        if cap and coef_y is not None:
            r[n:] = coef_y
        return r

    pu, bu, _ = _price_units(d["Price"], rules["budget"])                        # hinnat kokonaislukuina: ei pyöristysvirheitä
    A.append(row(pu.astype(float))); lo.append(-np.inf); hi.append(float(bu))
    for g, k in rules["slots"].items():
        kmin, kmax = (k[0], k[1]) if isinstance(k, (list, tuple)) else (k, k)     # tarkka määrä tai väli [min, max]
        A.append(row(d["Position"].isin(GROUPS[g]).astype(float).to_numpy())); lo.append(kmin); hi.append(kmax)
    if rules.get("size"):
        A.append(row(np.ones(n))); lo.append(int(rules["size"])); hi.append(int(rules["size"]))
    if rules.get("max_per_team"):
        for t in d["Club"].unique():
            A.append(row((d["Club"] == t).astype(float).to_numpy())); lo.append(-np.inf); hi.append(rules["max_per_team"])
    if goalie_rule_on(rules):                                    # maalivahti + vastustajan kenttäpelaajat ei samaan
        clubs, opps = opp_codes(d)
        isg = (d["Position"] == "goalkeeper").to_numpy()
        big = float(min(_size(rules), rules.get("max_per_team") or _size(rules)))   # vastustajia korkeintaan näin monta
        for gi in np.flatnonzero(isg):
            if opps[gi] is None:
                continue
            vs = (~isg) & (clubs == opps[gi])
            if vs.any():
                r = vs.astype(float); r[gi] = big
                A.append(row(r)); lo.append(-np.inf); hi.append(big)
    if cap:
        A.append(row(np.zeros(n), np.ones(n))); lo.append(1); hi.append(1)
        for i in range(n):
            r = np.zeros(nv); r[i] = -1; r[n + i] = 1
            A.append(r); lo.append(-np.inf); hi.append(0)
    lb = np.zeros(nv)
    if include:
        lb[:n] = _match(d, include).astype(float).to_numpy()
    sols = []
    for _ in range(max(1, alternatives)):
        res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(nv),
                   bounds=Bounds(lb, np.ones(nv)), options={"mip_rel_gap": 0.0, "time_limit": 120})
        if res.x is None:
            break
        if res.status != 0:                                           # 0 = todistetusti optimaalinen
            print(f"! Ratkaisija ei todistanut optimaalisuutta (tila {res.status}: {res.message})", file=sys.stderr)
        x = np.round(res.x[:n]).astype(bool)
        capt = int(np.argmax(res.x[n:])) if cap else None
        tot = float(v[x].sum() + ((mult - 1.0) * v[capt] if cap else 0.0))
        sols.append((d[x].copy(), capt if cap else None, d, tot))
        r = np.zeros(nv); r[:n] = x.astype(float)                    # seuraava ratkaisu ei saa olla sama
        A.append(r); lo.append(-np.inf); hi.append(x.sum() - 1)
    return sols


def describe(sol, rules, value, idx):
    team, capt, d = sol[:3]
    mult = rules.get("captain_multiplier") or 1.0
    order = {"G": 0, "D": 1, "C": 2, "W": 3}
    t = team.assign(Pos=team["Position"].map(POS_SHORT)).sort_values(["Pos", value], key=lambda s: s.map(order) if s.name == "Pos" else -s)
    total = t[value].sum() + ((mult - 1) * d.loc[capt, value] if capt is not None else 0.0)
    lines = [f"Kokoonpano {idx}:  xPTS {total:.1f}   hinta {t['Price'].sum():.1f} / {rules['budget']}", ""]
    for r in t.itertuples():
        mark = " (K)" if capt is not None and r.Index == capt else ""
        lines.append(f"  {r.Pos:<2} {(r.FName + ' ' + r.Name)[:26]:<27}{r.Club:<5}{r.Price:>6.1f}{getattr(r, value):>8.1f}{mark}")
    return "\n".join(lines)


POS_FI = {"G": "MV", "D": "P", "C": "KH", "W": "LH"}
POS_LONG = {"G": "Maalivahti", "D": "Puolustaja", "C": "Keskushyökkääjä", "W": "Laitahyökkääjä"}

# Kaukalon merkinnät (puolikas kaukalo ylhäältä: keskiviiva ylhäällä, maali alhaalla)
RINK_SVG = """<svg class="marks" viewBox="0 0 400 500" preserveAspectRatio="none" aria-hidden="true">
<rect x="0" y="0" width="400" height="7" fill="var(--red)"/>
<path d="M155 0 A45 45 0 0 0 245 0" fill="none" stroke="var(--blue)" stroke-width="2"/>
<rect x="0" y="168" width="400" height="11" fill="var(--blue)" opacity=".85"/>
<circle cx="92" cy="128" r="5" fill="var(--red)"/><circle cx="308" cy="128" r="5" fill="var(--red)"/>
<circle cx="100" cy="330" r="50" fill="none" stroke="var(--red)" stroke-width="2" opacity=".55"/>
<circle cx="300" cy="330" r="50" fill="none" stroke="var(--red)" stroke-width="2" opacity=".55"/>
<circle cx="100" cy="330" r="5" fill="var(--red)"/><circle cx="300" cy="330" r="5" fill="var(--red)"/>
<line x1="14" y1="446" x2="386" y2="446" stroke="var(--red)" stroke-width="2"/>
<path d="M164 446 A36 36 0 0 1 236 446 Z" fill="var(--crease)" stroke="var(--red)" stroke-width="1.5"/>
<rect x="184" y="446" width="32" height="12" rx="2" fill="none" stroke="var(--red)" stroke-width="2"/>
</svg>"""

PAGE = """<!doctype html>
<html lang="fi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kokoonpano – kierros __RND__</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Saira+Condensed:wght@500;600;700&family=Saira:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {
  --page:#e4eaef; --panel:#ffffff; --ink:#16202a; --mut:#5b6976; --line:#d2dce3;
  --ice:#f5f9fb; --ice-edge:#bccbd5; --crease:#cfe3f3; --blue:#2152a3; --red:#c23b3b; --warn:#a86a12;
  --tok:#ffffff; --tok-ink:#16202a; --tok-mut:#5b6976; --bar:#d6e2f2; --swap:#2152a3;
  --cond:"Saira Condensed","Arial Narrow","Roboto Condensed",system-ui,sans-serif;
  --body:"Saira",system-ui,-apple-system,"Segoe UI",sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page:#0f1b26; --panel:#152535; --ink:#e6edf2; --mut:#93a4b3; --line:#25394b;
    --ice:#d3dfe6; --ice-edge:#8fa6b6; --crease:#a9c8e2; --blue:#2a5fb8; --red:#b8363a; --warn:#e0a948;
    --tok:#f7fafc; --tok-ink:#16202a; --tok-mut:#55636f; --bar:#22406a; --swap:#7fa8ff;
  }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:15px/1.5 var(--body); }
.wrap { max-width:1180px; margin:0 auto; padding:28px 16px 40px; }
header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:8px 24px; margin-bottom:18px; }
h1 { margin:0; font:700 clamp(30px,5vw,44px)/1 var(--cond); letter-spacing:.01em; }
.sub { color:var(--mut); margin:6px 0 0; max-width:70ch; font-size:14px; }
.stamp { color:var(--mut); font-size:13px; }

.tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:16px; }
.tab { font:inherit; color:var(--ink); background:transparent; border:1px solid var(--line); border-radius:999px;
       padding:6px 14px; cursor:pointer; display:flex; gap:10px; align-items:baseline; }
.tab b { font:600 17px/1 var(--cond); }
.tab small { color:var(--mut); font-size:12px; }
.tab[aria-selected="true"] { background:var(--ink); color:var(--page); border-color:var(--ink); }
.tab[aria-selected="true"] small { color:inherit; opacity:.75; }
.tab:focus-visible, .rowbtn:focus-visible { outline:3px solid var(--swap); outline-offset:2px; }

.panel { display:grid; grid-template-columns:minmax(0,1.35fr) minmax(0,1fr); gap:20px; align-items:start; }
.panel + .panel { margin-top:36px; }
.js .panel[hidden] { display:none; }

/* Kaukalo */
.rink { position:relative; background:var(--ice); border:3px solid var(--ice-edge); border-top-width:0;
        border-radius:0 0 120px 120px / 0 0 90px 90px; aspect-ratio:4/5; min-height:520px;
        display:grid; grid-template-rows:repeat(var(--rows),1fr); row-gap:12px; padding:18px 12px 86px; }
.marks { position:absolute; inset:0; width:100%; height:100%; }
.row { position:relative; display:flex; justify-content:center; align-items:center; gap:clamp(6px,1.6vw,14px); }
.tok { width:clamp(96px,30%,168px); background:var(--tok); color:var(--tok-ink); border:1px solid var(--ice-edge);
       border-radius:8px; padding:7px 9px 8px; box-shadow:0 2px 0 rgba(22,32,42,.12); position:relative; }
.tok .top { display:flex; justify-content:space-between; align-items:center; gap:6px; font-size:12px; color:var(--tok-mut); }
.tok .pos { font:600 12px/1 var(--cond); color:#fff; background:var(--blue); border-radius:4px; padding:3px 5px 2px; }
.tok.g .pos { background:var(--red); }
.tok .nm { display:block; margin-top:4px; font:700 clamp(16px,2.1vw,20px)/1.05 var(--cond); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tok .opp { display:block; font-size:12px; color:var(--tok-mut); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tok .bot { display:flex; justify-content:space-between; align-items:baseline; margin-top:3px; }
.tok .xp { font:700 clamp(20px,2.6vw,26px)/1 var(--cond); font-variant-numeric:tabular-nums; }
.tok .pr { font:500 13px/1 var(--cond); color:var(--tok-mut); font-variant-numeric:tabular-nums; }
.tok.new { border:2px solid var(--blue); padding:6px 8px 7px; }
.tok.new::after { content:"vaihto"; position:absolute; top:-9px; right:8px; background:var(--blue); color:#fff;
                  font:600 11px/1 var(--body); padding:3px 6px; border-radius:4px; }
.tok .flag { position:absolute; top:-9px; left:8px; background:var(--warn); color:#16202a;
             font:600 11px/1 var(--body); padding:3px 6px; border-radius:4px; }
.tok .lbl { font:400 11px/1 var(--body); }
.tok .cap { font:700 11px/1 var(--cond); background:#f2c14e; color:#16202a; border-radius:4px; padding:3px 5px 2px; margin-left:4px; }

/* Yhteenveto */
.side { display:grid; gap:14px; }
.box { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px 18px; }
.score { display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }
.score .big { font:700 clamp(52px,7vw,72px)/.9 var(--cond); font-variant-numeric:tabular-nums; letter-spacing:-.01em; }
.score .unit { font:600 20px/1 var(--cond); color:var(--mut); }
.score .delta { font:600 16px/1 var(--cond); color:var(--mut); margin-left:auto; }
.hint { color:var(--mut); font-size:13px; margin:6px 0 0; }
.ok { margin:10px 0 0; padding:8px 10px; border-radius:8px; font-size:13px; background:var(--bar); color:var(--ink); }
.meter { height:10px; border-radius:5px; background:var(--line); overflow:hidden; margin:10px 0 6px; }
.meter i { display:block; height:100%; background:var(--blue); width:var(--w); }
.kv { display:flex; justify-content:space-between; font-size:14px; }
.kv b { font:600 17px/1.2 var(--cond); font-variant-numeric:tabular-nums; }
h3 { margin:0 0 8px; font:600 18px/1.2 var(--cond); }
.teams { display:grid; gap:6px; margin:0; padding:0; list-style:none; }
.teams li { display:flex; justify-content:space-between; align-items:center; font-size:14px; }
.dots { display:flex; gap:4px; }
.dots i { width:10px; height:10px; border-radius:50%; border:1.5px solid var(--mut); }
.dots i.on { background:var(--ink); border-color:var(--ink); }
.swap { margin:0; padding:0; list-style:none; font-size:14px; display:grid; gap:4px; }
.swapgrid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.swapgrid .hint { margin:0 0 4px; }
.swap .out { color:var(--mut); text-decoration:line-through; }
.swap .in { font-weight:600; }

/* Taulukko */
.detail { grid-column:1 / -1; overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th, td { padding:8px 10px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }
th { color:var(--mut); font-weight:500; font-size:13px; }
th.l, td.l { text-align:left; }
tbody tr:last-child td { border-bottom:0; }
td.nm { font-weight:600; }
td .pos { display:inline-block; min-width:30px; text-align:center; font:600 12px/1 var(--cond); padding:4px 5px 3px; border-radius:4px;
          border:1px solid var(--line); color:var(--mut); }
td.x { font:700 17px/1 var(--cond); font-variant-numeric:tabular-nums;
       background:linear-gradient(90deg,var(--bar) var(--w),transparent var(--w)); }
td.num { font-variant-numeric:tabular-nums; }
tr.new td.nm::after { content:" vaihto"; color:var(--swap); font-weight:500; font-size:12px; }
.warnc { color:var(--warn); font-weight:600; }
.gd { color:var(--mut); font-size:12px; }
footer { color:var(--mut); font-size:13px; margin-top:28px; max-width:80ch; }

@media (max-width:860px) { .panel { grid-template-columns:1fr; } .rink { min-height:0; } }
@media (max-width:480px) {
  .rink { padding:12px 6px 70px; border-radius:0 0 70px 70px / 0 0 60px 60px; }
  .rink { aspect-ratio:auto; padding-bottom:100px; }
  .tok { padding:6px 6px 7px; } .tok .top { font-size:11px; } .tok .lbl { display:none; }
}
@media (prefers-reduced-motion:no-preference) {
  .js .panel.show .tok.new { animation:pop .45s ease-out both; }
  @keyframes pop { from { transform:scale(.92); opacity:.3; } to { transform:none; opacity:1; } }
}
</style></head><body>
<div class="wrap">
<header>
  <div><h1>Kokoonpano, kierros __RND__</h1><p class="sub">__RULES__</p></div>
  <div class="stamp">Päivitetty __STAMP__</div>
</header>
__TABS__
__PANELS__
<footer>xPTS = odotetut fantasypisteet. Jääaika = ennustettu kokonaisjääaika minuutteina ottelua kohden (tasakenttä + ylivoima + alivoima, kuten NHL.comissa); osat näkyvät, kun vie hiiren luvun päälle.
Vaihto = pelaaja, joka ei ole parhaassa kokoonpanossa. MV = maalivahti, P = puolustaja, KH = keskushyökkääjä,
LH = laitahyökkääjä, YV1/YV2 = ylivoimakenttä, YV1+YV2 = molemmissa ylivoimakentissä. Epävarma = loukkaantumis- tai kokoonpanotieto heikentää pelaamisen todennäköisyyttä.</footer>
</div>
<script>
(function () {
  document.documentElement.classList.add("js");
  var tabs = [].slice.call(document.querySelectorAll(".tab"));
  var panels = [].slice.call(document.querySelectorAll(".panel"));
  function show(i, focus) {
    tabs.forEach(function (t, j) { t.setAttribute("aria-selected", j === i); t.tabIndex = j === i ? 0 : -1; });
    panels.forEach(function (p, j) { p.hidden = j !== i; p.classList.toggle("show", j === i); });
    if (focus) tabs[i].focus();
  }
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () { show(i); });
    t.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") show((i + 1) % tabs.length, true);
      if (e.key === "ArrowLeft") show((i - 1 + tabs.length) % tabs.length, true);
    });
  });
  if (tabs.length) show(0);
})();
</script>
</body></html>
"""

SING = {"G": "maalivahti", "D": "puolustaja", "F": "hyökkääjä", "C": "keskushyökkääjä", "W": "laitahyökkääjä"}
PART = {"G": "maalivahtia", "D": "puolustajaa", "F": "hyökkääjää", "C": "keskushyökkääjää", "W": "laitahyökkääjää"}


def rules_text(rules):
    """Sääntöjen kuvaus sivun alaotsikkoon, esim. 'Budjetti 107. 1 maalivahti, 2 puolustajaa, 6 hyökkääjää ...'."""
    slots = []
    for g, k in rules["slots"].items():
        if isinstance(k, (list, tuple)):
            slots.append(f"{k[0]}–{k[1]} {PART.get(g, g)}")
        else:
            slots.append(f"{k} {SING.get(g, g) if k == 1 else PART.get(g, g)}")
    parts = [f"Budjetti {rules['budget']:g}", ", ".join(slots) + (f" (yhteensä {rules['size']})" if rules.get("size") else "")]
    if rules.get("max_per_team"):
        parts.append(f"Enintään {rules['max_per_team']} pelaajaa samasta joukkueesta")
    if rules.get("captain_multiplier"):
        parts.append(f"Kapteeni x{rules['captain_multiplier']:g}")
    if goalie_rule_on(rules):
        parts.append("Maalivahti ei pelaa omia kenttäpelaajia vastaan")
    return ". ".join(parts) + "."


def _num(r, col):
    v = getattr(r, col, None)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def _fi(x, nd=1):
    return f"{x:.{nd}f}"


def _role(r, pos):
    """Rooli tekstinä: '1. ketju, YV1', '2. pari', 'aloittaa 80 %'."""
    if pos == "G":
        ps = _num(r, "p_start")
        if ps is None:
            return ""
        sub = _num(r, "g_pick") == 1 and ps < 0.99            # dailyn vaihtosääntö: muuten joukkuekaveri pelaa
        return f"aloittaa {ps * 100:.0f} %" + (", muuten vaihto" if sub else "")
    parts = []
    lvl = _num(r, "pair" if pos == "D" else "line")
    if lvl:
        parts.append(f"{int(lvl)}. {'pari' if pos == 'D' else 'ketju'}")
    pp = _num(r, "pp")
    if pp:
        parts.append("YV1+YV2" if int(pp) == 3 else f"YV{int(pp)}")
    return ", ".join(parts)


def _goalie_detail(r):
    """Maalivahdin ottelun odotukset (ehdollisena sille, että hän aloittaa)."""
    parts = []
    for col, fmt in (("e_pts_if_starts", "jos aloittaa {:.1f} xPTS"), ("p_win", "voitto {:.0%}"), ("mu_sa", "laukauksia {:.1f}"), ("mu_ga", "päästetyt {:.1f}"),
                     ("p_saves35", "35+ torjuntaa {:.0%}"), ("p_shutout", "nollapeli {:.0%}")):
        v = _num(r, col)
        if v is not None:
            parts.append(fmt.format(v).replace("%", " %"))
    return ", ".join(parts)


def _unsure(r, pos):
    a = _num(r, "avail")
    return pos != "G" and a is not None and a < 0.9


def _formation(t):
    """Rivit kaukaloon: hyökkääjät kolmen riveissä (keskushyökkääjä keskelle), puolustajat, maalivahti."""
    C = [r for r in t if r[1] == "C"]
    W = [r for r in t if r[1] == "W"]
    rows = []
    while C or W:
        mid = C.pop(0) if C else W.pop(0)
        left = W.pop(0) if W else (C.pop(0) if C else None)
        right = W.pop(0) if W else (C.pop(0) if C else None)
        rows.append([x for x in (left, mid, right) if x is not None])
    D = [r for r in t if r[1] == "D"]
    rows += [D[i:i + 3] for i in range(0, len(D), 3)]
    G = [r for r in t if r[1] == "G"]
    rows += [G[i:i + 3] for i in range(0, len(G), 3)]
    return rows


def render_html(sols, rules, rnd, value="e_pts", note=""):
    mult = rules.get("captain_multiplier") or 1.0
    key = "PlayerID" if "PlayerID" in sols[0][0] else None
    pid = (lambda r: getattr(r, "PlayerID")) if key else (lambda r: r.Index)
    best_ids = set(sols[0][0]["PlayerID"]) if key else set(sols[0][0].index)
    best_names = {(r.PlayerID if key else r.Index): f"{r.FName} {r.Name}".strip() for r in sols[0][0].itertuples()}
    order = {"G": 0, "D": 1, "C": 2, "W": 3}
    budget = float(rules["budget"])
    maxt = rules.get("max_per_team")
    tabs, panels = [], []
    for i, (team, capt, d, _tot) in enumerate(sols, 1):
        t = team.assign(Pos=team["Position"].map(POS_SHORT))
        t = t.sort_values(["Pos", value], key=lambda s: s.map(order) if s.name == "Pos" else -s)
        total = t[value].sum() + ((mult - 1) * d.loc[capt, value] if capt is not None else 0.0)
        price = float(t["Price"].sum())
        mx = max(float(t[value].max()), 1e-9)
        delta = total - sols[0][3]
        title = "Paras kokoonpano" if i == 1 else f"Vaihtoehto {i}"

        # --- pelaajakortit kaukaloon ---
        recs = []
        for r in t.itertuples():
            recs.append((r, r.Pos))
        rows_html = []
        for row in _formation(recs):
            toks = []
            for r, pos in row:
                new = i > 1 and pid(r) not in best_ids
                full = html.escape(f"{r.FName} {r.Name}".strip())
                opp = html.escape(str(getattr(r, "opp", "") or "")) if pd.notna(getattr(r, "opp", None)) else ""
                cap = '<span class="cap">K</span>' if capt is not None and r.Index == capt else ""
                warn = '<span class="flag">epävarma</span>' if _unsure(r, pos) else ""
                role = _role(r, pos)
                toks.append(
                    f'<div class="tok{" g" if pos == "G" else ""}{" new" if new else ""}" title="{full}, {POS_LONG[pos].lower()}">'
                    f'<div class="top"><span><span class="pos">{POS_FI[pos]}</span>{cap}</span><span>{html.escape(str(r.Club))}</span></div>'
                    f'<span class="nm">{html.escape(str(r.Name))}</span>'
                    f'<span class="opp">{opp or "&nbsp;"}</span>'
                    f'<span class="opp">{html.escape(role) or "&nbsp;"}</span>{warn}'
                    f'<div class="bot"><span class="xp">{_fi(getattr(r, value))}</span><span class="pr"><span class="lbl">hinta </span>{_fi(r.Price)}</span></div></div>')
            rows_html.append(f'<div class="row">{"".join(toks)}</div>')
        rink = (f'<div class="rink" style="--rows:{len(rows_html)}" role="img" aria-label="{title} kaukalossa">'
                f'{RINK_SVG}{"".join(rows_html)}</div>')

        # --- yhteenveto ---
        dl = "" if i == 1 else f'<span class="delta">{delta:+.1f} parhaaseen</span>'
        score = (f'<div class="box"><div class="score"><span class="big">{total:.1f}</span><span class="unit">xPTS</span>{dl}</div>'
                 f'<p class="hint">{title}: odotetut fantasypisteet yhteensä.</p>'
                 + (f'<p class="ok">{html.escape(note)}</p>' if note and i == 1 else "") + '</div>')
        used = min(price / budget, 1.0) if budget else 0
        money = (f'<div class="box"><h3>Budjetti</h3><div class="meter"><i style="--w:{used * 100:.1f}%"></i></div>'
                 f'<div class="kv"><span>Käytetty</span><b>{price:.1f} / {budget:g}</b></div>'
                 f'<div class="kv"><span>Jäljellä</span><b>{budget - price:.1f}</b></div>'
                 f'<div class="kv"><span>xPTS / hinta</span><b>{total / price if price else 0:.2f}</b></div></div>')
        counts = t["Club"].value_counts()
        cap_n = int(maxt) if maxt else int(counts.max())
        tl = "".join(f'<li><span>{html.escape(str(c))}</span><span class="dots" aria-label="{n} / {cap_n}">'
                     + "".join(f'<i class="{"on" if k < n else ""}"></i>' for k in range(max(cap_n, n))) + "</span></li>"
                     for c, n in counts.items())
        teams = (f'<div class="box"><h3>Joukkueet</h3><ul class="teams">{tl}</ul>'
                 + (f'<p class="hint">Enintään {maxt} pelaajaa samasta joukkueesta.</p>' if maxt else "") + "</div>")
        swaps = ""
        if i > 1:
            ids = set(t["PlayerID"]) if key else set(t.index)
            outs = [best_names[x] for x in best_names if x not in ids]
            ins = [f"{r.FName} {r.Name}".strip() for r in t.itertuples() if pid(r) not in best_ids]
            lo = "".join(f'<li><span class="out">{html.escape(o)}</span></li>' for o in outs)
            ln = "".join(f'<li><span class="in">{html.escape(n)}</span></li>' for n in ins)
            swaps = (f'<div class="box"><h3>Erot parhaaseen</h3><div class="swapgrid">'
                     f'<div><p class="hint">Pois</p><ul class="swap">{lo}</ul></div>'
                     f'<div><p class="hint">Tilalle</p><ul class="swap">{ln}</ul></div></div></div>')
        side = f'<div class="side">{score}{swaps}{money}{teams}</div>'

        # --- taulukko ---
        trs = []
        for r in t.itertuples():
            pos = r.Pos
            new = i > 1 and pid(r) not in best_ids
            name = html.escape(f"{r.FName} {r.Name}".strip()) + (" (K)" if capt is not None and r.Index == capt else "")
            opp = html.escape(str(r.opp)) if pd.notna(getattr(r, "opp", None)) else ""
            es, pp, sh = _num(r, "toi_ES"), _num(r, "toi_PP"), _num(r, "toi_SH")
            toi = ""
            if es is not None and pos != "G":
                tip = f"tasakenttä {es:.1f} + ylivoima {pp or 0:.1f}" + (f" + alivoima {sh:.1f}" if sh is not None else "")
                toi = f'<span title="{tip}">{es + (pp or 0) + (sh or 0):.1f}</span>'

            role = html.escape(_role(r, pos)) + (' <span class="warnc">epävarma</span>' if _unsure(r, pos) else "")
            if pos == "G" and _goalie_detail(r):
                role += f'<br><span class="gd">{html.escape(_goalie_detail(r))}</span>'
            v = getattr(r, value)
            ppp = _num(r, "e_pts_per_price")
            ppp = ppp if ppp is not None else (v / r.Price if r.Price else 0.0)
            trs.append(f'<tr class="{"new" if new else ""}"><td class="l"><span class="pos">{POS_FI[pos]}</span></td>'
                       f'<td class="l nm">{name}</td><td class="l">{html.escape(str(r.Club))}</td><td class="l">{opp}</td>'
                       f'<td class="l">{role}</td><td class="num">{toi}</td><td class="num">{r.Price:.1f}</td>'
                       f'<td class="x" style="--w:{100 * v / mx:.0f}%">{v:.1f}</td><td class="num">{ppp:.2f}</td></tr>')
        table = (f'<div class="box detail"><table><thead><tr><th class="l">Pp</th><th class="l">Pelaaja</th>'
                 f'<th class="l">Joukkue</th><th class="l">Ottelu</th><th class="l">Rooli</th><th>Jääaika</th><th>Hinta</th>'
                 f'<th>xPTS</th><th>xPTS/hinta</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>')

        panels.append(f'<section class="panel" id="p{i}" role="tabpanel" aria-label="{title}">{rink}{side}{table}</section>')
        small = "" if i == 1 else f"<small>{delta:+.1f}</small>"
        tabs.append(f'<button class="tab" role="tab" aria-controls="p{i}">{title} <b>{total:.1f} xPTS</b>{small}</button>')

    tabs_html = f'<div class="tabs" role="tablist">{"".join(tabs)}</div>' if len(sols) > 1 else ""
    return (PAGE.replace("__RND__", html.escape(str(rnd))).replace("__RULES__", html.escape(rules_text(rules)))
            .replace("__STAMP__", dt.datetime.now().strftime("%d.%m.%Y klo %H.%M"))
            .replace("__TABS__", tabs_html).replace("__PANELS__", "\n".join(panels)))

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Paras kokoonpano budjetin ja sääntöjen rajoissa")
    ap.add_argument("--rules", default="rules.json")
    ap.add_argument("--file", default="output/expected_points_rounds.csv")
    ap.add_argument("--budget", type=float, help="Ylikirjoittaa rules.json:n budjetin (päivittäisfantasyssa vaihtuu)")
    ap.add_argument("--max-per-team", type=int, help="Ylikirjoittaa rules.json:n rajan: enintään N pelaajaa samasta joukkueesta (0 = ei rajaa)")
    ap.add_argument("--round", type=int)
    ap.add_argument("--alternatives", type=int, default=1, help="Montako parasta erilaista kokoonpanoa")
    ap.add_argument("--include", default="", help="Pakolliset pelaajat pilkuilla eroteltuna (nimen osa)")
    ap.add_argument("--exclude", default="", help="Pois suljetut pelaajat pilkuilla eroteltuna (nimen osa)")
    ap.add_argument("--save", help="Tallenna paras kokoonpano CSV:hen")
    ap.add_argument("--html", nargs="?", const="", metavar="TIEDOSTO",
                    help="Kirjoita kokoonpanot nettisivulle ja avaa selaimessa (oletus: lineup.html tulostiedoston kansioon)")
    ap.add_argument("--no-open", action="store_true", help="Älä avaa sivua automaattisesti")
    ap.add_argument("--allow-goalie-vs-opp", action="store_true",
                    help="Salli maalivahti ja hänen vastustajansa kenttäpelaajat samaan kokoonpanoon")
    ap.add_argument("--no-verify", action="store_true", help="Ohita riippumaton optimaalisuuden tarkistus")
    a = ap.parse_args(argv)
    try:
        import scipy  # noqa: F401
    except ImportError:
        sys.exit("Asenna scipy:  pip install scipy")
    rules = json.load(open(a.rules, encoding="utf-8"))
    if a.allow_goalie_vs_opp:
        rules["avoid_goalie_vs_opp"] = False
    if a.budget is not None:
        rules["budget"] = a.budget
    if a.max_per_team is not None:
        rules["max_per_team"] = a.max_per_team or None
    df = pd.read_csv(a.file, encoding="utf-8-sig")
    rnd = a.round if a.round is not None else df["round"].min()
    df = df[df["round"] == rnd]
    sols = solve(df, rules, [s for s in a.include.split(",") if s], [s for s in a.exclude.split(",") if s], a.alternatives)
    if not sols:
        sys.exit("Ratkaisua ei löytynyt: tarkista budjetti, pelipaikat ja pakolliset pelaajat.")
    print(f"\nKierros {rnd}\n")
    for i, s in enumerate(sols, 1):
        print(describe(s, rules, "e_pts", i) + "\n")
    bad = [(i, e) for i, s in enumerate(sols, 1) for e in check_lineup(s[0], rules)]
    if bad:
        sys.exit("VIRHE: kokoonpano rikkoo sääntöjä: " + "; ".join(f"{i}: {e}" for i, e in bad))
    note = ""
    if not a.no_verify and not (rules.get("captain_multiplier") or 1.0) > 1.0:
        inc = [x for x in a.include.split(",") if x]
        exc = [x for x in a.exclude.split(",") if x]
        vv, _, done = verify(df, rules, include=inc, exclude=exc)
        if not done:
            print("Varmistus: riippumaton tarkistus keskeytyi (liian laaja haku); MILP-ratkaisija ilmoitti tuloksen optimaaliseksi.")
        elif vv is None or abs(vv - sols[0][3]) > 1e-6:
            print(f"!!! VAROITUS: riippumaton tarkistus löysi eri arvon ({vv}) kuin optimoija ({sols[0][3]:.4f}). Ilmoita tästä.")
            note = "Varmistus epäonnistui: tarkistus ja optimoija eivät täsmää."
        else:
            print(f"Varmistettu: riippumaton tarkistus (kaikki vaihtoehdot läpikäyvä haku) löysi saman parhaan arvon {vv:.2f}.\n"
                  "Parempaa kokoonpanoa näillä xPTS-luvuilla ja säännöillä ei ole.")
            note = "Varmistettu paras mahdollinen: riippumaton tarkistus kävi läpi kaikki sääntöjen sallimat kokoonpanot."
    if a.save:
        sols[0][0][["FName", "Name", "Club", "Position", "Price", "e_pts"]].to_csv(a.save, index=False, sep=";", decimal=",", encoding="utf-8-sig")
        print(f"Tallennettu: {a.save}")
    if a.html is not None:
        p = Path(a.html) if a.html else Path(a.file).parent / "lineup.html"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_html(sols, rules, rnd, note=note), encoding="utf-8")
        print(f"Nettisivu: {p.resolve()}")
        if not a.no_open:
            webbrowser.open(p.resolve().as_uri())


if __name__ == "__main__":
    main()
