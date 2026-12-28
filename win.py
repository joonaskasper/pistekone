"""
Voittoa tavoitteleva kokoonpano: ei suurin odotusarvo, vaan suurin todennäköisyys yltää kisan voittajan tasolle.

1. Ilta simuloidaan (sim.py, oletus 10 000 kertaa).
2. Voittajan taso arvioidaan seurannan datasta: voittajan pisteet / mallin parhaan kokoonpanon odotus aiempina
   iltoina (tracking/cutlines.csv + lineups.csv), oletuksena 1,59 (29.10.: 182,2 / 114,3). Taso skaalataan
   simulaatioittain illan kokonaispisteillä: kun ilta on maalirikas, myös voittaja tekee enemmän.
3. Ehdokaskokoonpanot: optimoija ajetaan monta kertaa arvoilla "odotus + osa yhden simuloidun illan poikkeamasta",
   jolloin syntyy kokoonpanoja, jotka onnistuvat yhdessä (saman ketjun pelaajat, maalivahti + oman joukkueen
   hyökkääjät). Lisäksi pelkän odotuksen paras kokoonpano.
4. Jokainen ehdokas arvioidaan kaikissa simulaatioissa; paras = useimmin voittajan tasolle. Lopuksi
   yksittäisillä vaihdoilla parannus, jos löytyy.

Kisakohtaiset kokoonpanot (plan):
  0,23 €: kolme kokoonpanoa (config.WIN_ENTRIES), jotka yhdessä yltävät voittajan tasolle mahdollisimman usein
  5,75 €: kaksi palkkarajaan tähtäävää kokoonpanoa (config.B_CASH_ENTRIES; kumpikin ylittää rajan mahdollisimman
          usein, mutta ne jakavat enintään 6 pelaajaa, config.B_CASH_MAX_SHARED) ja yksi voittajan tasolle
          (config.B_WIN_ENTRIES; valitaan niin, että vähintään yksi 5,75 €:n kokoonpano yltää tasolle useimmin,
          painottaen samalla vähemmän omistettuja pinoja kenttää vastaan, config.B_WIN_OWN_WEIGHT)
          Palkat 2 ja voitto eivät käytä aiempien 5,75 €:n kokoonpanojen maalivahteja (config.B_DIVERSIFY_GOALIE, oletus päällä).

Käyttö: python win.py [--budget 107] [--max-per-team 4] [--entries 3] [--b-cash 2] [--b-win 1] [--n 10000]
run_dfs.bat ajaa tämän optimoinnin jälkeen.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import config as C
import optimize as OPT
import sim as SIM

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.join(HERE, "tracking")
DEFAULT_RATIO = {"win": 1.59, "cash": 1.21}       # 29.10. 0,23 €: voittaja 182,2 / palkkaraja 138,5 / malli 114,3
DEFAULT_RATIOS = {0.23: DEFAULT_RATIO, 5.75: {"win": 1.45, "cash": 1.16}}   # 5,75 €: 30.-31.10. palkkaraja 1,20 / 1,13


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


def ratios(contest=0.23, log=print):
    """Voittajan ja palkkarajan suhde mallin parhaan kokoonpanon odotukseen aiemmista illoista (mediaani)."""
    cp, lp = os.path.join(TRACK, "cutlines.csv"), os.path.join(TRACK, "lineups.csv")
    out = dict(DEFAULT_RATIOS.get(round(float(contest), 2), DEFAULT_RATIO))
    n = 0
    if os.path.exists(cp) and os.path.exists(lp):
        import track as T                                   # sietävä lukija: käsin syötetyt virheet eivät kaada ajoa
        c = T.read_cutlines(cp, quiet=True)[0]
        L = pd.read_csv(lp, encoding="utf-8-sig")
        c = c[c["contest"].astype(float).round(2) == round(float(contest), 2)]
        for d in (c, L):
            d["slate"] = d["slate"].fillna("").astype(str) if "slate" in d else ""
            d["date"] = d["date"].astype(str)
        m = c.merge(L[["date", "slate", "expected"]], on=["date", "slate"], how="inner")
        m = m[m["expected"] > 0]
        n = len(m)
        if n:
            if m["winner"].notna().any():
                out["win"] = float((m["winner"] / m["expected"]).dropna().median())
            out["cash"] = float((m["cutline"] / m["expected"]).median())
    log(f"  Voittajan taso: {out['win']:.2f} x mallin paras odotus, palkkaraja {out['cash']:.2f} x "
        + (f"({n} aiemmasta illasta)" if n else "(oletus; tarkentuu, kun palkkarajoja ja kokoonpanoja kertyy)"))
    return out


def _pool(df, pts, rules, per_pos=40):
    """Ehdokkaat: jokaiselta pelipaikalta paras odotus ja paras katto (90. persentiili); maalivahdeista
    vaihtosäännöllä vain joukkueen edustaja (muut samanarvoisia mutta eivät halvempia)."""
    mean, p90 = pts.mean(0), np.percentile(pts, 90, axis=0)
    keep = set()
    for pos in ("goalkeeper", "defender", "center", "winger"):
        ix = np.flatnonzero((df["Position"] == pos).to_numpy() & (mean > 0.05))
        if pos == "goalkeeper" and "g_pick" in df:
            ix = ix[df["g_pick"].to_numpy()[ix] == 1]
        keep |= set(ix[np.argsort(-mean[ix])][:per_pos]) | set(ix[np.argsort(-p90[ix])][:per_pos])
    return np.array(sorted(keep))


def _opt(df, rules):
    """Mallin paras odotus (sama kuin optimize.py): indeksit ja odotus."""
    xp = pd.to_numeric(df["e_pts"], errors="coerce").fillna(0.0).to_numpy(float)   # mallin odotus (kuten optimoinnissa)
    sols = OPT.solve(df.assign(_i=np.arange(len(df)), v=xp), rules, value="v")
    if not sols:
        return xp, None, 0.0
    ix = sols[0][0]["_i"].to_numpy()
    return xp, ix, float(xp[ix].sum())


def candidates(df, pts, rules, xp, opt_ix, n_cand=150, seed=7, lams=(0.3, 0.5, 0.7, 1.0)):
    """Ehdokaskokoonpanot: optimoija arvoilla odotus + lam x (yksi simuloitu ilta - keskiarvo)."""
    rng = np.random.default_rng(seed)
    pool = np.union1d(_pool(df, pts, rules), opt_ix)
    base = df.iloc[pool].reset_index(drop=True).copy()
    base["_i"] = pool
    mean = pts.mean(0)
    cands = {tuple(sorted(opt_ix))}
    for k in range(n_cand):
        s = rng.integers(len(pts))
        v = xp[pool] + lams[k % len(lams)] * (pts[s, pool] - mean[pool])
        r = OPT.solve(base.assign(v=v), rules, value="v")
        if r:
            cands.add(tuple(sorted(r[0][0]["_i"].to_numpy())))
    return [np.array(c) for c in cands], pool


def _night_mask(df):
    """Sarakkeet illan kokonaispisteisiin: vaihtosäännöllä vain joukkueen edustajamaalivahti (g_pick == 1),
    jottei 2-3 listattua maalivahtia moninkertaista maalivahtipisteitä."""
    if df is not None and "g_pick" in df and "Position" in df:
        return ((df["Position"] != "goalkeeper") | (df["g_pick"] == 1)).to_numpy()
    return None


def _T(level, M, keep=None):
    """Tavoitetaso simulaatioittain: levels.Level (illan katosta) tai luku (skaalataan illan kokonaispisteillä)."""
    return level(M) if callable(level) else _levels(M, level, keep=keep)


def _levels(M, level, keep=None):
    """Tavoitetaso simulaatioittain: taso x illan kokonaispisteet / keskimääräinen ilta."""
    night = (M[:, keep] if keep is not None else M).sum(1)
    return level * night / max(float(night.mean()), 1e-9)


def _shared_ok(c, prev, max_shared):
    return all(len(set(c) & set(p)) <= max_shared for p in prev)


def _own_mult(ix, own_arr, ref_own, own_weight):
    if own_arr is None or own_weight <= 0:
        return 1.0
    return float(np.clip(1.0 + own_weight * (ref_own - float(own_arr[list(ix)].sum())) / 100.0, 0.75, 1.35))


def _eff_hit(hit, cand_hit, mult):
    base = float(hit.mean())
    raw = float((hit | cand_hit).mean())
    return base + (raw - base) * mult


def pick(df, xp, rules, cands, pool, opt_ix, level, pts, pts_check, prev=(), short=10, max_shared=None, extra=(),
         avoid=(), own=None, own_weight=0.0):
    """Kokoonpano, joka nostaa eniten todennäköisyyttä, että VÄHINTÄÄN YKSI kokoonpanoista (prev + uusi) yltää
    tasolle. Ilman prev: suurin todennäköisyys yltää tasolle. Ehdokkaat järjestetään otoksella pts, parhaista
    (short kpl + yksittäiset vaihdot + paras odotus) valitaan erillisellä otoksella pts_check.
    max_shared (palkkarajan kokoonpanot): uusi kokoonpano saa jakaa enintään näin monta pelaajaa kunkin prev-
    kokoonpanon kanssa, ja se valitaan OMAN todennäköisyytensä mukaan (odotettu palkkasijojen määrä pysyy suurena,
    vaihtelua tulee rajoituksesta). Jos sopivaa ei löydy, rajaa löysennetään pelaaja kerrallaan.
    extra: valmiit kokoonpanot (esim. 0,23 €:n kisan), jotka lisätään suoraan valintalistalle.
    avoid: pelaajat (indeksit), joita uusi kokoonpano ei saa sisältää (esim. toisen kokoonpanon maalivahti);
    jos sopivaa ehdokasta ei ole, rajoitus ohitetaan.
    own / own_weight: ennustettu omistus (%) pelaajittain; voittokokoonpanolle (own_weight > 0) lisätään
    suhteellinen erottuvuuskerroin suhteessa kentän mediaaniomistukseen."""
    avoid_seq = [int(i) for i in avoid]
    if avoid_seq:
        avoid_set = set(avoid_seq)
        cf = [c for c in cands if not avoid_set & set(map(int, c))]
        if not cf and len(avoid_seq) > 1:
            avoid_set = {avoid_seq[0]}
            cf = [c for c in cands if not avoid_set & set(map(int, c))]
        if cf:
            cands = cf
            extra = [c for c in extra if not avoid_set & set(map(int, c))]
            pool = np.array([j for j in pool if int(j) not in avoid_set])
            if avoid_set & set(map(int, opt_ix)):
                opt_ix = list(cf[0])
    keep = _night_mask(df)
    T, Tk = _T(level, pts, keep=keep), _T(level, pts_check, keep=keep)
    hitA = np.zeros(len(pts), bool)
    hitB = np.zeros(len(pts_check), bool)
    used = {tuple(sorted(c)) for c in prev}
    ok = [c for c in cands if tuple(sorted(c)) not in used]
    if max_shared is not None and prev:
        ms = max_shared
        while ms < 9 and not [c for c in ok if _shared_ok(c, prev, ms)]:
            ms += 1
        ok = [c for c in ok if _shared_ok(c, prev, ms)]
        allow = (lambda ix: _shared_ok(ix, prev, ms))
    else:
        allow = None
        for c in prev:
            hitA |= pts[:, c].sum(1) >= T
            hitB |= pts_check[:, c].sum(1) >= Tk
    if not ok:
        return None
    own_arr = np.nan_to_num(np.asarray(own, float), nan=0.0) if (own is not None and own_weight > 0) else None
    ref_own = float(np.median([own_arr[list(c)].sum() for c in ok])) if own_arr is not None else 0.0
    g = np.array([_eff_hit(hitA, pts[:, c].sum(1) >= T, _own_mult(c, own_arr, ref_own, own_weight)) for c in ok])
    order = np.argsort(-(g + 1e-6 * np.array([xp[c].sum() for c in ok])))
    shortlist = [ok[i] for i in order[:short]]
    shortlist.append(_hill(df, pts, rules, shortlist[0], pool, T, base_hit=hitA, allow=allow,
                           own_arr=own_arr, ref_own=ref_own, own_weight=own_weight))
    if tuple(sorted(opt_ix)) not in used and (allow is None or allow(opt_ix)):
        shortlist.append(opt_ix)
    for c in extra:
        c = [int(i) for i in c]
        if allow is None or allow(c):
            shortlist.append(c)
    shortlist = [c for c in shortlist if tuple(sorted(c)) not in used]
    pk = [(round(_eff_hit(hitB, pts_check[:, c].sum(1) >= Tk, _own_mult(c, own_arr, ref_own, own_weight)), 6),
           xp[c].sum()) for c in shortlist]
    return shortlist[max(range(len(shortlist)), key=lambda i: pk[i])]


def stats(xp, ix, E, levels, keep=None):
    """Raportointi erillisellä otoksella: odotus, paras 10 %, todennäköisyydet tasoille."""
    sc = E[:, ix].sum(1)
    out = {"ix": np.asarray(ix), "mean": float(xp[ix].sum()), "p90": float(np.percentile(sc, 90))}
    for k, lv in levels.items():
        out[k] = float((sc >= _T(lv, E, keep=keep)).mean())
    return out


def choose(df, pts, rules, ratio, n_cand=150, seed=7, log=print, pts_eval=None, pts_check=None, short=10):
    """Yksi voittoa tavoitteleva kokoonpano (ratio: {"win", "cash"} x mallin paras odotus).
    pts: simulaatiot, joilla ehdokkaat tehdään; pts_check: erilliset, joilla valitaan; pts_eval: kolmannet,
    joilla tulokset raportoidaan. Jos voittokokoonpano ei ole parempi kuin paras odotus, valitaan paras odotus."""
    xp, opt_ix, opt_mean = _opt(df, rules)
    if opt_ix is None:
        return None
    K = pts if pts_check is None else pts_check
    E = pts if pts_eval is None else pts_eval
    keep = _night_mask(df)
    cands, pool = candidates(df, pts, rules, xp, opt_ix, n_cand, seed)
    lv = {"p_win": ratio["win"] * opt_mean, "p_cash": ratio["cash"] * opt_mean}
    best = pick(df, xp, rules, cands, pool, opt_ix, lv["p_win"], pts, K, short=short)
    res = {"voitto": stats(xp, best, E, lv, keep=keep), "odotus": stats(xp, opt_ix, E, lv, keep=keep)}
    res["T"] = float(lv["p_win"])
    res["n_cand"] = len(cands)
    return res


def plan(df, pts, rules, ratio_a, ratio_b, entries=3, n_cand=180, seed=7, pts_eval=None, pts_check=None,
         short=10, contests=(0.23, 5.75), ceil=None, b_cash=1, b_win=0, b_max_shared=None, a_out=True,
         b_first_opt=False, own=None):
    """Kokoonpanot kisoittain.
    0,23 € (iso kenttä, palkinnot kärjessä): `entries` kokoonpanoa, jotka yhdessä yltävät voittajan tasolle
      mahdollisimman usein (toinen ja kolmas valitaan sen mukaan, paljonko ne lisäävät todennäköisyyttä, että
      vähintään yksi osuu: ne onnistuvat eri iltoina kuin ensimmäinen).
    5,75 €: `b_cash` palkkarajaan tähtäävää kokoonpanoa (b, b2, ...: kukin ylittää rajan mahdollisimman usein, mutta
      jakaa enintään `b_max_shared` pelaajaa aiempien kanssa) ja `b_win` voittajan tasolle tähtäävää
      (bw, bw2, ...: nostavat eniten todennäköisyyttä, että vähintään yksi 5,75 €:n kokoonpano yltää voittajan tasolle).
    ceil: {"p_win", "p_cash", "p_cash_b", "p_win_b"} suhteina illan kattoon (levels.py); tasot lasketaan silloin
    jokaisen simuloidun illan katosta. Muuten suhteina mallin parhaaseen odotukseen (ratio_a, ratio_b).
    a_out=False: 0,23 €:n kokoonpanot lasketaan vain 5,75 €:n ehdokkaiksi, eivät tulosteeseen.
    b_first_opt=True: 5,75 €:n ensimmäinen kokoonpano on mallin paras odotus (avain b), sitten palkat (b2, ...) ja
    voitto (bw). Testattu 22.11.2026: sama odotettu tuotto kuin palkat 1 + palkat 2 + voitto, paras odotus aina mukana."""
    xp, opt_ix, opt_mean = _opt(df, rules)
    if opt_ix is None:
        return None
    K = pts if pts_check is None else pts_check
    E = pts if pts_eval is None else pts_eval
    keep = _night_mask(df)
    cands, pool = candidates(df, pts, rules, xp, opt_ix, n_cand, seed, lams=(0.15, 0.3, 0.5, 0.7, 1.0))
    ca, cb = contests
    if ceil:
        import levels as LV
        grp = np.array([LV.pos_group(p) for p in df["Position"]])
        cl = dict(ceil)
        cl.setdefault("p_win_b", cl["p_win"])                          # 5,75 €:n voittajasuhde puuttuu: 0,23 €:n suhde
        lv = {k: LV.Level(ratio=cl[k], groups=grp, rules=rules, keep=keep) for k in ("p_win", "p_cash", "p_cash_b", "p_win_b")}
    else:
        lv = {"p_win": ratio_a["win"] * opt_mean, "p_cash": ratio_a["cash"] * opt_mean, "p_cash_b": ratio_b["cash"] * opt_mean,
              "p_win_b": ratio_b.get("win", ratio_a["win"]) * opt_mean}
    tm = {k: float(_T(v, E, keep=keep).mean()) for k, v in lv.items()} # keskimääräiset tasot raportointiin
    out = {"lineups": [], "n_cand": len(cands), "T": tm["p_win"], "T_cash_a": tm["p_cash"], "T_cash_b": tm["p_cash_b"],
           "T_win_b": tm["p_win_b"], "from_ceiling": bool(ceil)}
    if ceil:
        import levels as LV
        out["ceiling"] = float(LV.ceiling(E, grp, rules).mean())
    chosen = []
    for k in range(max(1, entries)):
        c = pick(df, xp, rules, cands, pool, opt_ix, lv["p_win"], pts, K, prev=chosen, short=short)
        if c is None:
            break
        chosen.append(c)
        st = stats(xp, c, E, lv, keep=keep)
        st.update(key=f"a{k + 1}", contest=ca, target=tm["p_win"], goal="win",
                  label=f"{_eur(ca)} · {k + 1}/{entries}" if entries > 1 else _eur(ca))
        out["lineups"].append(st)
    a_list = out["lineups"]
    Te = _T(lv["p_win"], E, keep=keep)
    hit = np.zeros(len(E), bool)
    for c in chosen:
        hit |= E[:, c].sum(1) >= Te
    out["p_any"] = float(hit.mean())
    # 5,75 €: palkkarajaan tähtäävät, sitten voittoon tähtäävät (vähintään yksi osuu -periaatteella)
    nb = max(1, b_cash) + max(0, b_win)
    chosen_b = []
    a_lus = [list(map(int, L["ix"])) for L in a_list]                  # 0,23 €:n kokoonpanot ehdokkaiksi
    if not a_out:
        out["lineups"] = []
    n_first = 0
    if b_first_opt:                                                    # paras odotus 5,75 €:n ensimmäiseksi
        chosen_b.append(list(map(int, opt_ix)))
        st = stats(xp, chosen_b[0], E, lv, keep=keep)
        st.update(key="b", contest=cb, target=tm["p_cash_b"], goal="cash", label=f"{_eur(cb)} · paras odotus")
        out["lineups"].append(st)
        n_first = 1
    gk = set(np.flatnonzero(df["Position"].to_numpy() == "goalkeeper").tolist())
    div_g = bool(getattr(C, "B_DIVERSIFY_GOALIE", True))

    def _avoid():
        """Palkat 2 ja voitto eivät käytä aiempien 5,75 €:n kokoonpanojen maalivahteja (config.B_DIVERSIFY_GOALIE)."""
        if not div_g or not chosen_b:
            return ()
        return [int(i) for c in chosen_b for i in c if int(i) in gk]
    for k in range(n_first, max(1, b_cash)):
        ms = b_max_shared if b_max_shared is not None else int(getattr(C, "B_CASH_MAX_SHARED", 6))
        c = pick(df, xp, rules, cands, pool, opt_ix, lv["p_cash_b"], pts, K, prev=chosen_b, short=short, max_shared=ms,
                 extra=a_lus, avoid=_avoid())
        if c is None:
            break
        chosen_b.append(c)
        st = stats(xp, c, E, lv, keep=keep)
        lab = _eur(cb) if nb == 1 else f"{_eur(cb)} · palkat" + (f" {k + 1 - n_first}" if b_cash - n_first > 1 else "")
        st.update(key="b" if k == 0 else f"b{k + 1}", contest=cb, target=tm["p_cash_b"], goal="cash", label=lab)
        out["lineups"].append(st)
    own_w = float(getattr(C, "B_WIN_OWN_WEIGHT", 0.12)) if own is not None else 0.0
    for k in range(max(0, b_win)):
        c = pick(df, xp, rules, cands, pool, opt_ix, lv["p_win_b"], pts, K, prev=chosen_b, short=short, extra=a_lus,
                 avoid=_avoid(), own=own, own_weight=own_w)
        if c is None:
            break
        chosen_b.append(c)
        st = stats(xp, c, E, lv, keep=keep)
        st.update(key="bw" if k == 0 else f"bw{k + 1}", contest=cb, target=tm["p_win_b"], goal="win",
                  label=f"{_eur(cb)} · voitto" + (f" {k + 1}" if b_win > 1 else ""))
        out["lineups"].append(st)
    Tc, Tw = _T(lv["p_cash_b"], E, keep=keep), _T(lv["p_win_b"], E, keep=keep)
    hc, hw = np.zeros(len(E), bool), np.zeros(len(E), bool)
    for c in chosen_b:
        sc = E[:, c].sum(1)
        hc |= sc >= Tc
        hw |= sc >= Tw
    out["p_any_cash_b"], out["p_any_win_b"] = float(hc.mean()), float(hw.mean())
    out["odotus"] = stats(xp, opt_ix, E, lv, keep=keep)
    out["voitto"] = out["lineups"][0]
    out["a_out"] = bool(a_out)
    return out


def _is_b(L):
    """5,75 €:n kokoonpano (avain b, b2, bw, ...)."""
    return str(L.get("key", "")).startswith("b")


def _eur(c):
    return f"{float(c):.2f}".replace(".", ",") + " €"


def _hill(df, pts, rules, ix, pool, T, rounds=3, base_hit=None, allow=None, own_arr=None, ref_own=0.0, own_weight=0.0):
    """Yksittäiset vaihdot, jotka nostavat todennäköisyyttä yltää tasolle (base_hit: illat, joina jokin
    aiemmista kokoonpanoista jo yltää; silloin mitataan, että vähintään yksi yltää)."""
    bh = np.zeros(len(pts), bool) if base_hit is None else base_hit
    ix = list(ix)
    cur = pts[:, ix].sum(1)
    best_p = _eff_hit(bh, cur >= T, _own_mult(ix, own_arr, ref_own, own_weight))
    for _ in range(rounds):
        improved = False
        for k in range(len(ix)):
            out = ix[k]
            base = cur - pts[:, out]
            for j in pool:
                if j in ix or df["Position"].iat[j] != df["Position"].iat[out] and not _flex(df, ix, out, j, rules):
                    continue
                cand = ix[:k] + [j] + ix[k + 1:]
                p = _eff_hit(bh, base + pts[:, j] >= T, _own_mult(cand, own_arr, ref_own, own_weight))
                if p <= best_p + 1e-9:
                    continue
                if allow is not None and not allow(cand) or OPT.check_lineup(df.iloc[cand], rules):
                    continue
                ix, cur, best_p, improved = cand, base + pts[:, j], p, True
                break
        if not improved:
            break
    return np.array(ix)


def _flex(df, ix, out, j, rules):
    """Saako pelaajan vaihtaa eri pelipaikan pelaajaan (esim. hyökkääjä -> puolustaja, kun 2-3 P sallittu)."""
    return df["Position"].iat[j] != "goalkeeper" and df["Position"].iat[out] != "goalkeeper"


POSL = {"goalkeeper": "MV", "defender": "P", "center": "KH", "winger": "LH"}
ORDER = {"goalkeeper": 0, "defender": 1, "center": 2, "winger": 3}


def _table(df, ix, opt_set, log):
    t = df.iloc[ix].copy()
    t = t.assign(_o=t["Position"].map(ORDER)).sort_values(["_o", "e_pts"], ascending=[True, False])
    for r in t.itertuples():
        mark = "" if r.Index in opt_set else "  *"
        log(f"  {POSL[r.Position]:2} {r.FName} {r.Name} ({r.Club}) {r.Price:.1f}  xPTS {r.e_pts:.1f}{mark}")
    return t


def report(df, res, rules, log=print):
    """Tulostus. res: plan() (kisakohtaiset kokoonpanot) tai choose() (yksi voittokokoonpano)."""
    o = res["odotus"]
    opt_set = set(o["ix"])
    if "lineups" not in res:
        w = res["voitto"]
        log(f"\nVOITTOA TAVOITTELEVA KOKOONPANO (voittajan taso noin {res['T']:.0f} pistettä, {res['n_cand']} ehdokasta)")
        t = _table(df, w["ix"], opt_set, log)
        log(f"  Hinta {t['Price'].sum():.1f} / {rules['budget']}.  * = ei mallin parhaassa (odotus) kokoonpanossa")
        log("                        odotus   paras 10 %   voittajan tasolle   palkkarajalle")
        for lab, r in (("Voittokokoonpano", w), ("Paras odotus", o)):
            log(f"  {lab:20}  {r['mean']:6.1f}   {r['p90']:8.1f}       {r['p_win'] * 100:5.1f} %           {r['p_cash'] * 100:5.1f} %")
        return t
    first = None
    log(f"\nKOKOONPANOT KISOITTAIN ({res['n_cand']} ehdokasta, ilta simuloitu)")
    a_out = res.get("a_out", True)
    log(("  Tasot: " + (f"0,23 € voittaja noin {res['T']:.0f}, palkkaraja {res['T_cash_a']:.0f}; " if a_out else ""))
        + f"5,75 € voittaja noin {res.get('T_win_b', res['T']):.0f}, palkkaraja {res['T_cash_b']:.0f} pistettä"
        + (f" (keskimäärin; illan katto simulaatioissa keskimäärin {res['ceiling']:.0f})" if res.get("from_ceiling") else ""))
    for L in res["lineups"]:
        goal = "voittajan tasolle" if L["goal"] == "win" else "palkkarajalle"
        is_b = _is_b(L)
        p = L["p_cash_b"] if L["goal"] == "cash" else (L.get("p_win_b", L["p_win"]) if is_b else L["p_win"])
        log(f"\n{L['label']}: tavoite {goal} {L['target']:.0f} ({p * 100:.1f} %), odotus {L['mean']:.1f}")
        t = _table(df, L["ix"], opt_set, log)
        log(f"  Hinta {t['Price'].sum():.1f} / {rules['budget']}")
        first = t if first is None else first
    na = sum(1 for L in res["lineups"] if L["goal"] == "win" and not _is_b(L))
    nb = [L for L in res["lineups"] if _is_b(L)]
    log("\n  * = ei mallin parhaassa (odotus) kokoonpanossa")
    rows = [(L["label"], L) for L in res["lineups"]]
    if not any(L.get("label", "").endswith("paras odotus") for L in res["lineups"]):
        rows.append(("Paras odotus", o))
    if a_out:
        log("                          odotus  paras 10 %  0,23 voittaja  0,23 palkat  5,75 voittaja  5,75 palkat")
    else:
        log("                          odotus  paras 10 %  5,75 voittaja  5,75 palkat")
    for lab, r in rows:
        pwb = r.get("p_win_b")
        pw = f"{'–' if pwb is None else f'{pwb * 100:5.1f} %':>7}"
        if a_out:
            log(f"  {lab:24}  {r['mean']:6.1f}  {r['p90']:8.1f}     {r['p_win'] * 100:5.1f} %      {r['p_cash'] * 100:5.1f} %"
                f"      {pw}      {r['p_cash_b'] * 100:5.1f} %")
        else:
            log(f"  {lab:24}  {r['mean']:6.1f}  {r['p90']:8.1f}     {pw}      {r['p_cash_b'] * 100:5.1f} %")
    if na > 1:
        log(f"  Vähintään yksi 0,23 €:n kokoonpanoista voittajan tasolle: {res['p_any'] * 100:.1f} % "
            f"(paras odotus yksin {o['p_win'] * 100:.1f} %)")
    if len(nb) > 1 and "p_any_cash_b" in res:
        log(f"  5,75 €: vähintään yksi palkoille {res['p_any_cash_b'] * 100:.1f} %, vähintään yksi voittajan tasolle "
            f"{res['p_any_win_b'] * 100:.1f} % (paras odotus yksin {o['p_cash_b'] * 100:.1f} % / {o.get('p_win_b', 0) * 100:.1f} %)")
    return first


def ceiling_ratios(games, log=print):
    """Tasot suhteina illan kattoon kaikista kirjatuista illoista (levels.py); None, jos iltoja on liian vähän
    (silloin käytetään suhdetta mallin parhaaseen odotukseen)."""
    try:
        import levels as LV
        LV.update(log=log)
        log(f"  Tasot illan katosta (paras jälkikäteen mahdollinen kokoonpano ilman budjettia), tänään {games} ottelua:")
        a, b = LV.ratios(0.23, games, log=log), LV.ratios(5.75, games, log=log)
    except Exception as e:                                       # noqa: BLE001
        log(f"  (illan katon tasoja ei saatu: {e}; käytetään suhdetta mallin parhaaseen odotukseen)")
        return None
    if not a or not b or not a.get("win") or not a.get("cash") or not b.get("cash"):
        log(f"  (kattoon perustuvia tasoja ei vielä ole: tarvitaan vähintään {LV.MIN_NIGHTS} iltaa, joilla palkkaraja ja katto)")
        return None
    out = {"p_win": a["win"], "p_cash": a["cash"], "p_cash_b": b["cash"]}
    if b.get("win"):
        out["p_win_b"] = b["win"]
    return out


def _load_own(df, out_dir, size=9):
    """Hakee 5,75 €:n ennustetun omistusprosentin pelaajittain (omistusennuste.csv tai ownpred.predict)."""
    try:
        op_json = os.path.join(out_dir, "omistusennuste.json")
        op_csv = os.path.join(out_dir, "omistusennuste.csv")
        if os.path.exists(op_json) and os.path.exists(op_csv):
            meta = json.load(open(op_json, encoding="utf-8"))
            if str(meta.get("date", "")) == str(df["date"].iloc[0]):
                P = pd.read_csv(op_csv, encoding="utf-8-sig")
                if "PlayerID" in P and "own_575" in P:
                    s = df["PlayerID"].map(P.drop_duplicates("PlayerID").set_index("PlayerID")["own_575"])
                    if s.notna().mean() >= 0.8:
                        return s.fillna(0.0).to_numpy(float)
        import ownpred as OP
        P, info = OP.predict(df[["PlayerID", "FName", "Name", "Club", "Position", "Price", "e_pts"]], size=size)
        if info and "own_575" in P and P["own_575"].notna().any():
            return P["own_575"].fillna(0.0).to_numpy(float)
    except Exception:                                            # noqa: BLE001
        pass
    return None


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Kisakohtaiset kokoonpanot (voitto / palkkaraja)")
    ap.add_argument("--dir", default=os.path.join(HERE, "output_daily"))
    ap.add_argument("--budget", type=float)
    ap.add_argument("--max-per-team", type=int)
    ap.add_argument("--entries", type=int, default=int(getattr(C, "WIN_ENTRIES", 3)),
                    help="Montako kokoonpanoa 0,23 €:n kisaan (oletus 3, config.WIN_ENTRIES)")
    ap.add_argument("--b-cash", type=int, default=int(getattr(C, "B_CASH_ENTRIES", 2)),
                    help="Montako palkkarajaan tähtäävää kokoonpanoa 5,75 €:n kisaan (oletus 2, config.B_CASH_ENTRIES)")
    ap.add_argument("--b-win", type=int, default=int(getattr(C, "B_WIN_ENTRIES", 1)),
                    help="Montako voittoon tähtäävää kokoonpanoa 5,75 €:n kisaan (oletus 1, config.B_WIN_ENTRIES)")
    ap.add_argument("--with-023", action="store_true", default=bool(getattr(C, "DAILY_023", False)),
                    help="Näytä myös 0,23 €:n kokoonpanot (oletus: vain kolme 5,75 €:n kokoonpanoa, config.DAILY_023)")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--candidates", type=int, default=180)
    a = ap.parse_args(argv)
    rules = _rules(a.budget, a.max_per_team)
    pg, gm = SIM.load(a.dir)
    night = SIM.Night(pg, gm, auto_sub=bool(getattr(C, "GOALIE_AUTO_SUB", True)))
    pts = night.run(a.n, seed=1)
    SIM.compare(night, pts)
    size = OPT._size(rules)
    if len(night.games) <= 2 and size == 9:
        print("  HUOM: illassa on vain 2 ottelua. Jos Pafin daily on 6 pelaajan, aja: run_dfs.bat <budjetti> 6p")
    elif size != 9:
        print(f"  {size} pelaajan daily ({_rules_file().rsplit(os.sep, 1)[-1]})")
    ceil = ceiling_ratios(len(night.games))
    if ceil:
        ra = rb = None
    else:
        print("  0,23 €:", end="")
        ra = ratios(0.23)
        print("  5,75 €:", end="")
        rb = ratios(5.75)
    own = _load_own(night.df, a.dir, size=size)
    pts_check = night.run(a.n, seed=2)
    pts_eval = night.run(a.n, seed=3)
    res = plan(night.df, pts, rules, ra, rb, entries=a.entries, n_cand=a.candidates,
               pts_check=pts_check, pts_eval=pts_eval, ceil=ceil,
               b_cash=a.b_cash, b_win=a.b_win, a_out=a.with_023,
               b_first_opt=bool(getattr(C, "B_FIRST_OPT", True)), own=own)
    if res is None:
        print("  Kokoonpanoja ei löytynyt (säännöt / budjetti)")
        return
    u6 = uncapped6(night.df, pts, pts_check=pts_check, pts_eval=pts_eval)
    if u6 is not None:
        res["uncapped6"] = u6
    report(night.df, res, rules)
    if u6 is not None:
        report_uncapped6(night.df, u6)
    cols = [c for c in ("PlayerID", "FName", "Name", "Club", "Position", "Price", "e_pts") if c in night.df]
    rows = []
    for L in res["lineups"]:
        t = night.df.iloc[L["ix"]][cols].copy()
        t.insert(0, "kokoonpano", L["label"])
        rows.append(t)
    if u6 is not None:
        for L in u6["lineups"]:
            t = night.df.iloc[L["ix"]][cols].copy()
            t.insert(0, "kokoonpano", f"2,30 € Uncapped 6p · {L['label']}")
            rows.append(t)
    pd.concat(rows).to_csv(os.path.join(a.dir, "voittokokoonpano.csv"), index=False, encoding="utf-8-sig")
    contest = 0.23 if a.with_023 else 5.75
    write_json(night, res, rules, contest, a.dir)
    _record(night, res, contest)


def _no_goalie_vs_skater(df, ix):
    """Varmistaa, ettei kokoonpanossa ole maalivahtia omia kenttäpelaajia vastaan."""
    sub = df.iloc[list(ix)]
    gs = sub[sub["Position"] == "goalkeeper"]
    if gs.empty:
        return True
    sk = sub[sub["Position"] != "goalkeeper"]
    if sk.empty:
        return True
    team_col = "team" if "team" in df else "Club"
    sk_teams = set(sk[team_col].astype(str))
    opp_col = "opp" if "opp" in df else None
    if opp_col is None:
        return True
    for o in gs[opp_col].astype(str):
        if o in sk_teams:
            return False
    return True


def uncapped6(df, pts, pts_check=None, pts_eval=None, size=6, n_cand=300, seed=17, max_shared=3):
    """2,30 € Uncapped 6p: valitse mitkä tahansa 6 pelaajaa ilman budjetti-, pelipaikka- tai joukkuerajaa.
    Palauttaa kaksi kokoonpanoa:
      1) Paras odotus (6 suurinta e_pts-pelaajaa)
      2) Voittopino (korreloitu kattokokoonpano, joka maksimoi yhteisen todennäköisyyden yltää voittajan tasolle
         ja jakaa enintään max_shared pelaajaa parhaan odotuksen kanssa)."""
    xp = pd.to_numeric(df["e_pts"], errors="coerce").fillna(0.0).to_numpy(float)
    elig_mask = xp > 0.05
    if "Position" in df and "g_pick" in df:
        elig_mask &= ((df["Position"] != "goalkeeper") | (df["g_pick"] == 1)).to_numpy()
    if "Position" in df and "avail" in df:
        elig_mask &= ((df["Position"] == "goalkeeper") | (pd.to_numeric(df["avail"], errors="coerce").fillna(1.0) > 0.05)).to_numpy()
    elig = np.flatnonzero(elig_mask)
    if len(elig) < size:
        return None

    K = pts if pts_check is None else pts_check
    E = pts if pts_eval is None else pts_eval
    keep = _night_mask(df)

    # 1. Paras odotus: 6 parasta e_pts:llä
    opt_ix = elig[np.argsort(-xp[elig])[:size]]
    opt_mean = float(xp[opt_ix].sum())
    t_win = 1.52 * opt_mean
    t_cash = 1.18 * opt_mean

    mean = pts.mean(0)
    p90 = np.percentile(pts, 90, axis=0)
    pool_set = set(map(int, opt_ix))
    pool_set |= set(map(int, elig[np.argsort(-xp[elig])[:36]]))
    pool_set |= set(map(int, elig[np.argsort(-p90[elig])[:36]]))
    pool = np.array(sorted(pool_set))

    # 2. Ehdokkaat: simulointihäiriöt + suorat joukkue- ja ottelupinot
    rng = np.random.default_rng(seed)
    cands = set()
    lams = (0.35, 0.55, 0.75, 1.0)
    for k in range(n_cand):
        s = rng.integers(len(pts))
        v = xp[pool] + lams[k % len(lams)] * (pts[s, pool] - mean[pool])
        top = pool[np.argpartition(-v, size - 1)[:size]]
        cands.add(tuple(sorted(map(int, top))))

    team_col = "team" if "team" in df else "Club"
    by_team = {}
    for i in pool:
        by_team.setdefault(str(df[team_col].iat[i]), []).append(int(i))
    for t, lst in by_team.items():
        lst.sort(key=lambda i: -(xp[i] + 0.15 * p90[i]))
    top_teams = sorted(by_team.keys(), key=lambda t: -sum(xp[i] for i in by_team[t][:4]))[:8]
    for t in top_teams:
        if len(by_team[t]) >= size:
            cands.add(tuple(sorted(by_team[t][:size])))
    for i1, t1 in enumerate(top_teams):
        for t2 in top_teams[i1 + 1:]:
            for a, b in ((3, 3), (4, 2), (2, 4), (5, 1), (1, 5)):
                if len(by_team[t1]) >= a and len(by_team[t2]) >= b:
                    cands.add(tuple(sorted(by_team[t1][:a] + by_team[t2][:b])))
    if "opp" in df:
        by_game = {}
        for i in pool:
            t = str(df[team_col].iat[i])
            o = str(df["opp"].iat[i])
            gk = tuple(sorted((t, o)))
            by_game.setdefault(gk, []).append(int(i))
        for lst in by_game.values():
            if len(lst) >= size:
                lst.sort(key=lambda i: -(xp[i] + 0.15 * p90[i]))
                cands.add(tuple(sorted(lst[:size])))

    opt_set = set(map(int, opt_ix))
    clean = [c for c in cands if c != tuple(sorted(opt_set)) and _no_goalie_vs_skater(df, c)]
    ms = max_shared
    ok = [c for c in clean if len(opt_set & set(c)) <= ms]
    while not ok and ms < size - 1:
        ms += 1
        ok = [c for c in clean if len(opt_set & set(c)) <= ms]
    if not ok:
        ok = [tuple(sorted(map(int, elig[np.argsort(-xp[elig])[1:size + 1]])))]

    T = _T(t_win, pts, keep=keep)
    Tk = _T(t_win, K, keep=keep)
    hitA = pts[:, opt_ix].sum(1) >= T
    hitB = K[:, opt_ix].sum(1) >= Tk

    def _score_cand(c, M, T_, base_hit):
        sc = M[:, list(c)].sum(1)
        ch = sc >= T_
        return (float((base_hit | ch).mean()), float(ch.mean()), float(xp[list(c)].sum()))

    ranked = sorted(ok, key=lambda c: _score_cand(c, pts, T, hitA), reverse=True)
    shortlist = list(ranked[:15])

    # Yksittäisten vaihtojen parannus parhaalle ehdokkaalle (hill climb)
    best_c = list(shortlist[0])
    best_sc = _score_cand(best_c, pts, T, hitA)
    for _ in range(3):
        improved = False
        cur_set = set(best_c)
        for pos_i in range(len(best_c)):
            for cand_p in pool:
                cp = int(cand_p)
                if cp in cur_set:
                    continue
                trial = list(best_c)
                trial[pos_i] = cp
                if len(opt_set & set(trial)) > ms or not _no_goalie_vs_skater(df, trial):
                    continue
                sc = _score_cand(trial, pts, T, hitA)
                if sc[0] > best_sc[0] + 1e-6 or (abs(sc[0] - best_sc[0]) <= 1e-6 and sc[1] > best_sc[1] + 1e-6):
                    best_c, best_sc, improved = trial, sc, True
                    cur_set = set(best_c)
        if not improved:
            break
    shortlist.append(tuple(sorted(best_c)))

    win_ix = np.array(max(shortlist, key=lambda c: _score_cand(c, K, Tk, hitB)), dtype=int)
    lv = {"p_win": t_win, "p_cash": t_cash}
    u_opt = dict(stats(xp, opt_ix, E, lv, keep=keep), key="u1", label="Paras odotus", contest=2.30, goal="opt", target=t_cash)
    u_win = dict(stats(xp, win_ix, E, lv, keep=keep), key="u2", label="Voittopino", contest=2.30, goal="win", target=t_win)
    Te_w = _T(t_win, E, keep=keep)
    Te_c = _T(t_cash, E, keep=keep)
    s_opt, s_win = E[:, opt_ix].sum(1), E[:, win_ix].sum(1)
    return {
        "contest": 2.30,
        "size": size,
        "cash": round(t_cash, 1),
        "win": round(t_win, 1),
        "p_any_cash": float(((s_opt >= Te_c) | (s_win >= Te_c)).mean()),
        "p_any_win": float(((s_opt >= Te_w) | (s_win >= Te_w)).mean()),
        "lineups": [u_opt, u_win],
    }


def report_uncapped6(df, u6, log=print):
    log(f"\n2,30 € UNCAPPED 6P (6 vapaata pelaajaa, rajaton budjetti, ei joukkuerajaa; "
        f"palkkaraja ~{u6['cash']:.0f}, voittaja ~{u6['win']:.0f})")
    for L in u6["lineups"]:
        sub = df.iloc[L["ix"]].sort_values("e_pts", ascending=False)
        names = ", ".join(f"{r.FName} {r.Name} ({r.Club})" for r in sub.itertuples())
        log(f"  {L['label']:<14} odotus {L['mean']:5.1f}  90% {L['p90']:5.1f}  "
            f"palkoille {L['p_cash'] * 100:4.1f}%  voittoon {L['p_win'] * 100:4.1f}%  | {names}")
    log(f"  Yhdessä: vähintään yksi palkoille {u6['p_any_cash'] * 100:.1f} %, voittajan tasolle {u6['p_any_win'] * 100:.1f} %")


def _st(r, ids):
    out = {"mean": round(r["mean"], 2), "p_win": round(r["p_win"], 4), "p_cash": round(r["p_cash"], 4),
           "p90": round(r["p90"], 1), "players": [int(ids[i]) for i in r["ix"]]}
    for k in ("p_cash_b", "p_win_b"):
        if k in r:
            out[k] = round(r[k], 4)
    for k in ("key", "label", "contest", "goal"):
        if k in r:
            out[k] = r[k]
    if "target" in r:
        out["target"] = round(r["target"], 1)
    return out


def write_json(night, res, rules, contest, out_dir):
    """Pistekone-sivulle: output_daily/voitto.json (publish.py liittää sen illan dataan)."""
    import datetime as dt
    ids = night.df["PlayerID"].to_numpy()
    slate = str(night.df["slate"].iloc[0]) if "slate" in night.df and pd.notna(night.df["slate"].iloc[0]) else ""
    out = {"kind": "win", "date": night.date, "slate": slate, "updated": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"),
           "contest": contest, "budget": rules["budget"], "max_per_team": rules.get("max_per_team"),
           "target": round(res["T"] if res.get("a_out", True) else res.get("T_win_b", res["T"]), 1),
           "win": _st(res["voitto"], ids), "opt": _st(res["odotus"], ids)}
    if "lineups" in res:
        out["lineups"] = [_st(L, ids) for L in res["lineups"]]
        if res.get("a_out", True):
            out["p_any"] = round(res["p_any"], 4)
        out["cash_a"], out["cash_b"] = round(res["T_cash_a"], 1), round(res["T_cash_b"], 1)
        if "T_win_b" in res:
            out["win_b"] = round(res["T_win_b"], 1)
        for k in ("p_any_cash_b", "p_any_win_b"):
            if k in res:
                out[k] = round(res[k], 4)
        out["basis"] = "katto" if res.get("from_ceiling") else "odotus"
    if res.get("uncapped6"):
        u6 = res["uncapped6"]
        out["uncapped6"] = {
            "contest": u6["contest"],
            "size": u6["size"],
            "cash": u6["cash"],
            "win": u6["win"],
            "p_any_cash": round(u6["p_any_cash"], 4),
            "p_any_win": round(u6["p_any_win"], 4),
            "lineups": [_st(L, ids) for L in u6["lineups"]],
        }
    with open(os.path.join(out_dir, "voitto.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))


def _record(night, res, contest):
    """Seurantaan: kisakohtaiset kokoonpanot ja niiden arviot (myöhemmin verrataan toteumaan ja palkkarajoihin).
    Sarake key: a1, a2, a3 = 0,23 €:n kokoonpanot; b, b2 = 5,75 €:n palkkarajalle, bw = 5,75 €:n voittoon
    (vanhoissa riveissä tyhjä = a1). p_win / p_cash ovat kokoonpanon oman kisan tasoille."""
    try:
        import sources as SRC
        if night.date < SRC.nhl_today().isoformat():
            return
        slate = str(night.df["slate"].iloc[0]) if "slate" in night.df and pd.notna(night.df["slate"].iloc[0]) else ""
        os.makedirs(TRACK, exist_ok=True)
        p = os.path.join(TRACK, "win_lineups.csv")
        old = pd.read_csv(p, encoding="utf-8-sig") if os.path.exists(p) else pd.DataFrame()
        if len(old):
            osl = old["slate"].fillna("").astype(str) if "slate" in old else ""
            old = old[~((old["date"].astype(str) == night.date) & (osl == slate))]
        o = res["odotus"]
        ids = night.df["PlayerID"].to_numpy()
        lus = res.get("lineups") or [dict(res["voitto"], key="a1", contest=contest, target=res["T"])]
        rows = [{"date": night.date, "slate": slate, "key": L["key"], "contest": L["contest"], "target": round(L["target"], 1),
                 "players": " ".join(str(int(ids[i])) for i in L["ix"]), "expected": round(L["mean"], 2),
                 "p_win": round(L.get("p_win_b", L["p_win"]) if _is_b(L) else L["p_win"], 4),
                 "p_cash": round(L.get("p_cash_b", L["p_cash"]) if _is_b(L) else L["p_cash"], 4),
                 "opt_expected": round(o["mean"], 2), "opt_p_win": round(o["p_win"], 4)} for L in lus]
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(p, index=False, encoding="utf-8-sig")
    except Exception as e:                                   # noqa: BLE001
        print(f"  (kokoonpanoja ei tallennettu seurantaan: {e})")


if __name__ == "__main__":
    main()
