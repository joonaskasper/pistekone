"""
Omistusprosenttien ennuste: kuinka suuri osa kentästä valitsee kunkin pelaajan (0,23 € ja 5,75 € kisat).

Opetusdata: aiempien iltojen omistuslistat (omistus\\-kansio -> tracking\\ownership.csv) yhdistettynä saman illan
mallin ennusteisiin (tracking\\expected_<pvm>.csv). Malli: log(omistus) ~ hinta, xPTS, xPTS/hinta ja niiden
järjestys pelipaikan sisällä illan pelaajista, pelipaikka ja pelaajamäärä (ridge-regressio). Ennuste skaalataan
niin, että pelipaikkojen omistukset ovat yhteensä kuten oikeissa kisoissa (MV 100 %, P noin 225 % jne.).
Kun xPTS-iltoja on alle MIN_X_NIGHTS, käytetään pelkkää hintaa (kaikki illat).

Ennuste EI vaikuta kokoonpanoihin. Se tallennetaan (output_daily\\omistusennuste.csv, tracking\\ownpred_<pvm>.csv),
näytetään Pistekone-sivulla, ja seuranta vertaa sitä toteutuneeseen, kun illan omistuslista on tallennettu.

Käyttö: python ownpred.py            (ennuste output_daily:n illalle; run_dfs.bat ajaa tämän)
        python ownpred.py --check    (osuvuus: toteutuneet ennusteet + takautuva testi aiemmista illoista)
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.join(HERE, "tracking")
CONTESTS = (0.23, 5.75)
MIN_X_NIGHTS = 4
RIDGE = 1.0
GRP = {"goalkeeper": "G", "defender": "D", "center": "C", "winger": "W"}


def _strip_initial(name):
    """"J. Hughes" -> "Hughes" (yhden kirjaimen etutunniste, kun etunimeä ei ole vieressä)."""
    m = re.match(r"^\s*([^\W\d_])\.\s*(\S.*)$", str(name or ""))
    return m.group(2) if m else str(name or "")


def _clean_full_name(s):
    """Poistaa Pafin omistuslistojen toistetun etukirjaimen koko nimestä ("Jack J. Hughes" -> "Jack Hughes",
    "Marcus M.Foligno" -> "Marcus Foligno", "Albert Al.Johansson" -> "Albert Johansson"), mutta jättää oikeat
    sukunimet ("Jack St. Ivany") ja nimikirjainetunimet ("J.T. Miller") ennalleen."""
    s = str(s or "").strip()
    m = re.match(r"^([^\W\d_]{2,})\s+([^\W\d_]{1,3})\.\s*(\S.*)$", s)
    if m and m.group(1).lower().startswith(m.group(2).lower()):
        return f"{m.group(1)} {m.group(3)}"
    return s


def _norm(s):
    import model as M
    return M.norm_name(_clean_full_name(s))


def _canon_team(t):
    import sources as SRC
    return SRC.team_code_any(t) or str(t or "").strip().upper()


def _tag(date, slate):
    return f"{date}_{slate}" if slate else str(date)


# ---------------------------------------------------------------------------
# Opetusdata
# ---------------------------------------------------------------------------
def _expected():
    """Mallin ennusteet aiemmilta illoilta: date, slate, nn, tm, e_pts."""
    rows = []
    for f in sorted(glob.glob(os.path.join(TRACK, "expected_*.csv"))):
        b = os.path.basename(f)[len("expected_"):-4]
        d, _, s = b.partition("_")
        try:
            e = pd.read_csv(f, encoding="utf-8-sig")
        except Exception:                                        # noqa: BLE001
            continue
        if "round" in e:
            e = e[e["round"] == e["round"].min()]
        if not {"Name", "Club", "e_pts"} <= set(e.columns):
            continue
        fn = e.get("FName", pd.Series("", index=e.index)).fillna("")
        nm = np.where(fn.str.strip() != "", e["Name"].fillna(""), e["Name"].fillna("").map(_strip_initial))
        e = e.assign(nn=(fn + " " + pd.Series(nm, index=e.index)).map(_norm),
                     tm=e["Club"].map(_canon_team), date=d, slate=s)
        rows.append(e[["date", "slate", "nn", "tm", "e_pts"]])
    if not rows:
        return pd.DataFrame(columns=["date", "slate", "nn", "tm", "e_pts"])
    return pd.concat(rows, ignore_index=True).drop_duplicates(["date", "slate", "nn", "tm"])


def training_data():
    """Omistuslistat (kisoittain) + mallin xPTS samalta illalta ja erältä, jos on."""
    p = os.path.join(TRACK, "ownership.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    O = pd.read_csv(p, encoding="utf-8-sig", dtype={"date": str})
    O["slate"] = O["slate"].fillna("").astype(str)
    O["own"] = pd.to_numeric(O["own"], errors="coerce").fillna(0.0)
    O["nn"] = O["name"].map(_norm)
    O["tm"] = O["team"].map(_canon_team)
    X = _expected()
    O = O.merge(X[["date", "slate", "nn", "tm", "e_pts"]], on=["date", "slate", "nn", "tm"], how="left")
    miss = O["e_pts"].isna()
    if miss.any() and len(X):
        # yhden erän päivinä toisesta voi puuttua erämerkintä (ilta/yo vs "")
        Xd = X.drop_duplicates(["date", "nn", "tm"])[["date", "nn", "tm", "e_pts"]].rename(columns={"e_pts": "_e2"})
        O = O.merge(Xd, on=["date", "nn", "tm"], how="left")
        O["e_pts"] = O["e_pts"].fillna(O["_e2"])
        O = O.drop(columns=["_e2"])
    O = O.drop(columns=["tm"])
    O["key"] = O["date"] + "|" + O["slate"] + "|" + O["contest"].round(2).astype(str)
    O["size"] = (O.groupby("key")["own"].transform("sum") / 100).round().astype(int)
    O["x_cov"] = O.groupby("key")["e_pts"].transform(lambda s: s.notna().mean())
    return O


# ---------------------------------------------------------------------------
# Malli
# ---------------------------------------------------------------------------
def _features(d, use_x):
    """d: yhden tai useamman illan pelaajat (sarakkeet key, pos, price, e_pts)."""
    g = d.groupby(["key", "pos"])
    n = d.groupby("key")["pos"].transform("size")
    pr = g["price"].rank(pct=True)
    cols = [np.ones(len(d)), d["price"], np.log(n), pr, pr ** 4]
    cols += [(d["pos"] == p).astype(float) for p in ("goalkeeper", "defender", "center")]
    if use_x:
        x = d["e_pts"].fillna(0.0).clip(lower=0)
        xr = d.assign(_x=x).groupby(["key", "pos"])["_x"].rank(pct=True)
        v = x / d["price"].clip(lower=1)
        vr = d.assign(_v=v).groupby(["key", "pos"])["_v"].rank(pct=True)
        cols += [x, xr, xr ** 4, v, vr ** 4]
    return np.column_stack(cols).astype(float)


def _ridge(F, y, lam=RIDGE):
    mu, sd = F[:, 1:].mean(0), F[:, 1:].std(0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([F[:, 0], (F[:, 1:] - mu) / sd])
    A = Z.T @ Z + lam * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
    b = np.linalg.solve(A, Z.T @ y)
    return {"b": b, "mu": mu, "sd": sd}


def _apply(m, F):
    Z = np.column_stack([F[:, 0], (F[:, 1:] - m["mu"]) / m["sd"]])
    return np.clip(np.exp(Z @ m["b"]) - 0.5, 0.0, None)


def _totals(D, size):
    """Pelipaikkojen omistukset yhteensä saman kokoonpanokoon kisoissa (keskiarvo)."""
    x = D[D["size"] == size]
    if x.empty:
        return {"G": 100.0, "D": 225.0, "C": 235.0, "W": 340.0} if size == 9 else None
    t = x.groupby(["key", x["pos"].map(GRP)])["own"].sum().unstack().mean()
    return {k: float(t.get(k, 0.0)) for k in "GDCW"}


def _scale(pred, pos, totals):
    out = pred.copy()
    if not totals:
        return out
    grp = pos.map(GRP).to_numpy()
    for k, tot in totals.items():
        m = grp == k
        s = out[m].sum()
        if s > 0:
            out[m] *= tot / s
    return out


def fit(D, contest, exclude_key=None):
    """Malli yhdelle kisalle. Palauttaa (malli, use_x, opetusiltojen määrä) tai None."""
    d = D[D["contest"].round(2) == round(contest, 2)]
    if exclude_key is not None:
        d = d[~d["key"].str.startswith(exclude_key)]
    dx = d[d["x_cov"] >= 0.5]
    use_x = dx["key"].nunique() >= MIN_X_NIGHTS
    t = dx if use_x else d
    if t.empty:
        return None
    return _ridge(_features(t, use_x), np.log(t["own"].to_numpy() + 0.5)), use_x, int(t["key"].nunique())


def predict(players, D=None, size=9):
    """players: illan pelaajat (Name, FName, Club, Position, Price, e_pts). Palauttaa kopion, jossa own_023 ja
    own_575 (ennustettu omistus %), sekä tiedon mallista."""
    D = training_data() if D is None else D
    P = players.copy()
    P["key"] = "tanaan"
    P["pos"] = P["Position"]
    P["price"] = pd.to_numeric(P["Price"], errors="coerce").fillna(0.0)
    P["e_pts"] = pd.to_numeric(P["e_pts"], errors="coerce")
    info = {}
    for c in CONTESTS:
        col = f"own_{int(round(c * 100)):03d}"
        r = fit(D, c) if len(D) else None
        if r is None:
            P[col] = np.nan
            continue
        m, use_x, n = r
        pred = _apply(m, _features(P, use_x))
        P[col] = np.round(_scale(pred, P["pos"], _totals(D[D["contest"].round(2) == round(c, 2)], size)), 2)
        info[c] = {"nights": n, "xpts": use_x}
    return P.drop(columns=["key", "pos", "price"]), info


# ---------------------------------------------------------------------------
# Osuvuus
# ---------------------------------------------------------------------------
def _metrics(own, pred, names):
    own, pred = np.asarray(own, float), np.asarray(pred, float)
    fav = own >= 10
    top = set(pd.Series(names).iloc[np.argsort(-own)[:5]])
    ptop = set(pd.Series(names).iloc[np.argsort(-pred)[:10]])
    return {"corr": round(float(np.corrcoef(own, pred)[0, 1]), 3) if len(own) > 2 else None,
            "mae_fav": round(float(np.abs(own - pred)[fav].mean()), 2) if fav.any() else None,
            "top5": round(len(top & ptop) / 5, 2), "n": int(len(own))}


def evaluate():
    """Tallennetut ennusteet (tracking\\ownpred_*.csv) vs. toteutunut omistus: lista iltoja ja kisoja."""
    D = training_data()
    out = []
    if D.empty:
        return out
    for f in sorted(glob.glob(os.path.join(TRACK, "ownpred_*.csv"))):
        b = os.path.basename(f)[len("ownpred_"):-4]
        d, _, s = b.partition("_")
        p = pd.read_csv(f, encoding="utf-8-sig")
        pfn = p["FName"].fillna("")
        pnm = np.where(pfn.str.strip() != "", p["Name"].fillna(""), p["Name"].fillna("").map(_strip_initial))
        p["nn"] = (pfn + " " + pd.Series(pnm, index=p.index)).map(_norm)
        p["tm"] = p["Club"].map(_canon_team)
        for c in CONTESTS:
            col = f"own_{int(round(c * 100)):03d}"
            a = D[(D["date"] == d) & (D["contest"].round(2) == round(c, 2))].copy()
            if s and (a["slate"] == s).any():
                a = a[a["slate"] == s]
            if a.empty or col not in p:
                continue
            a["tm"] = a["team"].map(_canon_team)
            m = a.merge(p[["nn", "tm", col]], on=["nn", "tm"], how="inner")
            if len(m) < 10:
                continue
            out.append({"date": d, "slate": s, "contest": c, **_metrics(m["own"], m[col].fillna(0), m["name"])})
    return out


def backtest():
    """Takautuva testi: jokainen ilta ennustetaan muiden iltojen datalla (vain illat, joilta on xPTS)."""
    D = training_data()
    out = []
    if D.empty:
        return out
    for key in sorted(D["key"].unique()):
        x = D[D["key"] == key]
        c = float(x["contest"].iloc[0])
        if x["x_cov"].iloc[0] < 0.5:
            continue
        date_slate = "|".join(key.split("|")[:2]) + "|"
        r = fit(D, c, exclude_key=date_slate)
        if r is None:
            continue
        m, use_x, n = r
        pred = _scale(_apply(m, _features(x, use_x)), x["pos"], _totals(D[D["contest"].round(2) == round(c, 2)],
                                                                         int(x["size"].iloc[0])))
        d, s, _ = key.split("|")
        out.append({"date": d, "slate": s, "contest": c, "train": n, "xpts": use_x,
                    **_metrics(x["own"], pred, x["name"])})
    return out


# ---------------------------------------------------------------------------
# Varjovertailu: ennustaako Pafin hinta pisteitä xPTS:n lisäksi?
# ---------------------------------------------------------------------------
def price_check():
    """Pafin toteutuneet pisteet (omistuslistan tulos) vs. mallin xPTS, Pafin hinta ja niiden yhdistelmä.
    Jokainen ilta ennustetaan muiden iltojen datalla (lineaarinen sovitus), ja mitataan selitysaste
    (1 - virheiden neliösumma / pisteiden vaihtelu illan sisällä). Ei vaikuta malliin.
    Palauttaa {"nights": [...], "pooled": {...}, "coef": [...]} tai None."""
    D = training_data()
    if D.empty:
        return None
    D = D[(D["contest"] == D.groupby(["date", "slate"])["contest"].transform("min")) & (D["x_cov"] >= 0.5)]
    D = D[pd.to_numeric(D["result"], errors="coerce").notna() & D["e_pts"].notna()].copy()
    D["res"] = pd.to_numeric(D["result"], errors="coerce")
    D["nk"] = D["date"] + "|" + D["slate"]
    nights = sorted(D["nk"].unique())
    if len(nights) < 3:
        return None
    sets = {"x": ["e_pts"], "p": ["price"], "xp": ["e_pts", "price"]}
    y = D["res"].to_numpy(float)
    out, tot = [], {k: [0.0, 0.0] for k in sets}
    for nk in nights:
        te = (D["nk"] == nk).to_numpy()
        tr = ~te
        sst = float(((y[te] - y[te].mean()) ** 2).sum())
        row = {"date": nk.split("|")[0], "slate": nk.split("|")[1], "n": int(te.sum())}
        for k, cols in sets.items():
            X = np.column_stack([np.ones(len(D))] + [D[c].to_numpy(float) for c in cols])
            b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            sse = float(((y[te] - X[te] @ b) ** 2).sum())
            row[f"r2_{k}"] = round(1 - sse / sst, 3) if sst > 0 else None
            tot[k][0] += sse
            tot[k][1] += sst
        row["corr_x"] = round(float(np.corrcoef(y[te], D.loc[te, "e_pts"])[0, 1]), 3)
        row["corr_p"] = round(float(np.corrcoef(y[te], D.loc[te, "price"])[0, 1]), 3)
        out.append(row)
    pooled = {f"r2_{k}": round(1 - a / b, 3) for k, (a, b) in tot.items() if b > 0}
    X = np.column_stack([np.ones(len(D)), D["e_pts"], D["price"]])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"nights": out, "pooled": pooled, "n": int(len(D)),
            "coef": {"vakio": round(float(coef[0]), 3), "xpts": round(float(coef[1]), 3), "hinta": round(float(coef[2]), 3)}}


# ---------------------------------------------------------------------------
# Ajo
# ---------------------------------------------------------------------------
def run(out_dir, log=print):
    rp = os.path.join(out_dir, "expected_points_rounds.csv")
    if not os.path.exists(rp):
        log("  Omistusennuste: expected_points_rounds.csv puuttuu")
        return None
    r = pd.read_csv(rp, encoding="utf-8-sig")
    r = r[r["round"] == r["round"].min()].copy()
    pg = os.path.join(out_dir, "expected_points_per_game.csv")
    date = str(r["first_date"].iloc[0]) if "first_date" in r and len(r) else None
    slate = ""
    if os.path.exists(pg):
        g = pd.read_csv(pg, encoding="utf-8-sig", usecols=lambda c: c in ("date", "slate"))
        if len(g) and (date is None or str(g["date"].iloc[0]) == date):
            date = str(g["date"].iloc[0])
            if "slate" in g and pd.notna(g["slate"].iloc[0]):
                slate = str(g["slate"].iloc[0])
    import levels as LV
    size = LV.size_of()
    P, info = predict(r[["PlayerID", "FName", "Name", "Club", "Position", "Price", "e_pts"]], size=size)
    if not info:
        log("  Omistusennuste: ei vielä opetusdataa (tallenna omistuslistoja omistus\\-kansioon)")
        return None
    P.to_csv(os.path.join(out_dir, "omistusennuste.csv"), index=False, encoding="utf-8-sig")
    js = {"kind": "ownpred", "date": date, "slate": slate,
          "pred": {str(int(p)): [None if pd.isna(a) else float(a), None if pd.isna(b) else float(b)]
                   for p, a, b in zip(P["PlayerID"], P["own_023"], P["own_575"])}}
    with open(os.path.join(out_dir, "omistusennuste.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, separators=(",", ":"))
    try:
        import sources as SRC
        if date and date >= SRC.nhl_today().isoformat():
            os.makedirs(TRACK, exist_ok=True)
            P.to_csv(os.path.join(TRACK, f"ownpred_{_tag(date, slate)}.csv"), index=False, encoding="utf-8-sig")
    except Exception as e:                                       # noqa: BLE001
        log(f"  (omistusennustetta ei tallennettu seurantaan: {e})")
    i = info.get(0.23) or next(iter(info.values()))
    top = P.sort_values("own_023", ascending=False).head(6)
    log(f"  Omistusennuste ({i['nights']} illan omistuslistoista{', mukana xPTS' if i['xpts'] else ', vain hinta'}): "
        + ", ".join(f"{r.Name} {r.own_023:.0f} %" for r in top.itertuples()))
    return P


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Omistusprosenttien ennuste")
    ap.add_argument("--dir", default=os.path.join(HERE, "output_daily"))
    ap.add_argument("--check", action="store_true", help="Näytä ennusteen osuvuus")
    a = ap.parse_args(argv)
    if not a.check:
        run(a.dir)
        return
    ev = evaluate()
    if ev:
        print("Toteutuneet ennusteet (ennuste tehty ennen kisaa):")
        print(pd.DataFrame(ev).to_string(index=False))
    bt = backtest()
    if bt:
        b = pd.DataFrame(bt)
        print("\nTakautuva testi (ilta ennustettu muiden iltojen datalla):")
        print(b.to_string(index=False))
        print(f"\nKeskimäärin: korrelaatio {b['corr'].mean():.2f}, suosikkien (omistus 10 %+) virhe "
              f"{b['mae_fav'].mean():.1f} %-yks., illan 5 suosituimmasta ennusteen top 10:ssä {b['top5'].mean():.0%}")
    pc = price_check()
    if pc:
        print("\nPisteiden ennustaminen (Pafin tulokset): selitysaste, kun ilta ennustetaan muiden iltojen datalla")
        print(pd.DataFrame(pc["nights"]).to_string(index=False))
        p = pc["pooled"]
        print(f"Yhteensä ({pc['n']} pelaajailtaa): xPTS {p['r2_x']:.3f}, hinta {p['r2_p']:.3f}, yhdessä {p['r2_xp']:.3f}. "
              f"Painot: xPTS {pc['coef']['xpts']}, hinta {pc['coef']['hinta']}")


if __name__ == "__main__":
    main()
