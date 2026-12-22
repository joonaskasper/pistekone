"""
The Athleticin kauden ennusteet (Fantrax-projektiot) mallin pohjaennusteeseen.

Testi (kausi 2026-27, 466 pelaajaa, ennusteet tehty ennen kautta): Athleticin ottelukohtaiset ennusteet
ennustivat kauden ensimmäisiä otteluita paremmin kuin mallin pelkkä historia; paras sekoitus oli noin
80 % Athletic / 20 % malli (fantasypisteet), jääajalle noin 60 / 40. Tulokkailla (alle 20 NHL-ottelua) ei hyötyä.

Toteutus: edellisten kausien tilastoja (maalit, syötöt, laukaukset, blokit) skaalataan pelaajakohtaisesti niin,
että pohjaennuste = paino x Athletic + (1 - paino) x malli. Tilannejako (tasakenttä / ylivoima / alivoima) säilyy,
ja tämän kauden data saa normaalin painonsa, joten Athleticin vaikutus vähenee pelien kertyessä.
Jääajan pohja siirretään samalla tavalla Athleticin suuntaan.

Maalivahdit: vain aloitusosuus (ennustetut ottelut GP) sekoitetaan historiaan; torjuntakykyä ei käytetä, koska
mallin oma arvio ennusti kauden alkua yhtä hyvin tai paremmin.

Tiedosto: athletic_<kausi>.csv (sarakkeet Player, Team, Pos, GP, TOI, G, A, SOG, BLK; luvut ottelua kohden)
tai Athleticin alkuperäinen .xlsx (välilehti "Player Data").
"""
import glob
import os

import numpy as np
import pandas as pd

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = (("G", "g"), ("A", "a"), ("SOG", "sog"), ("BLK", "blk"))


def find_file(season):
    f = getattr(C, "ATHLETIC_FILE", None)
    if f:
        p = f if os.path.isabs(f) else os.path.join(HERE, f)
        return p if os.path.exists(p) else None
    for pat in (f"athletic_{season}.csv", f"athletic_{season}.xlsx"):
        hits = glob.glob(os.path.join(HERE, pat))
        if hits:
            return hits[0]
    return None


def load(path):
    if path.lower().endswith((".xlsx", ".xlsm")):
        raw = pd.read_excel(path, sheet_name="Player Data", header=1)
        raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
        raw = raw.iloc[:, :22]                                   # kenttäpelaajien sarakkeet (maalivahdit oikealla)
    else:
        raw = pd.read_csv(path, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    need = ["Player", "Team", "Pos", "TOI", "G", "A", "SOG", "BLK"]
    miss = [c for c in need if c not in raw.columns]
    if miss:
        raise ValueError(f"Athletic-tiedostosta puuttuu sarakkeita: {', '.join(miss)}")
    d = raw.dropna(subset=["Player"]).copy()
    d = d[d["Pos"].astype(str).str.upper() != "G"]
    for c in need[3:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["TOI", "G", "A", "SOG", "BLK"])
    return d[need].reset_index(drop=True)


def load_goalie_gp(path):
    """Maalivahtien ennustetut ottelut (GP) -> DataFrame(Player, Team, GP)."""
    if path.lower().endswith((".xlsx", ".xlsm")):
        raw = pd.read_excel(path, sheet_name="Player Data", header=1)
        gp_col = "GP.1" if "GP.1" in raw.columns else None
        if gp_col is None:
            return pd.DataFrame(columns=["Player", "Team", "GP"])
        d = raw[raw["Pos"].astype(str).str.upper() == "G"][["Player", "Team", gp_col]].rename(columns={gp_col: "GP"})
    else:
        raw = pd.read_csv(path, encoding="utf-8-sig")
        d = raw[raw["Pos"].astype(str).str.upper() == "G"][["Player", "Team", "GP"]]
    d = d.copy()
    d["GP"] = pd.to_numeric(d["GP"], errors="coerce")
    return d.dropna(subset=["GP"]).reset_index(drop=True)


def blend_goalie_share(G, gp, norm_name, w=None):
    """Historiaan perustuva aloitusosuus (G['share']) osittain Athleticin ennustettujen otteluiden mukaan.
    Testi 2026-27 (32 joukkuetta): paras paino noin 0.4 (epävarma, 90 % väli 0-0.75)."""
    w = float(getattr(C, "ATHLETIC_GOALIE_WEIGHT", 0.4) if w is None else w)
    if w <= 0 or gp is None or not len(gp):
        return G, 0
    names = gp.assign(n=gp["Player"].map(norm_name)).drop_duplicates("n").set_index("n")["GP"]
    G = G.copy()
    full = (G["FName"].fillna("") + " " + G["Name"].fillna("")).map(norm_name)
    G["_agp"] = full.map(names).fillna(0.0)
    tot = G.groupby("team")["_agp"].transform("sum")
    ok = tot > 0
    G.loc[ok, "share"] = (1 - w) * G.loc[ok, "share"] + w * G.loc[ok, "_agp"] / tot[ok]
    n = int((G["_agp"] > 0).sum())
    return G.drop(columns="_agp"), n


def _pregame(prof):
    """Pohjaennuste ottelua kohden (vain edelliset kaudet): maalit, syötöt, laukaukset, blokit, jääaika."""
    out = pd.DataFrame(index=prof.index)
    toi = {s: prof[f"toi_prior_{s}"].fillna(0.0) for s in ("ES", "PP", "SH")}
    out["sog"] = sum(prof[f"sog60_{s}"] * toi[s] / 60 for s in toi)
    out["g"] = sum(prof[f"sog60_{s}"] * prof[f"conv_{s}"] * toi[s] / 60 for s in toi)
    out["a"] = sum(prof[f"a60_{s}"] * toi[s] / 60 for s in toi)
    out["blk"] = sum(prof[f"blk60_{s}"] * toi[s] / 60 for s in toi)
    out["toi"] = sum(toi.values())
    return out


def _match(prof, ath, norm_name):
    """Athletic-rivi jokaiselle profiilin pelaajalle: nimi + hyökkääjä/puolustaja (+ joukkue, jos nimi toistuu)."""
    import sources as SRC
    a = ath.copy()
    a["n"] = a["Player"].map(norm_name)
    a["grp"] = np.where(a["Pos"].astype(str).str.upper().str.contains("D"), "D", "F")
    a["tm"] = a["Team"].map(SRC.team_code_any)
    p = prof[["pid", "name", "team", "pos"]].copy()
    p["n"] = p["name"].map(norm_name)
    p["grp"] = np.where(p["pos"] == "D", "D", "F")
    m = p.merge(a, on=["n", "grp"], how="inner")
    dup = m.duplicated("pid", keep=False)
    if dup.any():                                                # sama nimi kahdesti: joukkue ratkaisee
        m = pd.concat([m[~dup], m[dup & (m["team"] == m["tm"])]])
    m = m[~m.duplicated("n", keep=False) | (m["team"] == m["tm"])]
    return m.drop_duplicates("pid").set_index("pid")


def adjust(frames, current_year, ath, build, norm_name, w=None, w_toi=None, min_gp=None, cap=(0.5, 2.0), log=print):
    """frames: skaters_long-kehykset. build: build_skater_profiles. Palauttaa (uudet kehykset, toi-kertoimet, tiedot)."""
    w = float(getattr(C, "ATHLETIC_WEIGHT", 0.8) if w is None else w)
    w_toi = float(getattr(C, "ATHLETIC_TOI_WEIGHT", 0.6) if w_toi is None else w_toi)
    min_gp = float(getattr(C, "ATHLETIC_MIN_GP", 20) if min_gp is None else min_gp)
    prior = [f for f in frames if len(f) and f["season"].iloc[0] < current_year]
    if not prior or w <= 0 and w_toi <= 0:
        return frames, {}, {"matched": 0}
    prof0, _, _ = build(prior, current_year)
    gp = pd.concat(prior).query("sit == 'ALL'").groupby("pid")["gp"].sum()
    prof0 = prof0[prof0["pid"].map(gp).fillna(0) >= min_gp].reset_index(drop=True)
    m = _match(prof0, ath, norm_name)
    pre = _pregame(prof0.set_index("pid"))
    pre = pre.loc[pre.index.intersection(m.index)]
    target = {k: w * m.loc[pre.index, A] + (1 - w) * pre[k] for A, k in STATS}
    lo, hi = cap
    # jääajan pohja siirtyy Athleticin suuntaan; tahtikertoimet huomioivat sen, jotta ottelukohtainen tavoite toteutuu
    toi_t = w_toi * m.loc[pre.index, "TOI"] + (1 - w_toi) * pre["toi"]
    tm = (toi_t / pre["toi"].where(pre["toi"] > 1e-6)).clip(0.6, 1.6).fillna(1.0)
    mult = {k: (target[k] / (pre[k] * tm).where(pre[k] > 1e-6)).clip(lo, hi).fillna(1.0) for _, k in STATS}

    def apply(mm):
        out = []
        for f in frames:
            if not len(f) or f["season"].iloc[0] >= current_year:
                out.append(f)
                continue
            f = f.copy()
            for col, k in (("g", "g"), ("xg", "g"), ("a", "a"), ("sog", "sog"), ("att", "sog"), ("blk", "blk")):
                if col in f:
                    f[col] = f[col] * f["pid"].map(mm[k]).fillna(1.0)
            out.append(f)
        return out

    # kutistus vertaisryhmään loiventaa skaalausta: yksi korjauskierros, jotta tavoite toteutuu
    adj = apply(mult)
    prof1, _, _ = build([f for f in adj if len(f) and f["season"].iloc[0] < current_year], current_year)
    got = _pregame(prof1.set_index("pid")).reindex(pre.index)
    for _, k in STATS:
        mult[k] = (mult[k] * target[k] / (got[k] * tm).where(got[k] > 1e-6)).clip(lo, hi).fillna(mult[k])
    adj = apply(mult)
    toi_mult = tm.to_dict()
    info = {"matched": int(len(pre)), "file_players": int(len(ath))}
    log(f"  Athletic-ennusteet: {info['matched']} pelaajaa pohjaennusteeseen (paino {w:.0%}, jääaika {w_toi:.0%})")
    return adj, toi_mult, info
