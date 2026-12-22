"""
NHL Fantasy -pisteodottamamalli.

Ajo:  python model.py --players players.csv --start 2026-10-12 --end 2026-10-18
Katso README.md.

Rakenne:
  profiilit (MoneyPuck, usean kauden painotus + regressio) -> roolit (Daily Faceoff)
  -> ottelutaulukko (joukkueluokitukset, kotietu, voittotodennäköisyys)
  -> pelaajakohtaiset odotusarvot (scoring.py) -> kierroskohtaiset summat.
"""
import argparse
import datetime as dt
import os
import difflib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import scoring as SC
import sources as SRC

SITS = ("ES", "PP", "SH")
POS_MAP_MP = {"C": "C", "L": "W", "R": "W", "LW": "W", "RW": "W", "W": "W", "F": "W", "D": "D"}
POS_MAP_CSV = {"center": "C", "winger": "W", "defender": "D", "goalkeeper": "G"}
SIT_MAP = {"all": "ALL", "5on5": "ES", "other": "ES", "5on4": "PP", "4on5": "SH"}

SK_ALIASES = {"pid": ["playerId"], "name": ["name"], "team": ["team"], "pos": ["position"],
              "sit": ["situation"], "gp": ["games_played"], "toi": ["icetime"],
              "sog": ["I_F_shotsOnGoal"], "goals": ["I_F_goals"], "a1": ["I_F_primaryAssists"],
              "a2": ["I_F_secondaryAssists"], "xg": ["I_F_xGoals"], "blk": ["shotsBlockedByPlayer"],
              "onxg": ["OnIce_F_xGoals"], "att": ["I_F_shotAttempts"]}
GL_ALIASES = {"pid": ["playerId"], "name": ["name"], "team": ["team"], "sit": ["situation"],
              "gp": ["games_played"], "sa": ["ongoal"], "ga": ["goals"], "xga": ["xGoals"]}
TM_ALIASES = {"team": ["team"], "sit": ["situation"], "gp": ["games_played"], "xgf": ["xGoalsFor"],
              "xga": ["xGoalsAgainst"], "gf": ["goalsFor"], "ga": ["goalsAgainst"],
              "sogf": ["shotsOnGoalFor"], "soga": ["shotsOnGoalAgainst"],
              "attf": ["shotAttemptsFor"], "atta": ["shotAttemptsAgainst"], "ice": ["iceTime", "icetime"]}


# ===========================================================================
# Apufunktiot
# ===========================================================================
def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _resolve(df, aliases, required, what):
    low = {c.lower(): c for c in df.columns}
    out = {k: next((low[a.lower()] for a in cands if a.lower() in low), None) for k, cands in aliases.items()}
    missing = [k for k in required if out[k] is None]
    if missing:
        need = [aliases[k][0] for k in missing]
        raise ValueError(f"{what}: puuttuvia sarakkeita {need}. Tiedostossa on: {list(df.columns)[:50]}")
    return out


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col else pd.Series(np.nan, index=df.index)


def _weights(idx, w):
    return w[idx] if 0 <= idx < len(w) else 0.0


# ===========================================================================
# Pelaajatiedoston luku (eri fantasy-pelien muodot)
# ===========================================================================
PLAYER_COLS = {
    "PlayerID": ["playerid", "player_id", "id", "pelaajaid"],
    "Name": ["name", "lastname", "last_name", "surname", "sukunimi"],
    "FName": ["fname", "firstname", "first_name", "etunimi"],
    "Full": ["player", "playername", "player_name", "fullname", "full_name", "pelaaja", "nimi"],
    "Club": ["club", "team", "teamabbrev", "team_abbrev", "joukkue", "seura"],
    "Position": ["position", "pos", "positio", "pelipaikka"],
    "Price": ["price", "salary", "cost", "hinta", "palkka"],
    "Lineup": ["lineup", "status", "tila"],
}
POS_NORM = {
    "center": "center", "centre": "center", "c": "center", "keskushyokkaaja": "center", "kh": "center",
    "winger": "winger", "wing": "winger", "w": "winger", "lw": "winger", "rw": "winger", "l": "winger", "r": "winger",
    "laitahyokkaaja": "winger", "lh": "winger", "forward": "winger", "f": "winger", "hyokkaaja": "winger",
    "defender": "defender", "defense": "defender", "defence": "defender", "defenseman": "defender",
    "defenceman": "defender", "d": "defender", "puolustaja": "defender", "p": "defender",
    "goalkeeper": "goalkeeper", "goalie": "goalkeeper", "goaltender": "goalkeeper", "g": "goalkeeper",
    "maalivahti": "goalkeeper", "mv": "goalkeeper"}


def normalize_position(x):
    s = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower().strip()
    s = re.split(r"[/,|\s]+", s)[0] if s else s            # "C/W" -> "c"
    return POS_NORM.get(re.sub(r"[^a-z]", "", s))


def parse_price(x):
    """'7,5' -> 7.5 ; '$5,400' -> 5400 ; '5 400 €' -> 5400 ; 7.5 -> 7.5"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = re.sub(r"[^\d,.\-]", "", str(x))
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        a, b = s.rsplit(",", 1)
        s = a.replace(",", "") + "." + b if len(b) <= 2 else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_players(path):
    """Lukee fantasy-pelaajatiedoston melkein missä muodossa tahansa ja palauttaa (DataFrame, varoitukset).
    Sarakkeet tunnistetaan nimestä (suomi/englanti), erotin (pilkku/puolipiste) arvataan, koko nimi jaetaan
    etu- ja sukunimeen, pelipaikat ja hinnat normalisoidaan, joukkueet muunnetaan NHL-koodeiksi."""
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    low = {re.sub(r"[^a-z_]", "", c.lower()): c for c in df.columns}

    def col(key):
        return next((low[a] for a in PLAYER_COLS[key] if a in low), None)

    warn = []
    out = pd.DataFrame(index=df.index)
    name, fname, full = col("Name"), col("FName"), col("Full")
    if name and fname:
        out["Name"] = df[name].astype(str).str.strip()
        out["FName"] = df[fname].fillna("").astype(str).str.strip()
    elif full or name:
        def split_name(v):
            v = str(v).strip()
            if "," in v:                                          # "McDavid, Connor"
                last, first = v.split(",", 1)
                return first.strip(), last.strip()
            first, _, last = v.partition(" ")                     # "Connor McDavid"
            return first, (last.strip() or first)
        fl = df[full or name].map(split_name)
        out["FName"], out["Name"] = fl.str[0], fl.str[1]
    else:
        raise ValueError(f"Pelaajatiedostosta ei löydy nimeä. Sarakkeet: {list(df.columns)}")
    missing = [k for k in ("Club", "Position", "Price") if col(k) is None]
    if missing:
        raise ValueError(f"Pelaajatiedostosta puuttuu {missing}. Sarakkeet: {list(df.columns)}")
    out["Club"] = df[col("Club")].astype(str).str.strip()
    out["Position"] = df[col("Position")].map(normalize_position)
    out["Price"] = df[col("Price")].map(parse_price)
    pid = col("PlayerID")
    out["PlayerID"] = df[pid] if pid else np.arange(1, len(df) + 1)
    out["Lineup"] = df[col("Lineup")].astype(str) if col("Lineup") else ""
    bad_pos = out["Position"].isna()
    if bad_pos.any():
        warn.append(f"{int(bad_pos.sum())} pelaajan pelipaikkaa ei tunnistettu (esim. {df.loc[bad_pos, col('Position')].astype(str).unique()[:5].tolist()}); ohitetaan.")
    bad_price = out["Price"].isna()
    if bad_price.any():
        warn.append(f"{int(bad_price.sum())} pelaajan hintaa ei tunnistettu; ohitetaan.")
    teams = out["Club"].map(SRC.team_code_any)
    unk = sorted(set(out.loc[~teams.isin(SRC.NHL_CODES), "Club"]))
    if unk:
        warn.append(f"Tuntemattomat joukkueet (pelaajat eivät saa otteluita): {unk[:10]}")
    return out[~bad_pos & ~bad_price].reset_index(drop=True), warn


def apply_config(path):
    """Lataa lisäasetustiedoston (esim. config_daily.py) ja ylikirjoittaa sen ISOILLA KIRJAIMILLA kirjoitetut asetukset.
    Tiedostoon riittää kirjoittaa vain poikkeavat asetukset (esim. SCORING)."""
    import runpy
    vals = runpy.run_path(path)
    keys = [k for k in vals if k.isupper()]
    for k in keys:
        setattr(C, k, vals[k])
    return keys


# ===========================================================================
# Pelaajaprofiilit (MoneyPuck)
# ===========================================================================
def skaters_long(df, year):
    c = _resolve(df, SK_ALIASES, ["pid", "name", "team", "pos", "sit", "gp", "toi", "sog", "goals", "a1", "a2"],
                 f"skaters.csv ({year})")
    d = pd.DataFrame({
        "pid": _num(df, c["pid"]),
        "name": df[c["name"]].astype(str),
        "team": df[c["team"]].astype(str).map(SRC.canon_team),
        "pos": df[c["pos"]].astype(str).str.upper().map(POS_MAP_MP),
        "sit": df[c["sit"]].astype(str).str.lower().map(SIT_MAP),
        "gp": _num(df, c["gp"]),
        "toi": _num(df, c["toi"]) / 60.0,
        "sog": _num(df, c["sog"]),
        "g": _num(df, c["goals"]),
        "a": _num(df, c["a1"]) + _num(df, c["a2"]),
        "xg": _num(df, c["xg"]).fillna(0.0) if c["xg"] else 0.0,
        "blk": _num(df, c["blk"]),
        "onxg": _num(df, c["onxg"]),
        "att": _num(df, c["att"]),
    })
    d = d.dropna(subset=["pid", "sit", "pos"]).copy()
    d["pid"] = d["pid"].astype("int64")
    d["season"] = year
    return d


def _eb_k(X, T, disp, min_t):
    """Empiirinen Bayes -kutistusvakio (minuutteina) Poisson-laskureille: k = disp * m / tau^2."""
    keep = T >= min_t
    X, T = X[keep], T[keep]
    if len(X) < 15 or T.sum() <= 0:
        return None
    m = X.sum() / T.sum()
    if m <= 0:
        return None
    v = (T * (X / T - m) ** 2).sum() / T.sum()
    tau2 = v - disp * len(X) * m / T.sum()
    return float("inf") if tau2 <= 0 else disp * m / tau2


def build_skater_profiles(frames, current_year):
    L = pd.concat(frames, ignore_index=True)
    L["idx"] = current_year - L["season"]
    L["w_r"] = L["idx"].map(lambda i: _weights(i, C.W_RATES))
    prior_w = getattr(C, "W_TOI_PRIOR", None)
    if prior_w is None:                      # vanha asetus: W_TOI[1:] = edellisten kausien painot
        prior_w = C.W_TOI[1:]
    L["w_p"] = L["idx"].map(lambda i: prior_w[i - 1] if 1 <= i <= len(prior_w) else 0.0)
    L = L[(L["w_r"] > 0) | (L["w_p"] > 0) | (L["idx"] == 0)].copy()
    has_blk = bool(L["blk"].notna().any())
    L["blk"] = L["blk"].fillna(0.0)

    act = (L[L["sit"].isin(SITS)]
           .groupby(["pid", "season", "sit"], as_index=False)
           .agg(toi=("toi", "sum"), sog=("sog", "sum"), g=("g", "sum"), a=("a", "sum"), xg=("xg", "sum"),
                blk=("blk", "sum"), onxg=("onxg", lambda x: x.sum(min_count=1)),
                att=("att", lambda x: x.sum(min_count=1)),
                w_r=("w_r", "first"), w_p=("w_p", "first"), pos=("pos", "first")))
    has_env = bool(act["onxg"].notna().any())
    act["mate"] = (act["onxg"] - act["xg"]).clip(lower=0.0).fillna(0.0)   # kentällä syntyvät xG ilman omia laukauksia
    act["toi_m"] = np.where(act["onxg"].notna(), act["toi"], 0.0)
    has_att = bool(act["att"].notna().any())
    act["toi_t"] = np.where(act["att"].notna(), act["toi"], 0.0)            # minuutit, joilta yritykset tiedossa
    act["sog_t"] = np.where(act["att"].notna(), act["sog"], 0.0)
    act["att"] = act["att"].fillna(0.0)
    stats = ["toi", "sog", "g", "a", "xg", "blk", "mate", "toi_m", "att", "toi_t", "sog_t"]
    for s in stats:
        act[f"{s}_r"] = act[s] * act["w_r"]
    act["toi_p"] = act["toi"] * act["w_p"]                                   # edellisten kausien jäähyaika (painotettu)
    act["toi_c"] = np.where(act["season"] == current_year, act["toi"], 0.0)  # nykykauden jäähyaika

    # yksikkövirheiden suojaus: pelaajan mediaanijäähyaika kaikissa tilanteissa yhteensä
    gp_chk = L[L["sit"] == "ALL"].groupby(["pid", "season"])["gp"].max().rename("gp").reset_index()
    chk = act.groupby(["pid", "season"])["toi"].sum().rename("toi_all").reset_index().merge(gp_chk, on=["pid", "season"])
    chk = chk[chk["gp"] > 20]
    if len(chk):
        med = float((chk["toi_all"] / chk["gp"]).median())
        if not 8 <= med <= 25:
            raise ValueError(f"Pelaajien mediaanijäähyaika {med:.1f} min/ottelu on epätodennäköinen: "
                             "tarkista MoneyPuckin 'icetime'-sarakkeen yksikkö (odotettu: sekunteja).")

    meta = (L.sort_values("season").groupby("pid")
            .agg(name=("name", "last"), team=("team", "last"), pos=("pos", "last")).reset_index())

    agg = act.groupby(["pid", "sit"])[[f"{s}_r" for s in stats] + ["toi_p", "toi_c"]].sum().unstack("sit")
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    for col in [f"{s}_r" for s in stats] + ["toi_p", "toi_c"]:
        for sit in SITS:
            if f"{col}_{sit}" not in agg.columns:
                agg[f"{col}_{sit}"] = 0.0
    agg = agg.fillna(0.0).reset_index()

    alls = L[L["sit"] == "ALL"].copy()
    alls["gp_r"] = alls["gp"] * alls["w_r"]
    alls["gp_p"] = alls["gp"] * alls["w_p"]
    gp = alls.groupby("pid")[["gp_r", "gp_p"]].sum()
    gp["gp_cur"] = alls[alls["idx"] == 0].groupby("pid")["gp"].sum()
    gp = gp.fillna(0.0).reset_index()

    prof = meta.merge(agg, on="pid", how="left").merge(gp, on="pid", how="left")

    # --- roolitaso: pelaajan oma jäähyaika/ottelu (tasakenttä, ylivoima) ---
    use_peer = bool(getattr(C, "USE_PEER_PRIORS", True))
    cuts = getattr(C, "TIER_CUTS", {"F": {"ES": (11.5, 13.5, 15.5), "PP": (0.8, 2.0, 3.0)},
                                    "D": {"ES": (16.0, 18.5), "PP": (0.8, 2.0)}})
    wgp = prof["gp_r"].where(prof["gp_r"] > 0)

    def tier(pos, sit, v):
        if not use_peer or pd.isna(v):
            return -1
        return int(np.searchsorted(cuts["D" if pos == "D" else "F"][sit], v, side="right"))

    for sit in ("ES", "PP"):
        pg_ = prof[f"toi_r_{sit}"] / wgp
        prof[f"tier_{sit}"] = [tier(p, sit, v) for p, v in zip(prof["pos"], pg_)]
    prof["tier_SH"] = -1

    # --- priorit: positio (varalla) sekä positio + roolitaso (vertaisryhmä) ---
    act = act.merge(prof[["pid", "tier_ES", "tier_PP"]], on="pid", how="left")
    act["tier"] = np.select([act["sit"] == "ES", act["sit"] == "PP"], [act["tier_ES"], act["tier_PP"]], default=-1)
    sums = [f"{s}_r" for s in stats]

    def prior_row(r):
        return {"sog60": r["sog_r"] / r["toi_r"] * 60 if r["toi_r"] > 0 else 0.0,
                "a60": r["a_r"] / r["toi_r"] * 60 if r["toi_r"] > 0 else 0.0,
                "blk60": r["blk_r"] / r["toi_r"] * 60 if r["toi_r"] > 0 else 0.0,
                "conv": r["g_r"] / r["sog_r"] if r["sog_r"] > 0 else 0.1}

    priors = {}
    for (pos, sit), r in act.groupby(["pos", "sit"])[sums].sum().iterrows():
        priors[(pos, sit)] = prior_row(r)
    if use_peer:
        for (pos, tr, sit), r in act[act["tier"] >= 0].groupby(["pos", "tier", "sit"])[sums].sum().iterrows():
            if r["toi_r"] >= getattr(C, "PEER_MIN_POOL_MIN", 3000):
                priors[(pos, int(tr), sit)] = prior_row(r)
    if not has_blk:
        for key, v in priors.items():
            v["blk60"] = C.DEFAULT_BLK60[key[0]] if key[-1] != "PP" else 0.0

    # --- regression voimakkuus datasta (edellinen kausi, vertaisryhmittäin) ---
    eb = {}
    if getattr(C, "EB_SHRINK", False):
        prev = act[act["season"] == current_year - 1]
        disp = float(getattr(C, "EB_DISPERSION", 1.15))
        min_t = {"ES": 200.0, "PP": 30.0, "SH": 30.0}
        for stat, key in (("sog", "sog"), ("a", "assist"), ("blk", "block")):
            for sit in SITS:
                base = C.SHRINK_MIN[key][sit]
                d_sit = prev[prev["sit"] == sit]
                for (pos, tr), d in d_sit.groupby(["pos", "tier"]):
                    kk = _eb_k(d[stat], d["toi"], disp, min_t[sit])
                    if kk is not None:
                        eb[(stat, sit, pos, int(tr))] = float(np.clip(kk, 0.25 * base, 4 * base))
                for pos, d in d_sit.groupby("pos"):
                    kk = _eb_k(d[stat], d["toi"], disp, min_t[sit])
                    if kk is not None:
                        eb[(stat, sit, pos, None)] = float(np.clip(kk, 0.25 * base, 4 * base))

    def kser(stat, sit, key):
        base = C.SHRINK_MIN[key][sit]
        return pd.Series([eb.get((stat, sit, p, int(t)), eb.get((stat, sit, p, None), base))
                          if (p, int(t), sit) in priors else eb.get((stat, sit, p, None), base)
                          for p, t in zip(prof["pos"], prof[f"tier_{sit}"])], index=prof.index)

    def pri(sit, field):
        return pd.Series([priors.get((p, int(t), sit), priors.get((p, sit), {})).get(field, np.nan)
                          for p, t in zip(prof["pos"], prof[f"tier_{sit}"])], index=prof.index)

    for sit in SITS:
        for stat, key, fld in (("sog", "sog", "sog60"), ("a", "assist", "a60"), ("blk", "block", "blk60")):
            k = kser(stat, sit, key)
            pm = pri(sit, fld) / 60.0
            prof[f"{fld}_{sit}"] = ((prof[f"{stat}_r_{sit}"].fillna(0.0) + pm * k)
                                    / (prof[f"toi_r_{sit}"].fillna(0.0) + k) * 60.0)
        if not has_blk:
            prof[f"blk60_{sit}"] = pri(sit, "blk60")
        # laukausyritykset: vakiintuvat nopeammin kuin laukaukset -> laukaukset = yritykset/60 x osuus maalia kohti
        att_cfg = getattr(C, "ATT_SOG", {"ES": (100, 3000, 0.5), "PP": (100, 500, 0.75)}).get(sit)
        if has_att and att_cfg:
            ka, ks, bw = att_cfg
            sub = act[act["sit"] == sit]
            grp = np.where(sub["pos"] == "D", "D", "F")
            tot = sub.assign(g_=grp).groupby("g_")[["att_r", "toi_t_r", "sog_t_r"]].sum()
            pa = prof["pos"].map(lambda p_: "D" if p_ == "D" else "F")
            att_pm = pa.map((tot["att_r"] / tot["toi_t_r"].where(tot["toi_t_r"] > 0)).to_dict())
            shr_pm = pa.map((tot["sog_t_r"] / tot["att_r"].where(tot["att_r"] > 0)).to_dict())
            att60 = (prof[f"att_r_{sit}"].fillna(0.0) + ka * att_pm) / (prof[f"toi_t_r_{sit}"].fillna(0.0) + ka) * 60.0
            share = (prof[f"sog_t_r_{sit}"].fillna(0.0) + ks * shr_pm) / (prof[f"att_r_{sit}"].fillna(0.0) + ks)
            alt = att60 * share
            prof[f"sog60_{sit}"] = np.where(alt.notna(), bw * alt + (1 - bw) * prof[f"sog60_{sit}"], prof[f"sog60_{sit}"])
        k_xg, k_g = C.CONV_K[sit]
        cp = pri(sit, "conv")
        sog_w, g_w, xg_w = (prof[f"sog_r_{sit}"].fillna(0.0), prof[f"g_r_{sit}"].fillna(0.0),
                            prof[f"xg_r_{sit}"].fillna(0.0))
        if getattr(C, "CALIBRATE_XG_BY_POS", True) and sit in ("ES", "PP") and (L["xg"] > 0).any():
            sub_s = act[act["sit"] == sit]
            grp_s = np.where(sub_s["pos"] == "D", "D", "F")
            tot_s = sub_s.assign(g_=grp_s).groupby("g_")[["g_r", "xg_r"]].sum()
            xg_rat = {g_: (float(np.clip((r["g_r"] + 50.0) / (r["xg_r"] + 50.0), 0.85, 1.25))
                           if r["xg_r"] > 0 else 1.0)
                      for g_, r in tot_s.iterrows()}
            xg_w = xg_w * prof["pos"].map(lambda p: xg_rat.get("D" if p == "D" else "F", 1.0))
        q = (xg_w + k_xg * cp) / (sog_w + k_xg) if (L["xg"] > 0).any() else cp
        prof[f"conv_{sit}"] = (g_w + k_g * q) / (sog_w + k_g)
        prof[f"toi_cur_{sit}"] = np.where(prof["gp_cur"] > 0, prof[f"toi_c_{sit}"] / prof["gp_cur"].where(prof["gp_cur"] > 0, 1), np.nan)
        prof[f"toi_prior_{sit}"] = np.where(prof["gp_p"] > 0, prof[f"toi_p_{sit}"] / prof["gp_p"].where(prof["gp_p"] > 0, 1), np.nan)
    # ketjuympäristö: kentällä syntyvät maalipaikat (xGF / 60) ilman pelaajan omia laukauksia, kutistettuna
    env_k = getattr(C, "ENV_K", {"ES": 250, "PP": 60})
    for sit in ("ES", "PP"):
        if not has_env:
            prof[f"env_{sit}"] = np.nan
            continue
        sub = act[act["sit"] == sit]
        grp = np.where(sub["pos"] == "D", "D", "F")
        tot = sub.assign(g_=grp).groupby("g_")[["mate_r", "toi_m_r"]].sum()
        mean = (tot["mate_r"] / tot["toi_m_r"].where(tot["toi_m_r"] > 0)).to_dict()
        pm = prof["pos"].map(lambda p: mean.get("D" if p == "D" else "F", np.nan))
        kk = float(env_k.get(sit, 250))
        prof[f"env_{sit}"] = (prof[f"mate_r_{sit}"].fillna(0.0) + kk * pm) / (prof[f"toi_m_r_{sit}"].fillna(0.0) + kk) * 60.0
    keep = (["pid", "name", "team", "pos", "gp_r", "gp_p", "gp_cur"]
            + [f"{f}_{s}" for f in ("sog60", "a60", "blk60", "conv", "toi_cur", "toi_prior") for s in SITS]
            + ["env_ES", "env_PP"])
    out = prof[keep].copy()
    out.attrs["eb_k"] = eb
    return out, priors, has_blk


def build_goalie_profiles(frames, current_year):
    rows = []
    for df, yr in frames:
        c = _resolve(df, GL_ALIASES, ["pid", "name", "team", "sit", "gp"], f"goalies.csv ({yr})")
        d = pd.DataFrame({"pid": _num(df, c["pid"]), "name": df[c["name"]].astype(str),
                          "team": df[c["team"]].astype(str).map(SRC.canon_team),
                          "sit": df[c["sit"]].astype(str).str.lower(), "gp": _num(df, c["gp"]),
                          "sa": _num(df, c["sa"]), "ga": _num(df, c["ga"]), "xga": _num(df, c["xga"]),
                          "season": yr})
        rows.append(d[d["sit"] == "all"].dropna(subset=["pid"]))
    L = pd.concat(rows, ignore_index=True)
    L["pid"] = L["pid"].astype("int64")
    L["w"] = (current_year - L["season"]).map(lambda i: _weights(i, C.W_GOALIE))
    L = L[L["w"] > 0].copy()
    for c_ in ("gp", "sa", "ga", "xga"):
        L[f"{c_}_w"] = L[c_].fillna(0.0) * L["w"]
    meta = L.sort_values("season").groupby("pid").agg(name=("name", "last"), team=("team", "last")).reset_index()
    agg = L.groupby("pid")[["gp_w", "sa_w", "ga_w", "xga_w"]].sum().reset_index()
    cur = L[L["season"] == current_year].groupby("pid")["gp"].sum().rename("gp_cur").reset_index()
    prof = meta.merge(agg, on="pid").merge(cur, on="pid", how="left")
    prof["gp_cur"] = prof["gp_cur"].fillna(0.0)
    has_x = prof["xga_w"].sum() > 0
    prof["gf"] = ((prof["ga_w"] + C.K_GOALIE) / (prof["xga_w"] + C.K_GOALIE)) if has_x else 1.0
    return prof


def _sanity_check(tm_frames, current_year):
    """Pysäyttää ajon, jos joukkuedata on selvästi eri yksiköissä kuin oletetaan."""
    _, league = build_team_ratings(tm_frames, current_year)
    if not 2.0 <= league["L"] <= 4.5:
        raise ValueError(f"Liigan maalit/joukkue/ottelu = {league['L']:.2f} on epätodennäköinen: tarkista teams.csv.")


# ===========================================================================
# Joukkueluokitukset (MoneyPuck teams.csv)
# ===========================================================================
def build_team_ratings(frames, current_year):
    rows = []
    for df, yr in frames:
        c = _resolve(df, TM_ALIASES, ["team", "sit", "gp", "xgf", "xga", "gf", "ga", "sogf", "soga"], f"teams.csv ({yr})")
        d = pd.DataFrame({"team": df[c["team"]].astype(str).map(SRC.canon_team),
                          "sit": df[c["sit"]].astype(str).str.lower(), "gp": _num(df, c["gp"]),
                          "xgf": _num(df, c["xgf"]), "xga": _num(df, c["xga"]), "gf": _num(df, c["gf"]),
                          "ga": _num(df, c["ga"]), "sogf": _num(df, c["sogf"]), "soga": _num(df, c["soga"]),
                          "attf": _num(df, c["attf"]) if c["attf"] else _num(df, c["sogf"]) * 1.7,
                          "atta": _num(df, c["atta"]) if c["atta"] else _num(df, c["soga"]) * 1.7,
                          "season": yr})
        d["ice"] = _num(df, c["ice"]) / 60.0 if c["ice"] else np.nan          # minuutteina
        rows.append(d[d["sit"].isin(["all", "5on4", "4on5"])])
    T_all = pd.concat(rows, ignore_index=True)
    T_st = T_all[T_all["sit"] != "all"].copy()
    T = T_all[T_all["sit"] == "all"].copy()
    T["w"] = (current_year - T["season"]).map(lambda i: _weights(i, C.W_TEAM))
    T = T[T["w"] > 0]
    fields = ["gp", "xgf", "xga", "gf", "ga", "sogf", "soga", "attf", "atta"]
    for f in fields:
        T[f"{f}_w"] = T[f].fillna(0.0) * T["w"]
    A = T.groupby("team")[[f"{f}_w" for f in fields]].sum()
    gp = A["gp_w"]
    lg = {f: A[f"{f}_w"].sum() / gp.sum() for f in fields if f != "gp"}   # liigan keskiarvo / joukkue / ottelu

    def ratio(f):
        return ((A[f"{f}_w"] + lg[f] * C.K_TEAM_GAMES) / (gp + C.K_TEAM_GAMES)) / lg[f]

    R = pd.DataFrame({"atk": C.ATK_XG_WEIGHT * ratio("xgf") + (1 - C.ATK_XG_WEIGHT) * ratio("gf"),
                      "dfn": ratio("xga"), "atkS": ratio("sogf"), "dfnS": ratio("soga"), "atkAtt": ratio("attf")})
    league = {"L": lg["gf"], "S": lg["sogf"]}

    # --- erikoistilanteet: ylivoima-/alivoima-aika per ottelu ja alivoiman xGA/60, suhteessa liigaan ---
    R["ppT"], R["pkT"], R["pkQ"] = 1.0, 1.0, 1.0
    if len(T_st) and T_st["ice"].notna().any():
        T_st["w"] = (current_year - T_st["season"]).map(lambda i: _weights(i, C.W_TEAM))
        T_st = T_st[T_st["w"] > 0]
        for f in ("gp", "ice", "xga"):
            T_st[f"{f}_w"] = T_st[f].fillna(0.0) * T_st["w"]
        pp = T_st[T_st["sit"] == "5on4"].groupby("team")[["gp_w", "ice_w"]].sum()
        pk = T_st[T_st["sit"] == "4on5"].groupby("team")[["gp_w", "ice_w", "xga_w"]].sum()
        K = C.K_TEAM_GAMES
        if len(pp) and pp["gp_w"].sum() > 0:
            lg_pp = pp["ice_w"].sum() / pp["gp_w"].sum()
            R["ppT"] = (((pp["ice_w"] + lg_pp * K) / (pp["gp_w"] + K)) / lg_pp).reindex(R.index).fillna(1.0)
        if len(pk) and pk["gp_w"].sum() > 0 and pk["ice_w"].sum() > 0:
            lg_pk = pk["ice_w"].sum() / pk["gp_w"].sum()
            R["pkT"] = (((pk["ice_w"] + lg_pk * K) / (pk["gp_w"] + K)) / lg_pk).reindex(R.index).fillna(1.0)
            q = pk["xga_w"].sum() / pk["ice_w"].sum()                       # xGA / alivoimaminuutti
            kmin = K * lg_pk
            R["pkQ"] = (((pk["xga_w"] + q * kmin) / (pk["ice_w"] + kmin)) / q).reindex(R.index).fillna(1.0)
    return R, league


# ===========================================================================
# Nimien yhdistäminen
# ===========================================================================
def _pos_group(p):
    p = str(p or "").upper()
    return "D" if p == "D" else ("G" if p == "G" else ("F" if p in ("C", "W", "L", "R", "F") else ""))


_INITIAL = re.compile(r"^\s*([^\W\d_])\.\s*(\S.*)$")


def _strip_initial(name):
    """Pafin listoissa samannimiset erotetaan etukirjaimella sukunimen edessä ("J. Hughes", "L. Hughes",
    "C. Makar"); palauttaa pelkän sukunimen ("Hughes")."""
    m = _INITIAL.match(str(name or ""))
    return m.group(2) if m else str(name or "")


def match_to_profiles(csv_rows, prof):
    """csv_rows: DataFrame (FName, Name, team, posc). prof: pid, name, team. Palauttaa (pid, tapa)-sarjat.
    Sukunimen edessä oleva etukirjain ("J. Hughes") poistetaan ennen vertailua. Pelkällä sukunimellä löytynyt
    ainoa ehdokas hyväksytään vain, jos joukkue tai etunimen alkukirjain täsmää (muuten esim. "J. Hughes"
    NJ:stä voisi osua T.J. Hughesiin COL:ssa)."""
    pool = prof[["pid", "name", "team"] + (["pos"] if "pos" in prof else [])].copy()
    pool["full"] = pool["name"].map(norm_name)
    pool["grp"] = pool["pos"].map(_pos_group) if "pos" in pool else ""
    pids, how = [], []

    def same_pos(c, g):
        """Rajaa ehdokkaat samaan pelipaikkaryhmään (hyökkääjä / puolustaja), jos se jättää jonkun."""
        if not g or "grp" not in c:
            return c
        sub = c[c["grp"] == g]
        return sub if len(sub) else c

    for r in csv_rows.itertuples():
        nm = _strip_initial(r.Name)
        full, last = norm_name(f"{r.FName} {nm}"), norm_name(nm)
        fi = norm_name(r.FName)[:1]
        g = _pos_group(getattr(r, "posc", ""))
        res, method = None, None
        ex = same_pos(pool[pool["full"] == full], g)
        if len(ex) >= 1:
            sub = ex[ex["team"] == r.team]
            res, method = (sub if len(sub) else ex).iloc[0]["pid"], "nimi"
        else:
            cand = same_pos(pool[(pool["full"] == last) | pool["full"].str.endswith(" " + last)], g)
            if len(cand) == 1 and (cand.iloc[0]["team"] == r.team or cand.iloc[0]["full"][:1] == fi):
                res, method = cand.iloc[0]["pid"], "sukunimi"
            elif len(cand) > 1:
                for flt, tag in ((lambda c: c["team"] == r.team, "sukunimi+joukkue"),
                                 (lambda c: c["full"].str[:1] == fi, "sukunimi+etukirjain")):
                    sub = cand[flt(cand)]
                    if len(sub) == 1:
                        res, method = sub.iloc[0]["pid"], tag
                        break
                    cand = sub if len(sub) else cand
            if res is None:
                team_pool = same_pos(pool[pool["team"] == r.team], g)
                close = difflib.get_close_matches(full, team_pool["full"].tolist(), n=1, cutoff=0.85)
                if close:
                    res, method = team_pool[team_pool["full"] == close[0]].iloc[0]["pid"], "sumea"
        pids.append(res)
        how.append(method or "ei löydy")
    return pd.Series(pids, index=csv_rows.index), pd.Series(how, index=csv_rows.index)


def _match_dfo_name(name, club, grp=None):
    """club: CSV-pelaajat samasta joukkueesta (sarakkeet full, last, first, PlayerID).
    grp: 'F' / 'D' / 'G', kun tiedetään mistä osiosta nimi on (ketju, pari, maalivahdit)."""
    if grp and "posc" in club:
        sub = club[club["posc"].map(_pos_group) == grp]
        if len(sub):
            pid = _match_dfo_name(name, sub)
            if pid is not None:
                return pid
    n = norm_name(name)
    ex = club[club["full"] == n]
    if len(ex) == 1:
        return ex.iloc[0]["PlayerID"]
    cand = club[(club["last"] == n) | club["full"].map(lambda f: n.endswith(" " + f.split(" ", 1)[-1]) if " " in f else False)
                | club["last"].map(lambda l: bool(l) and (n == l or n.endswith(" " + l)))]
    if len(cand) == 1:
        return cand.iloc[0]["PlayerID"]
    if len(cand) > 1:
        sub = cand[cand["first"].str[:1] == n[:1]]
        if len(sub) == 1:
            return sub.iloc[0]["PlayerID"]
    close = difflib.get_close_matches(n, club["full"].tolist(), n=1, cutoff=0.85)
    if close:
        return club[club["full"] == close[0]].iloc[0]["PlayerID"]
    return None


# ===========================================================================
# Roolit (Daily Faceoff)
# ===========================================================================
BOTH_UNITS = 3          # pelaaja on sekä 1. että 2. yli-/alivoimakentässä


def _with_both(levels):
    """Lisää roolitaulukkoon tason 'molemmat kentät', jos sitä ei ole (oletus: 1. + 2. kentän minuutit)."""
    out = dict(levels)
    if BOTH_UNITS not in out and 1 in out and 2 in out:
        out[BOTH_UNITS] = out[1] + out[2]
    return out


def build_roles(players, dfo):
    """Palauttaa DataFrame (indeksi PlayerID): line, pair, pp, pk, g_order, inj, team_listed."""
    R = pd.DataFrame({"line": np.nan, "pair": np.nan, "pp": 0, "pk": 0, "g_order": np.nan,
                      "inj": "", "team_parsed": False, "listed": False}, index=players["PlayerID"])
    quality = {}
    for team, d in (dfo or {}).items():
        club = players[players["team"] == team].copy()
        club["full"] = (club["FName"] + " " + club["Name"].map(_strip_initial)).map(norm_name)
        club["last"] = club["Name"].map(_strip_initial).map(norm_name)
        club["first"] = club["FName"].map(norm_name)
        R.loc[club["PlayerID"], "team_parsed"] = True
        total = hit = 0

        seen = {}                                        # DFO:n nimi -> pelaaja (ketjuista/pareista, pelipaikka huomioiden)

        def put(names, col, values, grp=None):
            nonlocal total, hit
            for i, nm in enumerate(names):
                total += 1
                pid = _match_dfo_name(nm, club, grp)
                if pid is not None and grp in ("F", "D"):
                    seen[norm_name(nm)] = pid
                if pid is None:
                    continue
                hit += 1
                R.loc[pid, "listed"] = True
                R.loc[pid, col] = values(i) if callable(values) else values

        for i, line in enumerate(d["lines"][:4]):
            put(line, "line", i + 1, "F")
        for i, pair in enumerate(d["pairs"][:3]):
            put(pair, "pair", i + 1, "D")
        # Ylivoima-/alivoimakenttä: 1, 2 tai 3 = molemmissa kentissä (ei ylikirjoiteta 1. kenttää 2:lla)
        for col, unit, names in (("pp", 1, d["pp1"]), ("pp", 2, d["pp2"]), ("pk", 1, d["pk1"]), ("pk", 2, d["pk2"])):
            for nm in names:
                total += 1
                pid = seen.get(norm_name(nm)) or _match_dfo_name(nm, club)
                if pid is None:
                    continue
                hit += 1
                R.loc[pid, "listed"] = True
                old = R.loc[pid, col]
                R.loc[pid, col] = unit if (pd.isna(old) or old == 0 or old == unit) else BOTH_UNITS
        put(d["goalies"], "g_order", lambda i: i + 1, "G")
        in_lineup = set(seen.values())
        for nm, status in d["injuries"].items():
            pid = _match_dfo_name(nm, club)
            if pid is not None and pid in in_lineup:
                # sama nimi kahdella pelaajalla (esim. kaksi Elias Petterssonia): loukkaantunut on se, joka EI ole kokoonpanossa
                n = norm_name(nm)
                twins = club[(club["last"] == n.split(" ")[-1]) & (club["first"].str[:1] == n[:1])
                             & ~club["PlayerID"].isin(in_lineup)]
                if len(twins) == 1:
                    pid = twins.iloc[0]["PlayerID"]
            if pid is not None:
                R.loc[pid, "inj"] = status
        quality[team] = hit / total if total else 0.0
    R.attrs["quality"] = quality
    return R


def apply_linemates(P):
    """Ketjukaverit: syöttötahti skaalataan sen mukaan, kuinka paljon maalipaikkoja pelaajan TÄMÄNHETKINEN
    ketju / puolustajapari / ylivoimakenttä (Daily Faceoff) synnyttää verrattuna hänen omaan historiaansa.
    kerroin = (yksikön ympäristö / oma ympäristö) ^ beta. Beta on mitattu MoneyPuckin datasta
    (kausi 2024 -> 2025, joukkuetta vaihtaneet pelaajat; ks. README). Vaikutus vain syöttöihin: maalien ja
    laukausten herkkyys ketjukavereille oli mittauksessa lähellä nollaa."""
    P = P.copy()
    P["mate_ES"], P["mate_PP"] = 1.0, 1.0
    if not getattr(C, "USE_LINEMATES", True) or "env_ES" not in P:
        return P
    beta = getattr(C, "LINEMATE_BETA", {"ES": {"F": 0.47, "D": 0.74}, "PP": {"F": 0.41, "D": 0.41}})
    lo, hi = getattr(C, "LINEMATE_CAP", (0.8, 1.25))
    ok = P["team_parsed"] & P["listed"]
    isD = P["posc"] == "D"
    def lvl(v):
        return int(v) if pd.notna(v) and v > 0 else None

    units = {
        "ES": [(f"D{lvl(pr)}" if d else f"F{lvl(ln)}") if lvl(pr if d else ln) else ""
               for d, pr, ln in zip(isD, P["pair"], P["line"])],
        "PP": [f"PP{1 if int(u) == 3 else int(u)}" if lvl(u) else "" for u in P["pp"]],
    }
    for sit in ("ES", "PP"):
        env = P[f"env_{sit}"]
        key = pd.Series(units[sit], index=P.index)
        valid = ok & env.notna() & (env > 0) & (key != "")
        g = P.loc[valid].assign(_k=key[valid]).groupby(["team", "_k"])
        mean, n = g[f"env_{sit}"].transform("mean"), g[f"env_{sit}"].transform("size")
        b = np.where(isD[valid], beta[sit]["D"], beta[sit]["F"])
        mult = np.clip(np.exp(b * np.log(mean / env[valid])), lo, hi)
        mult = np.where(n >= 2, mult, 1.0)
        P.loc[valid, f"mate_{sit}"] = mult
        P[f"a60_{sit}"] = P[f"a60_{sit}"] * P[f"mate_{sit}"]
    return P


DEFAULT_LINE_ES_MULT = {1: 1.00, 2: 1.05, 3: 1.00, 4: 0.94}


def apply_line_rates(P):
    """Tasakentällisten ketjukonteksti (mitattu seurannasta 9 615 hyökkääjäottelusta: L2 +5,0 %, L4 -5,9 %).
    Skaalaa DFO-listattujen hyökkääjien tasakenttälaukaus- ja syöttötahdit nykyisen ketjun mukaan."""
    mult_map = getattr(C, "LINE_ES_MULT", DEFAULT_LINE_ES_MULT)
    if not mult_map:
        return P
    P = P.copy()
    ok = P["team_parsed"].fillna(False) & P["listed"].fillna(False) & (P["posc"] != "D") & P["line"].notna()
    if not ok.any():
        return P
    m = P.loc[ok, "line"].astype(int).map(lambda lv: float(mult_map.get(lv, 1.0)))
    P.loc[ok, "sog60_ES"] = P.loc[ok, "sog60_ES"] * m
    P.loc[ok, "a60_ES"] = P.loc[ok, "a60_ES"] * m
    return P


def availability(inj, listed, team_parsed, is_goalie, good_parse, line=None, pair=None, pp=0):
    if inj in ("ir", "out", "ltir"):
        return 0.0
    if inj in ("dtd", "gtd"):
        return C.DTD_AVAIL
    if team_parsed and good_parse and not listed and not is_goalie:
        return C.NOT_IN_LINEUP_AVAIL
    # 4. ketjun ja 3. parin ylivoimattomilla pelaajilla on seurannassa ~5 % alkulämmittely-/rotaatioriski (n=2 198)
    if (team_parsed and good_parse and listed and not is_goalie and not (pd.notna(pp) and int(pp) > 0)
            and ((pd.notna(line) and int(line) == 4) or (pd.notna(pair) and int(pair) == 3))):
        return float(getattr(C, "DEPTH_AVAIL", 0.95))
    return 1.0


def calibrate_role_minutes(P):
    """Roolien oletusminuutit tämän kauden datasta: DFO:n mukaan roolissa olevien pelaajien todellinen
    jäähyaika / ottelu (mediaani estää ketjumuutosten hännän vääristymän), kutistettuna config.py:n oletuksiin."""
    k = float(getattr(C, "ROLE_CAL_K", 8))
    min_gp = float(getattr(C, "ROLE_CAL_MIN_GP", 3))
    rm = {("ES", "F"): dict(C.ES_TOI_F), ("ES", "D"): dict(C.ES_TOI_D),
          ("PP", "F"): _with_both(C.PP_TOI["F"]), ("PP", "D"): _with_both(C.PP_TOI["D"]),
          ("SH", "F"): _with_both(C.SH_TOI["F"]), ("SH", "D"): _with_both(C.SH_TOI["D"])}
    ok = P[P["team_parsed"] & P["listed"] & (P["gp_cur"] >= min_gp)]
    isF = ok["posc"] != "D"
    plan = ((("ES", "F"), isF, "cur_ES", ok["line"]), (("ES", "D"), ~isF, "cur_ES", ok["pair"]),
            (("PP", "F"), isF, "cur_PP", ok["pp"]), (("PP", "D"), ~isF, "cur_PP", ok["pp"]),
            (("SH", "F"), isF, "cur_SH", ok["pk"]), (("SH", "D"), ~isF, "cur_SH", ok["pk"]))
    for key, mask, col, lvl in plan:
        for level, default in list(rm[key].items()):
            v = ok.loc[mask & (lvl == level), col].dropna()
            if len(v):
                est = float(v.median()) if len(v) >= 5 else float(v.mean())
                rm[key][level] = (len(v) * est + k * default) / (len(v) + k)
    return rm


def project_toi(P, role_minutes=None):
    """Jäähyaikaennuste (min/ottelu) tilanteittain.

    P: sarakkeet posc, line, pair, pp, pk, team_parsed, gp_cur, cur_ES/PP/SH, prior_ES/PP/SH.
      historia = w * nykykausi + (1 - w) * pohja,   w = pelit / (pelit + TOI_K_GAMES)
      pohja    = edellisten kausien jäähyaika; jos sitä ei ole: rooli (Daily Faceoff), muuten oletusarvo
      ennuste  = a * rooli + (1 - a) * historia   (jos rooli tiedossa)
                 a = ROLE_ALPHA, jos rooli vastaa historiaa (tähteä ei vedetä roolin oletusaikaan)
                 a = ROLE_ALPHA_CHANGE, jos rooli on muuttunut (esim. nousu 1. ylivoimalle)
    Näin pieni tämänkauden otos (esim. 1-3 peliä) ei yksin ohjaa ennustetta."""
    K = float(getattr(C, "TOI_K_GAMES", 5))
    rm = role_minutes or {("ES", "F"): C.ES_TOI_F, ("ES", "D"): C.ES_TOI_D, ("PP", "F"): _with_both(C.PP_TOI["F"]),
                          ("PP", "D"): _with_both(C.PP_TOI["D"]), ("SH", "F"): _with_both(C.SH_TOI["F"]),
                          ("SH", "D"): _with_both(C.SH_TOI["D"])}
    rm = {k: (_with_both(v) if k[0] != "ES" else v) for k, v in rm.items()}
    a_same = C.ROLE_ALPHA                                  # rooli = pelaajan historiallinen rooli
    a_change = getattr(C, "ROLE_ALPHA_CHANGE", 0.4)        # rooli on muuttunut
    out = {s: [] for s in SITS}
    for r in P.itertuples():
        F = r.posc != "D"
        k = "F" if F else "D"
        lvl = r.line if F else r.pair
        es_role = rm[("ES", k)].get(int(lvl)) if pd.notna(lvl) else None
        pp_role = rm[("PP", k)][int(r.pp)] if r.team_parsed else None
        sh_role = rm[("SH", k)][int(r.pk)] if r.team_parsed else None
        fallback = {"ES": rm[("ES", k)][3] if F else rm[("ES", k)][2], "PP": 0.3, "SH": 0.2}
        gp = float(r.gp_cur) if pd.notna(r.gp_cur) else 0.0
        w_cur = gp / (gp + K) if gp > 0 else 0.0
        levels = {"ES": rm[("ES", k)], "PP": rm[("PP", k)], "SH": rm[("SH", k)]}
        role_lvl = {"ES": int(lvl) if pd.notna(lvl) else None,
                    "PP": int(r.pp) if r.team_parsed else None, "SH": int(r.pk) if r.team_parsed else None}
        for s, role in (("ES", es_role), ("PP", pp_role), ("SH", sh_role)):
            cur, prior = getattr(r, f"cur_{s}"), getattr(r, f"prior_{s}")
            cur = None if (gp <= 0 or pd.isna(cur)) else cur
            base = prior if not pd.isna(prior) else (role if role is not None else fallback[s])
            hist = base if cur is None else w_cur * cur + (1 - w_cur) * base
            if role is None:
                out[s].append(hist)
                continue
            cand = [x for x in levels[s] if x != BOTH_UNITS or role_lvl[s] == BOTH_UNITS]
            hist_lvl = min(cand, key=lambda x: abs(levels[s][x] - hist))           # historiaa lähin roolitaso
            a = a_same if hist_lvl == role_lvl[s] else a_change
            out[s].append(a * role + (1 - a) * hist)
    return pd.DataFrame({f"toi_{s}": out[s] for s in SITS}, index=P.index)


# ===========================================================================
# Ottelutaulukko
# ===========================================================================
def _lookup_wp(wp, date, home, away, scheduled=None):
    """Hakee annetun voittotodennäköisyyden; sallii +1 pv UTC/Eurooppa-päiväyksen, jos silloin ei pelata eri ottelua.
    Eilisen (-1 pv) vanhentuneita kertoimia ei koskaan käytetä tämän päivän otteluun."""
    v = wp.get((date, home, away))
    if v is not None:
        return v
    nxt = (date + dt.timedelta(days=1), home, away)
    if scheduled and nxt in scheduled:
        return None
    return wp.get(nxt)


MARKET_FILE = Path(__file__).resolve().parent / "tracking" / "market_vs_model.csv"
TRACK_LOG = Path(__file__).resolve().parent / "tracking" / "log.csv"


def spread_factor(path=None):
    """Kertoimettomien otteluiden joukkue-erojen kutistus k: markkinan ero ~ k x mallin ero, missä ero =
    log(kotijoukkueen odotetut maalit / vierasjoukkueen). Arvioidaan otteluista, joille on sekä markkinan että
    mallin arvio (tracking/market_vs_model.csv), ja vedetään kohti ennakkoarvoa SPREAD_SHRINK_PRIOR
    (SPREAD_SHRINK_N0 ottelun painolla), rajat 0,5-1,0. config.SPREAD_SHRINK: "auto" (oletus) tai luku
    (1.0 = pois). Palauttaa (k, otteluiden määrä)."""
    v = getattr(C, "SPREAD_SHRINK", "auto")
    if v != "auto":
        return float(v), None
    k0 = float(getattr(C, "SPREAD_SHRINK_PRIOR", 0.9))
    n0 = float(getattr(C, "SPREAD_SHRINK_N0", 20))
    p = Path(path) if path else MARKET_FILE
    n, sxy, sxx = 0, 0.0, 0.0
    if p.exists():
        try:
            d = pd.read_csv(p, encoding="utf-8-sig")
            d = d[(d[["lam_home", "lam_away", "lam_home_model", "lam_away_model"]] > 0).all(axis=1)]
            x = np.log(d["lam_home_model"] / d["lam_away_model"])
            y = np.log(d["lam_home"] / d["lam_away"])
            n, sxy, sxx = len(d), float((x * y).sum()), float((x * x).sum())
        except Exception:                                       # noqa: BLE001
            n = 0
    k_hat = sxy / sxx if sxx > 0 else k0
    k = (n * k_hat + n0 * k0) / (n + n0) if n + n0 > 0 else k0
    return float(np.clip(k, 0.5, 1.0)), n


def record_market_games(games, path=None):
    """Kertoimelliset ottelut talteen (markkinan ja mallin oma arvio), viimeisin arvio ottelua kohden."""
    if games is None or games.empty or "market" not in games:
        return 0
    g = games[games["market"].astype(bool)].copy()
    if g.empty:
        return 0
    cols = ["date", "home", "away", "lam_home", "lam_away", "lam_home_model", "lam_away_model", "p_home_win"]
    g = g[cols].assign(date=g["date"].astype(str), logged=dt.datetime.now().strftime("%Y-%m-%dT%H:%M"))
    p = Path(path) if path else MARKET_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(p, encoding="utf-8-sig", dtype={"date": str}) if p.exists() else pd.DataFrame(columns=cols + ["logged"])
    out = pd.concat([old, g], ignore_index=True).drop_duplicates(["date", "home", "away"], keep="last")
    out.sort_values(["date", "home"]).round(4).to_csv(p, index=False, encoding="utf-8-sig")
    return len(g)


def assist_stretch(path=None):
    """Syöttöjen kalibrointi k: seurannan toteutuneet syöttöpisteet ~ a + b x mallin (kalibroimaton) ennuste
    pelanneilla kenttäpelaajilla. b > 1 = ennusteet liian tasaisia (tähdet aliarvioitu, syvyyspelaajat yliarvioitu).
    k vedetään kohti 1:tä illoilla painotettuna: k = 1 + (b - 1) x illat / (illat + ASSIST_STRETCH_N0), rajat
    ASSIST_STRETCH_CLIP (oletus 1,0-1,5). config.ASSIST_STRETCH: "auto" (oletus) tai luku (1.0 = pois).
    Palauttaa (k, iltojen määrä, b)."""
    v = getattr(C, "ASSIST_STRETCH", "auto")
    if v != "auto":
        return float(v), None, None
    n0 = float(getattr(C, "ASSIST_STRETCH_N0", 6))
    lo, hi = getattr(C, "ASSIST_STRETCH_CLIP", (1.0, 1.5))
    p = Path(path) if path else TRACK_LOG
    if not p.exists():
        return 1.0, 0, None
    try:
        d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        d = d[(d["Position"] != "goalkeeper") & (d["played"].astype(str).str.lower() == "true")]
        raw = d["pts_assists_raw"] if "pts_assists_raw" in d else pd.Series(np.nan, index=d.index)
        x = pd.to_numeric(raw, errors="coerce").fillna(pd.to_numeric(d["pts_assists"], errors="coerce"))
        y = pd.to_numeric(d["a_assists"], errors="coerce")
        ok = x.notna() & y.notna()
        x, y = x[ok].to_numpy(float), y[ok].to_numpy(float)
        nights = int((d.loc[ok, "date"].astype(str) + "|" + d.loc[ok, "slate"].fillna("").astype(str)).nunique()
                     if "slate" in d else d.loc[ok, "date"].nunique())
        if len(x) < 200 or nights < 3 or x.std() <= 0:
            return 1.0, nights, None
        b = float(np.polyfit(x, y, 1)[0])
    except Exception:                                           # noqa: BLE001
        return 1.0, 0, None
    k = 1.0 + (b - 1.0) * nights / (nights + n0)
    return float(np.clip(k, lo, hi)), nights, b


def apply_assist_stretch(PG, k):
    """Venyttää pelaajien syöttöodotuksia ryhmän keskiarvosta: x' = m + k (x - m), m = hyökkääjien /
    puolustajien oma (saatavuudella painotettu) keskiarvo. Tehdään syöttötahtiin (a60), joten muutos näkyy
    kaikessa, mitä syötöistä lasketaan. Joukkueen syöttösumma normalisoidaan tämän jälkeen."""
    PG = PG.copy()
    PG["ast_k"] = 1.0
    if abs(k - 1.0) < 1e-9 or PG.empty:
        return PG
    x = SC.skater_expectation(PG)["mu_a"]
    w = PG["avail"].fillna(0.0).clip(lower=0.0)
    if (w > 0).sum() < 10:
        return PG
    m_all = float((x * w).sum() / w.sum())
    m = pd.Series(m_all, index=PG.index, dtype=float)
    if "Position" in PG:
        for mask in (PG["Position"] != "defender", PG["Position"] == "defender"):
            if (w[mask] > 0).sum() >= 5 and w[mask].sum() > 0:
                m.loc[mask] = float((x[mask] * w[mask]).sum() / w[mask].sum())
    mult = ((m + k * (x - m)) / x.where(x > 0)).fillna(1.0).clip(0.3, 3.0)
    for s in ("ES", "PP", "SH"):
        PG[f"a60_{s}"] = PG[f"a60_{s}"] * mult
    PG["ast_k"] = mult
    return PG


def defender_calibration(path=None, since=None):
    """Puolustajien maali- ja syöttökalibrointi seurannasta. Koska juurisyyt on korjattu 6.12.2026
    (CALIBRATE_XG_BY_POS ja pelipaikkakohtainen apply_assist_stretch), oletus ajossa on 1.0 (pois), ellei
    config.DEF_CALIB = 'auto' tai funktiolle anneta polkua (path). Symmetriset rajat DEF_CALIB_CLIP (0,85-1,30)
    estävät yksisuuntaisen kohinaräikän."""
    v = getattr(C, "DEF_CALIB", "auto" if path is not None else 1.0)
    if v != "auto":
        kg, ka = (v, v) if np.isscalar(v) else v
        return float(kg), float(ka), None, None
    n0 = float(getattr(C, "DEF_CALIB_N0", 6))
    lo, hi = getattr(C, "DEF_CALIB_CLIP", (0.85, 1.3))
    since_d = since if since is not None else getattr(C, "DEF_CALIB_SINCE", "2026-12-06" if path is None else "")
    p = Path(path) if path else TRACK_LOG
    if not p.exists():
        return 1.0, 1.0, 0, None
    try:
        d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        d = d[(d["Position"] == "defender") & (d["played"].astype(str).str.lower() == "true")]
        if since_d:
            d = d[d["date"].astype(str) >= str(since_d)]
        num = lambda c, dflt=np.nan: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(dflt, index=d.index)  # noqa: E731
        xg = num("pts_goals") / num("def_kg", 1.0).fillna(1.0)
        xa = num("pts_assists") / num("def_ka", 1.0).fillna(1.0)
        yg, ya = num("a_goals"), num("a_assists")
        ok = xg.notna() & xa.notna() & yg.notna() & ya.notna()
        nights = int(d.loc[ok, "date"].astype(str).nunique())
        if ok.sum() < 300 or nights < 5 or xg[ok].sum() <= 0 or xa[ok].sum() <= 0:
            return 1.0, 1.0, nights, None
        rg, ra = float(yg[ok].sum() / xg[ok].sum()), float(ya[ok].sum() / xa[ok].sum())
    except Exception:                                           # noqa: BLE001
        return 1.0, 1.0, 0, None
    w = nights / (nights + n0)
    kg, ka = (float(np.clip(1.0 + (r - 1.0) * w, lo, hi)) for r in (rg, ra))
    return kg, ka, nights, (rg, ra)


def apply_defender_calibration(PG, kg, ka):
    """Kertoo puolustajien maali- ja syöttöodotukset (f_goal / f_ast) joukkuenormalisoinnin jälkeen, joten
    hyökkääjien odotukset eivät muutu. Kertoimet tallennetaan (def_kg / def_ka) seurantaa varten."""
    PG = PG.copy()
    dmask = (PG["Position"] == "defender").to_numpy()
    PG["def_kg"] = np.where(dmask, kg, 1.0)
    PG["def_ka"] = np.where(dmask, ka, 1.0)
    PG["f_goal"] = (PG["f_goal"] if "f_goal" in PG else 1.0) * PG["def_kg"]
    PG["f_ast"] = (PG["f_ast"] if "f_ast" in PG else 1.0) * PG["def_ka"]
    return PG


def build_game_sides(schedule, R, league, win_probs, gmix=None, spread=1.0):
    """gmix: joukkue -> odotetun aloittavan maalivahdin laatukerroin (painotettu aloitustodennäköisyydellä).
    spread: kertoimettomien otteluiden joukkue-erojen kutistus (spread_factor); maalien kokonaismäärä säilyy."""
    NEUTRAL = {"atk": 1.0, "dfn": 1.0, "atkS": 1.0, "dfnS": 1.0, "atkAtt": 1.0, "ppT": 1.0, "pkT": 1.0, "pkQ": 1.0}
    lo, hi = getattr(C, "ST_FACTOR_CAP", (0.8, 1.25))
    use_st = bool(getattr(C, "USE_SPECIAL_TEAMS", True))
    L, SL = league["L"], league["S"]
    w_g = float(getattr(C, "GOALIE_Q_WEIGHT", 1.0))
    w_tot = float(getattr(C, "MARKET_TOTAL_WEIGHT", 1.0))
    hs = float(getattr(C, "HFA_SHOTS", 0.02))
    scheduled = {(g.date, g.home, g.away) for g in schedule.itertuples()}
    rows = []
    for g in schedule.itertuples():
        H, A = g.home, g.away
        rh = R.loc[H] if H in R.index else pd.Series(NEUTRAL)
        ra = R.loc[A] if A in R.index else pd.Series(NEUTRAL)
        lam_h = L * rh["atk"] * ra["dfn"] * (1 + C.HFA)
        lam_a = L * ra["atk"] * rh["dfn"] * (1 - C.HFA)
        if gmix:                                          # vastustajan todennäköinen maalivahti
            lam_h *= gmix.get(A, 1.0) ** w_g
            lam_a *= gmix.get(H, 1.0) ** w_g
        lam_h0, lam_a0 = lam_h, lam_a                    # mallin oma näkemys (ennen markkinaa)
        ext = _lookup_wp(win_probs, g.date, H, A, scheduled=scheduled)
        tot_src = "malli"
        if ext is not None:
            ext = ext if isinstance(ext, dict) else {"p_home": float(ext)}
            total = lam_h + lam_a
            if "line" in ext and w_tot > 0:              # Pinnaclen maalimäärälinja -> odotettu maalimäärä
                mk = SC.total_from_line(ext["line"], ext["p_over"], share=lam_h / total)
                total = w_tot * mk + (1 - w_tot) * total
                tot_src = "markkina"
            lam_h, lam_a = SC.calibrate_split(total, ext["p_home"])
        elif spread < 1.0 and lam_h > 0 and lam_a > 0:           # ei kertoimia: erot markkinan tasolle
            tot0 = lam_h + lam_a
            r = 0.5 * spread * np.log(lam_h / lam_a)
            lam_h, lam_a = np.exp(r), np.exp(-r)
            lam_h, lam_a = tot0 * lam_h / (lam_h + lam_a), tot0 * lam_a / (lam_h + lam_a)
        gp = SC.game_probs(lam_h, lam_a)
        for team, opp, home, rt, ro, lam_f, lam_o in ((H, A, 1, rh, ra, lam_h, lam_a), (A, H, 0, ra, rh, lam_a, lam_h)):
            k = "home" if home else "away"
            ok = "away" if home else "home"
            rows.append({
                "game_id": g.game_id, "date": g.date, "team": team, "opp": opp, "home": home,
                "external_p": ext is not None, "total_src": tot_src,
                "f_score": lam_f / (L * rt["atk"]), "f_sog": ro["dfnS"] * (1 + hs if home else 1 - hs), "f_blk": ro["atkAtt"],
                "p_win": gp[f"p_{k}_win"], "p_otl": gp[f"p_{k}_otl"], "p_so": gp["p_tie"] * 0.5,
                "lam_for": lam_f, "lam_against": lam_o,
                "lam_for_model": lam_h0 if home else lam_a0, "lam_against_model": lam_a0 if home else lam_h0,
                "p_tie": gp["p_tie"],
                "mu_sa": SL * ro["atkS"] * rt["dfnS"] * (1 - hs if home else 1 + hs),
                "f_pptime": float(np.clip(ro.get("pkT", 1.0), lo, hi)) if use_st else 1.0,
                "f_shtime": float(np.clip(ro.get("ppT", 1.0), lo, hi)) if use_st else 1.0,
                "f_ppq": float(np.clip(ro.get("pkQ", 1.0) / ro["dfn"], lo, hi)) if use_st else 1.0,
            })
    return pd.DataFrame(rows)


# ===========================================================================
# Pääfunktio
# ===========================================================================
def apply_starting_goalies(G, sg):
    """G: maalivahdit (team, FName, Name, p_start). sg: {nimi: tila} Daily Faceoffin aloittajasivulta.
    Nimetty maalivahti saa tilan mukaisen todennäköisyyden; joukkuekaverit jakavat loput entisessä suhteessa.
    Palauttaa (G, {nimi: tila} tunnistetuista)."""
    G = G.copy()
    G["sg_team"] = False
    if not sg:
        return G, {}
    probs = dict(SG_DEFAULT_P)
    probs.update(getattr(C, "SG_START_P", {}) or {})
    G = G.copy()
    full = (G["FName"].fillna("") + " " + G["Name"].fillna("").map(_strip_initial)).map(norm_name)
    first = G["FName"].fillna("").map(norm_name)
    last = G["Name"].fillna("").map(_strip_initial).map(norm_name)
    hits = {}
    for nm, st in sg.items():
        n = norm_name(nm)
        idx = G.index[full == n]
        if len(idx) == 0 and nm.split():
            parts = nm.split()
            ln = norm_name(parts[-1])
            fi = norm_name(parts[0])[:1] if len(parts) > 1 else ""
            cand = G.index[(last == ln) & ((first.str[:1] == fi) if fi else True)]
            idx = cand if len(cand) == 1 else []
        if len(idx) != 1 or st not in probs:
            continue
        i = idx[0]
        if G.at[i, "p_start"] <= 0 and st == "unconfirmed":   # loukkaantunut + pelkkä arvaus: ei nosteta
            continue
        p = probs[st]
        p = max(p, float(G.at[i, "p_start"])) if st == "unconfirmed" else p
        mates = G.index[(G["team"] == G.at[i, "team"]) & (G.index != i)]
        rest = G.loc[mates, "p_start"].clip(lower=0)
        G.loc[mates, "p_start"] = (1 - p) * (rest / rest.sum() if rest.sum() > 0 else 1.0 / max(len(mates), 1))
        G.at[i, "p_start"] = p
        G.loc[G["team"] == G.at[i, "team"], "sg_team"] = True
        hits[nm] = st
    return G, hits


def redistribute_goalie_starts(G):
    """Loukkaantuneen (IR/out) tai epävarman (DTD) maalivahdin menettämät aloitukset siirtyvät joukkueen
    terveille maalivahdeille entisessä suhteessa, joten joukkueen aloitukset summautuvat edelleen ~1:een."""
    p0 = G["p_start"].clip(lower=0.0)
    mult = np.where(G["inj"].isin(["ir", "out", "ltir"]), 0.0, np.where(G["inj"].isin(["dtd", "gtd"]), C.DTD_AVAIL, 1.0))
    p1 = p0 * mult
    healthy = mult == 1.0
    lost = (p0 - p1).groupby(G["team"]).transform("sum")
    base = p0.where(healthy, 0.0)
    tot = base.groupby(G["team"]).transform("sum")
    add = np.where(healthy & (tot > 0), lost * base / tot.where(tot > 0, 1.0), 0.0)
    return (p1 + add).clip(upper=1.0)


def apply_b2b_goalies(GG, schedule, prev_teams=(), sg_date=None):
    """Peräkkäisten päivien ottelut (back-to-back): ykkösmaalivahti aloittaa harvemmin.
    Mitattu NHL:n datasta (2024-26, 1268 B2B-ottelua): ykkönen aloitti 69 % tavallisista otteluista,
    59 % B2B:n ensimmäisestä ja 34 % toisesta -> kertoimet B2B_START_FACTOR (oletus 0.86 / 0.49).
    Aloitukset siirtyvät joukkuekavereille. Ei koske joukkueita, joille aloittajatieto on haettu (sg_date)."""
    f1, f2 = getattr(C, "B2B_START_FACTOR", (0.86, 0.49))
    if GG.empty or (f1 == 1 and f2 == 1):
        GG = GG.copy()
        GG["b2b"] = 0
        return GG
    days = {}
    for g in schedule.itertuples():
        for t in (g.home, g.away):
            days.setdefault(t, set()).add(g.date)
    one = dt.timedelta(days=1)
    first_day = min(schedule["date"]) if len(schedule) else None

    def flag(team, d):
        ds = days.get(team, set())
        prev = (d - one) in ds or (d == first_day and team in prev_teams)
        nxt = (d + one) in ds
        return 2 if prev else (1 if nxt else 0)

    GG = GG.copy()
    GG["b2b"] = [flag(t, d) for t, d in zip(GG["team"], GG["date"])]
    min_p = float(getattr(C, "B2B_MIN_STARTER_P", 0.5))
    for (team, d), idx in GG[GG["b2b"] > 0].groupby(["team", "date"]).groups.items():
        if sg_date is not None and d == sg_date and bool(GG.loc[idx, "sg_team"].any() if "sg_team" in GG else False):
            continue
        ps = GG.loc[idx, "p_start"].clip(lower=0.0)
        top = ps.idxmax()
        if ps[top] < min_p:
            continue
        rest = ps.drop(top)
        if rest.sum() <= 0:
            continue
        tot = ps.sum()
        new = ps[top] * (f2 if GG.at[top, "b2b"] == 2 else f1)
        GG.loc[rest.index, "p_start"] = (tot - new) * rest / rest.sum()
        GG.at[top, "p_start"] = new
    return GG


SG_DEFAULT_P = {"confirmed": 0.99, "likely": 0.88, "expected": 0.88, "probable": 0.88, "unconfirmed": 0.75}


def slate_label(schedule, teams):
    """Kun päivän pelit on jaettu useaan dailyyn (esim. Suomen illan ja yön pelit), pelaajalista kattaa vain osan
    otteluista. Palauttaa 'ilta' tai 'yo' ensimmäisen katetun ottelun alkamisajan (Suomen aika) mukaan; '' kun lista
    kattaa kaikki päivän ottelut (tavallinen daily) tai aikaa ei tiedetä."""
    if schedule is None or schedule.empty or "start_utc" not in schedule:
        return ""
    cov = schedule[schedule["home"].isin(teams) | schedule["away"].isin(teams)]
    if cov.empty or len(cov) == len(schedule):
        return ""
    t = pd.to_datetime(cov["start_utc"], utc=True, errors="coerce").min()
    if pd.isna(t):
        return ""
    try:
        h = t.tz_convert("Europe/Helsinki").hour
    except Exception:                                        # noqa: BLE001
        h = (t.hour + 2) % 24
    return "ilta" if h >= 12 else "yo"


def apply_goalie_auto_sub(gl):
    """Dailyn vaihtosääntö: jos valittu maalivahti ei aloita, tilalle tulee joukkuekaveri, joka aloittaa.
    Maalivahdin valinta on siis joukkueen maalivahtivuoron valinta, ja sen arvo on joukkueen kaikkien maalivahtien
    sum(p_start x pisteet jos aloittaa). Arvon saa joukkueen halvin maalivahti (tasahinnoilla todennäköisin aloittaja);
    joukkuekavereille jää oma arvo, koska heidän valitsemisensa ei toisi enempää. Oma arvo talteen: e_pts_own."""
    gl = gl.copy()
    gl["e_pts_own"] = gl["e_pts"]
    gl["g_pick"] = 0
    key = [gl["Club"], gl["date"]]
    team_val = gl["e_pts"].fillna(0.0).groupby(key).transform("sum")
    team_ps = gl["p_start"].fillna(0.0).clip(lower=0.0).groupby(key).transform("sum")
    team_val = team_val / team_ps.where(team_ps > 0, 1.0)
    cand = gl[gl["p_start"].fillna(0) > 0].sort_values(["Price", "p_start"], ascending=[True, False])
    pick = cand.groupby(["Club", "date"]).head(1).index
    gl.loc[pick, "e_pts"] = team_val.loc[pick]
    gl.loc[pick, "g_pick"] = 1
    return gl


def normalize_team_points(PG):
    """Pelaajien maali- ja syöttöodotukset summautuvat joukkueen odotettuihin maaleihin.
    Ilman tätä listan pelaajien odotukset jäivät noin 6 % alle joukkueen maaliodotuksen ja syöttöjä tuli
    1,6 maalia kohden (NHL:ssä noin 1,7), joten pisteiden todennäköisyydet jäivät alakanttiin (vrt. vedonlyönnin
    kalibrointi: piste / 2+ pistettä 2-6 % alakanttiin). Kerroin lasketaan joukkueittain ja otteluittain:
      maalit:  summa(pelaa x mu_g) = TEAM_GOAL_COVERAGE x (joukkueen maalit + jatkoaikamaalin osuus)
      syötöt:  summa(pelaa x mu_a) = ASSISTS_PER_GOAL x sama
    TEAM_GOAL_COVERAGE < 1: osa maaleista menee listan ulkopuolisille (kesken päivän kutsutut ym.).
    Kertoimet rajataan (TEAM_POINTS_CAP), ettei vajaa pelaajalista paisuta muita."""
    pre = SC.skater_expectation(PG)
    av = PG["avail"].fillna(0.0)
    key = [PG["team"], PG["game_id"]]
    sg = (pre["mu_g"] * av).groupby(key).transform("sum")
    sa = (pre["mu_a"] * av).groupby(key).transform("sum")
    ot = PG["p_tie"].fillna(0.0) * float(getattr(C, "OT_GOAL_SHARE", 0.6)) * 0.5
    cov = float(getattr(C, "TEAM_GOAL_COVERAGE", 0.98))
    if "team_parsed" in PG:
        # Jos pelaajalistalta puuttuu aktiivisia kenttäpelaajia (<18), puuttuvien maaleja ei jaeta muille.
        full_n = float(getattr(C, "TEAM_FULL_SKATERS", 18.0))
        av_sum = av.groupby(key).transform("sum")
        parsed = PG["team_parsed"].fillna(False).astype(bool)
        scale = np.where(parsed, np.minimum(1.0, av_sum / full_n), 1.0)
        cov = cov * scale
    goals = cov * (PG["lam_for"] + ot)
    lo, hi = getattr(C, "TEAM_POINTS_CAP", (0.85, 1.20))
    PG = PG.copy()
    PG["f_goal"] = (goals / sg.where(sg > 0)).fillna(1.0).clip(lo, hi)
    PG["f_ast"] = (float(getattr(C, "ASSISTS_PER_GOAL", 1.70)) * goals / sa.where(sa > 0)).fillna(1.0).clip(lo, hi)
    return PG


def run_model(players, mp, schedule, *, current_year, dfo=None, win_probs=None, overrides=None,
              rounds=None, log=print, starting_goalies=None, prev_day_teams=(), goalie_auto_sub=False):
    """players: pelaajien CSV. mp: {'skaters': {vuosi: df}, 'goalies': {...}, 'teams': {...}}.
       schedule: DataFrame(game_id, date, home, away). Palauttaa (per_game, per_round, diag)."""
    win_probs = win_probs or {}
    diag = {"warnings": []}
    pl = players.copy()
    pl["team"] = pl["Club"].map(SRC.team_code_any)
    if "Lineup" not in pl:
        pl["Lineup"] = ""
    pl["posc"] = pl["Position"].map(POS_MAP_CSV)
    pl["is_g"] = pl["posc"] == "G"

    # --- profiilit ---
    sk_frames = [skaters_long(df, y) for y, df in mp["skaters"].items() if df is not None]
    gl_frames = [(df, y) for y, df in mp["goalies"].items() if df is not None]
    tm_frames = [(df, y) for y, df in mp["teams"].items() if df is not None]
    if not sk_frames or not tm_frames:
        raise RuntimeError("MoneyPuckin skaters/teams-dataa ei löytynyt yhdeltäkään kaudelta.")
    toi_mult, diag["athletic"] = {}, {"matched": 0}
    if getattr(C, "USE_ATHLETIC", True):
        import athletic as ATH
        path = ATH.find_file(current_year)
        if path:
            try:
                sk_frames, toi_mult, diag["athletic"] = ATH.adjust(sk_frames, current_year, ATH.load(path),
                                                                   build_skater_profiles, norm_name, log=log)
            except Exception as e:                      # noqa: BLE001
                diag["warnings"].append(f"Athletic-ennusteita ei käytetty ({e})")
    sprof, priors, has_blk = build_skater_profiles(sk_frames, current_year)
    if toi_mult:
        mlt = sprof["pid"].map(toi_mult).fillna(1.0)
        for s_ in SITS:
            sprof[f"toi_prior_{s_}"] = sprof[f"toi_prior_{s_}"] * mlt
    _sanity_check(tm_frames, current_year)
    gprof = build_goalie_profiles(gl_frames, current_year) if gl_frames else None
    ratings, league = build_team_ratings(tm_frames, current_year)
    diag["blocks_from_moneypuck"] = has_blk
    if not has_blk:
        diag["warnings"].append("MoneyPuckin blokkisaraketta ei löytynyt: blokit arvioitu positiokeskiarvoilla.")

    # --- yhdistäminen ---
    sk = pl[~pl["is_g"]].copy()
    sk["pid"], sk["match"] = match_to_profiles(sk, sprof)
    dup = sk[sk["pid"].notna() & sk["pid"].duplicated(keep=False)]
    for pid_, d_ in dup.groupby("pid"):
        diag["warnings"].append("Sama MoneyPuck-pelaaja yhdistyi usealle: " + ", ".join(
            f"{r.FName} {r.Name} ({r.Club})" for r in d_.itertuples()) + " - tarkista nimet/pelipaikat.")
    gl = pl[pl["is_g"]].copy()
    if gprof is not None and len(gl):
        gl["pid"], gl["match"] = match_to_profiles(gl, gprof)
    else:
        gl["pid"], gl["match"] = np.nan, "ei löydy"
    diag["unmatched_skaters"] = sk.loc[sk["match"] == "ei löydy", ["FName", "Name", "Club"]].values.tolist()
    diag["unmatched_goalies"] = gl.loc[gl["match"] == "ei löydy", ["FName", "Name", "Club"]].values.tolist()

    # --- roolit ---
    roles = build_roles(pl, dfo)
    diag["dfo_parse_quality"] = roles.attrs.get("quality", {})
    good = {t: q >= 0.85 for t, q in diag["dfo_parse_quality"].items()}
    for t, q in diag["dfo_parse_quality"].items():
        if q < 0.85:
            diag["warnings"].append(f"DFO {t}: vain {q:.0%} nimistä tunnistettiin; roolit/poissaolot ohitetaan osin.")

    # --- kenttäpelaajien parametrit ---
    P = sk.merge(sprof.drop(columns=["name", "team", "pos"]), on="pid", how="left")
    P.index = sk.index
    P = P.join(roles, on="PlayerID", rsuffix="_r")
    for sit in SITS:
        for fld in ("sog60", "a60", "blk60", "conv"):
            fill = P["posc"].map(lambda p, f=fld, s=sit: priors.get((p, s), {}).get(f, 0.0))
            P[f"{fld}_{sit}"] = P[f"{fld}_{sit}"].fillna(fill)
        P[f"cur_{sit}"] = P[f"toi_cur_{sit}"]
        P[f"prior_{sit}"] = P[f"toi_prior_{sit}"]
    P["gp_r"] = P["gp_r"].fillna(0.0)
    P["gp_cur"] = P["gp_cur"].fillna(0.0)
    P["listed"] = P["listed"].fillna(False).astype(bool)
    P["team_parsed"] = P["team_parsed"].fillna(False).astype(bool)
    P["pp"] = P["pp"].fillna(0)
    P["pk"] = P["pk"].fillna(0)
    P = apply_linemates(P)
    P = apply_line_rates(P)
    rm = calibrate_role_minutes(P) if (dfo and getattr(C, "CALIBRATE_ROLE_MINUTES", True)) else None
    diag["role_minutes"] = rm
    P = P.join(project_toi(P, rm))
    P["avail"] = [availability(r.inj, r.listed, r.team_parsed, False, good.get(r.team, False), r.line, r.pair, r.pp)
                  for r in P.itertuples()]
    ln = P["line"].fillna(0).astype(int)
    P["so_att"] = np.where(P["posc"] == "D", 0.0, ln.map(lambda x: C.SO_ATT.get(x, 0.0)))
    P["role_source"] = np.where(P["team_parsed"] & P["listed"], "DFO", np.where(P["gp_r"] > 0, "historia", "oletus"))

    # --- maalivahtien parametrit ---
    G = gl.copy()
    if gprof is not None:
        G = G.merge(gprof[["pid", "gf", "gp_w", "gp_cur"]], on="pid", how="left")
        G.index = gl.index
    else:
        G["gf"], G["gp_w"], G["gp_cur"] = 1.0, np.nan, 0.0
    G["gf"] = G["gf"].fillna(1.0)
    G["gp_w"] = G["gp_w"].fillna(0.0)
    G = G.join(roles[["g_order", "inj", "team_parsed"]], on="PlayerID")
    tot = G.groupby("team")["gp_w"].transform("sum")
    G["share"] = np.where(tot > 0, G["gp_w"] / tot.where(tot > 0, 1), 0.5)
    if getattr(C, "USE_ATHLETIC", True):                 # Athleticin ennustamat ottelut aloitusosuuteen
        import athletic as ATH
        path = ATH.find_file(current_year)
        if path:
            try:
                G, diag["athletic"]["goalies"] = ATH.blend_goalie_share(G, ATH.load_goalie_gp(path), norm_name)
                if diag["athletic"]["goalies"]:
                    log(f"  Athletic-ennusteet: {diag['athletic']['goalies']} maalivahdin aloitusosuus "
                        f"(paino {getattr(C, 'ATHLETIC_GOALIE_WEIGHT', 0.4):.0%})")
            except Exception as e:                      # noqa: BLE001
                diag["warnings"].append(f"Athletic-maalivahtiennusteita ei käytetty ({e})")
    dfo_p = G["g_order"].map(lambda o: C.DFO_STARTER_P if o == 1 else (1 - C.DFO_STARTER_P) if o == 2 else 0.02)
    G["p_start"] = np.where(G["team_parsed"].fillna(False), C.DFO_BLEND * dfo_p + (1 - C.DFO_BLEND) * G["share"], G["share"])
    G["p_start"] = redistribute_goalie_starts(G)
    # Daily Faceoffin aloittajasivu (vahvistettu / todennäköinen / arvaus)
    G, diag["starting_goalies"] = apply_starting_goalies(G, starting_goalies)

    # --- manuaaliset korjaukset ---
    if overrides is not None and len(overrides):
        ov = overrides.set_index("PlayerID")
        if "availability" in ov:
            m = P["PlayerID"].map(ov["availability"])
            P["avail"] = np.where(m.notna(), m, P["avail"])
        if "p_start" in ov:
            m = G["PlayerID"].map(ov["p_start"])
            G["p_start"] = np.where(m.notna(), m, G["p_start"])

    # --- ottelut ---
    G_mix = G
    if len(schedule) and schedule["date"].nunique() == 1:
        d0 = schedule["date"].iloc[0]
        sg_d0 = d0 if starting_goalies else None
        G_mix = apply_b2b_goalies(G.assign(date=d0), schedule, prev_day_teams, sg_d0)
    ps = G_mix["p_start"].clip(lower=0.0)
    gm = pd.DataFrame({"team": G_mix["team"], "x": ps * G_mix["gf"], "ps": ps}).groupby("team")[["x", "ps"]].sum()
    gmix = (gm["x"] / gm["ps"]).where(gm["ps"] > 0, 1.0).to_dict()
    G["gf_mix"] = G["team"].map(gmix).fillna(1.0)
    spread, spread_n = spread_factor()
    diag["spread"] = (spread, spread_n)
    sides = build_game_sides(schedule, ratings, league, win_probs, gmix=gmix, spread=spread)
    if sides.empty:
        raise RuntimeError("Otteluohjelma on tyhjä valitulle aikavälille.")
    diag["games"] = int(sides["game_id"].nunique())
    hs = sides[sides["home"] == 1]
    diag["games_table"] = pd.DataFrame({
        "date": hs["date"], "home": hs["team"], "away": hs["opp"],
        "lam_home": hs["lam_for"], "lam_away": hs["lam_against"],
        "lam_home_model": hs["lam_for_model"], "lam_away_model": hs["lam_against_model"],
        "p_home_win": hs["p_win"], "p_home_otl": hs["p_otl"], "p_ot": hs["p_tie"],
        "market": hs["external_p"], "total_src": hs["total_src"]}).reset_index(drop=True)
    diag["market_games"] = int(sides.drop_duplicates("game_id")["external_p"].sum())
    diag["market_totals"] = int((sides.drop_duplicates("game_id")["total_src"] == "markkina").sum())

    PG = P.reset_index(drop=True).merge(sides, on="team", how="inner")
    # vastustajan erikoistilanteet: ylivoima-/alivoima-aika ja ylivoiman tehokkuus
    PG["toi_PP_base"] = PG["toi_PP"]
    PG["toi_PP"] = PG["toi_PP"] * PG["f_pptime"]
    PG["toi_SH_base"] = PG["toi_SH"]
    PG["toi_SH"] = PG["toi_SH"] * PG["f_shtime"]
    PG["a60_PP"] = PG["a60_PP"] * PG["f_ppq"]
    PG["conv_PP"] = PG["conv_PP"] * PG["f_ppq"]
    ak, ak_n, ak_b = assist_stretch()
    diag["assist_stretch"] = (ak, ak_n, ak_b)
    PG = apply_assist_stretch(PG, ak)
    if getattr(C, "TEAM_POINTS_NORMALIZE", True):
        PG = normalize_team_points(PG)
        u = PG.drop_duplicates(["team", "game_id"])
        diag["team_points"] = {"goal": float(u["f_goal"].mean()), "ast": float(u["f_ast"].mean())}
        log(f"  Joukkueen maali-/syöttösummat: pelaajien maaliodotukset x{u['f_goal'].mean():.2f}, "
            f"syötöt x{u['f_ast'].mean():.2f} (keskimäärin)")
    dkg, dka, dk_n, dk_r = defender_calibration()
    diag["defender_calibration"] = (dkg, dka, dk_n, dk_r)
    PG = apply_defender_calibration(PG, dkg, dka)
    exp_s = SC.skater_expectation(PG)
    # seurantaan: syöttöodotus ennen syöttöjen venytystä ja puolustajien kalibrointia
    exp_s["pts_assists_raw"] = exp_s["pts_assists"] / (PG["ast_k"].where(PG["ast_k"] > 0, 1.0) * PG["def_ka"])
    exp_s["def_kg"], exp_s["def_ka"] = PG["def_kg"], PG["def_ka"]
    sk_out = pd.concat([PG[["PlayerID", "Name", "FName", "Club", "Position", "Price", "Lineup", "date", "opp", "home",
                            "avail", "match", "role_source", "p_win", "gp_r", "line", "pair", "pp", "pk", "toi_ES",
                            "toi_PP_base", "toi_SH_base", "f_pptime", "f_ppq", "mate_ES", "mate_PP"]], exp_s], axis=1)
    sk_out["p_start"] = np.nan
    sk_out["nhl_id"] = PG["pid"].values                      # NHL:n pelaajatunnus (MoneyPuck), seurantaa varten
    if "birth_year" in PG:
        sk_out["birth_year"] = PG["birth_year"].values

    GG = G.reset_index(drop=True).merge(sides, on="team", how="inner")
    sg_date = min(schedule["date"]) if starting_goalies else None
    GG = apply_b2b_goalies(GG, schedule, prev_day_teams, sg_date)
    # Ehdollisena sille, että TÄMÄ maalivahti aloittaa: ottelun luvut on laskettu joukkueen odotetulla
    # maalivahdilla (gf_mix), joten korjataan suhteella gf / gf_mix. Voitto ja jatkoaika lasketaan uudelleen.
    w_g = float(getattr(C, "GOALIE_Q_WEIGHT", 1.0))
    GG["g_ratio"] = (GG["gf"] / GG["gf_mix"].where(GG["gf_mix"] > 0, 1.0)) ** w_g
    GG["lam_against"] = GG["lam_against"] * GG["g_ratio"]
    pw, pl = [], []
    for r in GG.itertuples():
        gp_ = SC.game_probs(r.lam_for, r.lam_against) if r.home else SC.game_probs(r.lam_against, r.lam_for)
        k = "home" if r.home else "away"
        pw.append(gp_[f"p_{k}_win"]); pl.append(gp_[f"p_{k}_otl"])
    GG["p_win"], GG["p_otl"] = pw, pl
    # päästetyt: normaaliaika + jatkoajalla ratkeava tappio (voittolaukauskilpailun maalit eivät ole päästettyjä)
    GG["mu_ga"] = GG["lam_against"] + GG["p_otl"] * float(getattr(C, "OT_GOAL_SHARE", 0.6))
    exp_g = SC.goalie_expectation(GG)
    gl_out = pd.concat([GG[["PlayerID", "Name", "FName", "Club", "Position", "Price", "Lineup", "date", "opp", "home",
                            "match", "p_start", "p_win", "gp_w", "mu_sa", "gf", "g_ratio", "b2b"]].rename(columns={"gp_w": "gp_r"}),
                        exp_g.drop(columns=["mu_ga"])], axis=1)
    gl_out["mu_ga"] = GG["mu_ga"]
    gl_out["avail"] = GG["p_start"]
    gl_out["role_source"] = np.where(GG["team_parsed"].fillna(False), "DFO", "historia")
    gl_out["nhl_id"] = GG["pid"].values
    if goalie_auto_sub:
        gl_out = apply_goalie_auto_sub(gl_out)
        diag["goalie_auto_sub"] = int(gl_out["g_pick"].sum())

    per_game = pd.concat([sk_out, gl_out], ignore_index=True)
    per_game["round"] = 1
    if rounds is not None and len(rounds):
        per_game["round"] = np.nan
        for r in rounds.itertuples():
            m = (per_game["date"] >= r.start) & (per_game["date"] <= r.end)
            per_game.loc[m, "round"] = r.round
        per_game = per_game.dropna(subset=["round"])

    per_game["opp_str"] = np.where(per_game["home"] == 1, "vs ", "@ ") + per_game["opp"].astype(str)
    per_round = (per_game.groupby(["round", "PlayerID"], as_index=False)
                 .agg(Name=("Name", "first"), FName=("FName", "first"), Club=("Club", "first"),
                      Position=("Position", "first"), Price=("Price", "first"), games=("date", "count"),
                      e_pts=("e_pts", "sum"), avail=("avail", "mean"), match=("match", "first"),
                      role_source=("role_source", "first"), csv_status=("Lineup", "first"),
                      line=("line", "first"), pair=("pair", "first"), pp=("pp", "first"), toi_ES=("toi_ES", "mean"),
                      toi_PP=("toi_PP_base", "mean"),
                      toi_SH=("toi_SH_base", "mean"), p_start=("p_start", "mean"),
                      opp=("opp_str", lambda x: ", ".join(x)), p_win=("p_win", "mean"), first_date=("date", "min"),
                      mu_sa=("mu_sa", "mean"), mu_sv=("mu_sv", "mean"), mu_ga=("mu_ga", "mean"),
                      p_saves35=("p_saves35", "mean"), p_shutout=("p_shutout", "mean"), g_quality=("gf", "mean"),
                      e_pts_if_starts=("e_pts_if_starts", lambda x: x.sum(min_count=1)),
                      mate_ES=("mate_ES", "mean"), mate_PP=("mate_PP", "mean")))
    if "g_pick" in per_game:                                 # vaihtosääntö: joukkueen maalivahtivuoron arvo
        gp = per_game.groupby(["round", "PlayerID"])[["g_pick", "e_pts_own"]].agg({"g_pick": "max", "e_pts_own": "sum"})
        per_round = per_round.merge(gp.reset_index(), on=["round", "PlayerID"], how="left")
    per_round["e_pts_per_game"] = per_round["e_pts"] / per_round["games"]
    per_round["e_pts_per_price"] = per_round["e_pts"] / per_round["Price"]
    per_round = per_round.sort_values(["round", "e_pts"], ascending=[True, False]).reset_index(drop=True)
    per_round["rank_round"] = per_round.groupby("round")["e_pts"].rank(ascending=False, method="first").astype(int)
    per_round["rank_pos"] = per_round.groupby(["round", "Position"])["e_pts"].rank(ascending=False, method="first").astype(int)
    return per_game, per_round, diag


# ===========================================================================
# Komentorivi
# ===========================================================================
def _read_win_probs(path):
    if not path:
        return {}
    df = pd.read_csv(path, encoding="utf-8-sig")
    out = {}
    for r in df.itertuples():
        p = float(r.p_home)
        p = p / 100.0 if p > 1 else p
        v = {"p_home": p}
        line, po = getattr(r, "total_line", None), getattr(r, "p_over", None)
        if line is not None and po is not None and pd.notna(line) and pd.notna(po):
            v["line"], v["p_over"] = float(line), float(po)
        out[(pd.to_datetime(r.date).date(), SRC.canon_team(r.home), SRC.canon_team(r.away))] = v
    return out


def _read_rounds(path, start, end):
    if not path:
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["start"] = pd.to_datetime(df["start"]).dt.date
    df["end"] = pd.to_datetime(df["end"]).dt.date
    return df


def check_sources(year, cache):
    ok = True
    for kind in ("skaters", "goalies", "teams"):
        try:
            df = SRC.load_moneypuck(kind, year, cache)
            if df is None:
                print(f"[--] MoneyPuck {kind} {year}: ei vielä saatavilla (404) - käytetään aiempia kausia")
            else:
                aliases = {"skaters": SK_ALIASES, "goalies": GL_ALIASES, "teams": TM_ALIASES}[kind]
                low = {c.lower() for c in df.columns}
                missing = [k for k, c in aliases.items() if not any(a.lower() in low for a in c)]
                print(f"[OK] MoneyPuck {kind} {year}: {len(df)} riviä; puuttuvat sarakkeet: {missing or '-'}")
        except Exception as e:                   # noqa: BLE001
            ok = False
            print(f"[!!] MoneyPuck {kind} {year}: {e}")
    try:
        s = SRC.load_schedule(SRC.nhl_today(), SRC.nhl_today() + dt.timedelta(days=6), cache)
        print(f"[OK] NHL-otteluohjelma: {len(s)} ottelua seuraavan 7 pv aikana")
    except Exception as e:                       # noqa: BLE001
        ok = False
        print(f"[!!] NHL-otteluohjelma: {e}")
    try:
        d, errs = SRC.fetch_dfo(["EDM", "BOS"], cache, delay=1.0)
        print(f"[{'OK' if len(d) == 2 else '--'}] Daily Faceoff (EDM, BOS): jäsennetty {len(d)}/2; virheet: {errs or '-'}")
    except Exception as e:                       # noqa: BLE001
        print(f"[--] Daily Faceoff: {e}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="NHL Fantasy -pisteodottamat")
    ap.add_argument("--players", help="Fantasy-pelaajien CSV")
    ap.add_argument("--start", help="Alkupäivä YYYY-MM-DD (oletus: NHL:n pelipäivä itärannikon ajassa)")
    ap.add_argument("--end", help="Loppupäivä YYYY-MM-DD (oletus: start + --days - 1)")
    ap.add_argument("--days", type=int, default=7, help="Päiviä alkupäivästä, jos --end puuttuu (päivittäisfantasy: 1)")
    ap.add_argument("--config", help="Lisäasetukset, jotka ylikirjoittavat config.py:n (esim. config_daily.py: oma pisteytys)")
    ap.add_argument("--rounds", help="CSV: round,start,end (jos kierrokset eivät ole viikkoja)")
    ap.add_argument("--win-probs", help="CSV: date,home,away,p_home (esim. MoneyPuckin ennusteista käsin)")
    ap.add_argument("--overrides", help="CSV: PlayerID,availability,p_start (vahvistetut aloittajat, vammat)")
    ap.add_argument("--no-dfo", action="store_true", help="Älä hae Daily Faceoffia")
    ap.add_argument("--goalie-auto-sub", action="store_true",
                    help="Dailyn maalivahtisääntö: aloittamaton maalivahti vaihtuu joukkuekaveriin (pois: GOALIE_AUTO_SUB = False)")
    ap.add_argument("--no-starters", action="store_true",
                    help="Älä hae Daily Faceoffin aloittavia maalivahteja (haetaan vain yhden päivän ajoissa)")
    ap.add_argument("--season", type=int, help="Kauden aloitusvuosi (oletus: päätellään päivästä)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--xlsx", action="store_true", help="Kirjoita myös Excel-tiedosto")
    ap.add_argument("--check-sources", action="store_true", help="Testaa datalähteet ja poistu")
    a = ap.parse_args(argv)

    today = SRC.nhl_today()                       # NHL:n pelipäivä (itärannikon aika), ei koneen päivämäärä
    year = a.season or SRC.season_start_year(today)
    if a.check_sources:
        sys.exit(0 if check_sources(year, a.cache) else 1)
    if not a.players:
        ap.error("--players vaaditaan")

    start = dt.date.fromisoformat(a.start) if a.start else today
    end = dt.date.fromisoformat(a.end) if a.end else start + dt.timedelta(days=max(1, a.days) - 1)
    if a.config:
        print(f"  Lisäasetukset {a.config}: {', '.join(apply_config(a.config))}")

    print(f"Kausi {year}-{str(year + 1)[2:]}, ajanjakso {start} – {end}")
    schedule = SRC.load_schedule(start, end, a.cache)
    print(f"  Otteluita: {len(schedule)}")
    if a.players.strip().lower() == "auto":
        sched_teams = sorted(set(schedule["home"]) | set(schedule["away"])) if len(schedule) else []
        players, rerrs = SRC.fetch_nhl_rosters(sched_teams, a.cache)
        print(f"  NHL API -kokoonpanot ({len(sched_teams)} joukkuetta): {len(players)} pelaajaa")
        for t, e in rerrs:
            print(f"    ! {t}: {e}")
        if rerrs and os.path.exists("players_monthly.csv"):
            fb, _ = load_players("players_monthly.csv")
            miss_t = {SRC.canon_team(t) for t, _ in rerrs}
            fb = fb[fb["Club"].map(SRC.team_code_any).isin(miss_t)]
            if len(fb):
                players = pd.concat([players, fb], ignore_index=True)
                print(f"  Varalista (players_monthly.csv) täydensi {len(fb)} pelaajaa")
        if not len(players):
            sys.exit("NHL API -kokoonpanoja ei saatu eikä varalistaa löytynyt.")
    else:
        players, pwarn = load_players(a.players)
        print(f"  Pelaajatiedosto {a.players}: {len(players)} pelaajaa")
        for w in pwarn:
            print("  !", w)

    mp = {}
    for kind in ("skaters", "goalies", "teams"):
        mp[kind] = {}
        for y in (year, year - 1, year - 2):
            mp[kind][y] = SRC.load_moneypuck(kind, y, a.cache)
            print(f"  MoneyPuck {kind} {y}: {'ok' if mp[kind][y] is not None else 'ei saatavilla'}")
    prev_teams = set()
    try:                                        # edellisen päivän ottelut: back-to-back-maalivahdit
        y = start - dt.timedelta(days=1)
        ps_ = SRC.load_schedule(y, y, a.cache)
        prev_teams = set(ps_["home"]) | set(ps_["away"]) if len(ps_) else set()
    except Exception as e:                      # noqa: BLE001
        print(f"  ! Edellisen päivän otteluohjelmaa ei saatu ({e}); B2B-tieto vain jakson sisältä")
    dfo = None
    if not a.no_dfo:
        teams = set(schedule["home"]) | set(schedule["away"])
        dfo, errs = SRC.fetch_dfo(teams, a.cache)
        print(f"  Daily Faceoff: {len(dfo)}/{len(teams)} joukkuetta jäsennetty")
        for t, e in errs:
            print(f"    ! {t}: {e}")
    sg = None
    if not a.no_dfo and not a.no_starters and start == end:
        try:
            sg = SRC.fetch_starting_goalies(start, a.cache)
            cnt = pd.Series(list(sg.values())).value_counts().to_dict() if sg else {}
            print(f"  Aloittavat maalivahdit (Daily Faceoff {start}): " +
                  (", ".join(f"{k} {v}" for k, v in cnt.items()) if cnt else "ei tietoa (sivun rakennetta ei tunnistettu)"))
        except Exception as e:                   # noqa: BLE001
            print(f"  ! Aloittavien maalivahtien haku epäonnistui: {e}")
    overrides = pd.read_csv(a.overrides, encoding="utf-8-sig") if a.overrides and os.path.exists(a.overrides) else None
    if overrides is not None and "date" in overrides:              # vain ajon ensimmäisen päivän rivit
        overrides = overrides[overrides["date"].astype(str) == start.isoformat()]
    if overrides is not None and len(overrides):
        print(f"  Käsin korjattu ({a.overrides}): {len(overrides)} pelaajaa")
    per_game, per_round, diag = run_model(
        players, mp, schedule, current_year=year, dfo=dfo, win_probs=_read_win_probs(a.win_probs),
        overrides=overrides, rounds=_read_rounds(a.rounds, start, end), starting_goalies=sg,
        prev_day_teams=prev_teams, goalie_auto_sub=a.goalie_auto_sub and bool(getattr(C, "GOALIE_AUTO_SUB", True)))
    slate = slate_label(schedule, set(players["Club"].map(SRC.team_code_any))) if start == end else ""
    per_game["slate"] = slate
    if slate:
        n_cov = int((schedule["home"].isin(set(per_game["Club"].map(SRC.team_code_any))) |
                     schedule["away"].isin(set(per_game["Club"].map(SRC.team_code_any)))).sum())
        print(f"  Pelaajalista kattaa {n_cov}/{len(schedule)} ottelua: daily-erä '{slate}' (seuranta pitää erät erillään)")
    if "goalie_auto_sub" in diag:
        print(f"  Maalivahdit: vaihtosääntö käytössä, arvona joukkueen maalivahtivuoro ({diag['goalie_auto_sub']} joukkuetta)")
    if sg:
        hits = diag.get("starting_goalies", {})
        print(f"  Aloittajatieto yhdistetty {len(hits)}/{len(sg)} maalivahtiin")

    out = Path(a.out)
    (out / "history").mkdir(parents=True, exist_ok=True)
    pr = per_round.copy()
    num = pr.select_dtypes("number").columns.difference(["PlayerID", "round", "games", "rank_round", "rank_pos"])
    pr[num] = pr[num].round(2)
    pg = per_game.copy()
    pg_num = pg.select_dtypes("number").columns.difference(["PlayerID", "round", "home", "nhl_id", "birth_year"])
    pg[pg_num] = pg[pg_num].round(3)
    pr.to_csv(out / "expected_points_rounds.csv", index=False, encoding="utf-8-sig")
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")      # useampi ajo päivässä (aamu / ennen lukitusta) säilyy
    pr.to_csv(out / "history" / f"expected_points_{stamp}.csv", index=False, encoding="utf-8-sig")
    pg.to_csv(out / "expected_points_per_game.csv", index=False, encoding="utf-8-sig")
    gt = diag.get("games_table")
    if gt is not None:
        if "start_utc" in schedule:                          # aloitusaika (monthly-sivun vaihtojen takaraja)
            st = schedule[["date", "home", "away", "start_utc"]]
            gt = gt.merge(st, on=["date", "home", "away"], how="left")
        gt.round(4).to_csv(out / "expected_games.csv", index=False, encoding="utf-8-sig")
        try:
            record_market_games(gt)                           # markkina vs. malli -vertailu (spread_factor)
        except Exception as e:                                # noqa: BLE001
            print(f"  ! Markkinavertailua ei tallennettu ({e})")
    if a.xlsx:
        with pd.ExcelWriter(out / "expected_points.xlsx") as xw:
            pr.to_excel(xw, sheet_name="kierrokset", index=False)
            pg.to_excel(xw, sheet_name="ottelut", index=False)
    print(f"\nKirjoitettu: {out / 'expected_points_rounds.csv'}")
    rm = diag.get("role_minutes")
    if rm:
        f = lambda t: " / ".join(f"{t[k]:.1f}" for k in sorted(t, key=lambda x: (x == 0, x)))
        print(f"  Kalibroidut roolit (min/ottelu): F tasakenttä {f(rm[('ES', 'F')])}; D {f(rm[('ES', 'D')])}; "
              f"ylivoima F 1./2./molemmat/ei {f(rm[('PP', 'F')])}")
    if a.win_probs:
        try:
            lu = pd.to_datetime(pd.read_csv(a.win_probs, encoding="utf-8-sig")["last_update"], utc=True, errors="coerce").max()
            age = (pd.Timestamp.now(tz="UTC") - lu).total_seconds() / 3600 if pd.notna(lu) else None
        except Exception:                        # noqa: BLE001
            age = None
        if age is not None and age > 6:
            print(f"  ! Kertoimet ovat {age:.0f} tuntia vanhoja ({a.win_probs}). Uudet haetaan vain, jos ODDS_API_KEY on asetettu.")
        print(f"  Markkinan voittotodennäköisyys käytössä: {diag['market_games']}/{diag['games']} ottelulle")
        print(f"  Markkinan maalimäärälinja käytössä: {diag.get('market_totals', 0)}/{diag['games']} ottelulle")
        if diag["market_games"] == 0:
            print("  ! Yhtään ottelua ei yhdistynyt win_probs-tiedostoon (tarkista päivämäärät ja joukkuekoodit)")
    sp = diag.get("spread")
    if sp and sp[0] < 1.0 and diag["market_games"] < diag["games"]:
        src = f"{sp[1]} markkinaottelusta + ennakkoarvo" if sp[1] is not None else "config.SPREAD_SHRINK"
        print(f"  Kertoimettomat ottelut ({diag['games'] - diag['market_games']}): joukkue-erot x{sp[0]:.2f} ({src})")
    ak = diag.get("assist_stretch")
    if ak and ak[0] != 1.0:
        src = (f"seuranta: {ak[1]} iltaa, mitattu {ak[2]:.2f}" if ak[2] is not None else "config.ASSIST_STRETCH")
        print(f"  Syöttöjen kalibrointi: erot keskiarvosta x{ak[0]:.2f} ({src})")
    dk = diag.get("defender_calibration")
    if dk and (dk[0] != 1.0 or dk[1] != 1.0):
        src = (f"seuranta: {dk[2]} iltaa, mitattu maalit {dk[3][0]:.2f} / syötöt {dk[3][1]:.2f}" if dk[3] is not None
               else "config.DEF_CALIB")
        print(f"  Puolustajien kalibrointi: maalit x{dk[0]:.2f}, syötöt x{dk[1]:.2f} ({src})")
    for k in ("unmatched_skaters", "unmatched_goalies"):
        if diag[k]:
            print(f"  Ei löytynyt MoneyPuckista ({k}): {len(diag[k])} (käytetään positiokeskiarvoja)")
    for w in diag["warnings"]:
        print("  !", w)
    top = pr[pr["round"] == pr["round"].min()].head(10)
    print("\nTop 10:\n", top[["Name", "Club", "Position", "Price", "games", "e_pts", "e_pts_per_price"]].to_string(index=False))


if __name__ == "__main__":
    main()
