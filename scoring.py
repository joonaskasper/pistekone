"""
Laskentaydin: pistemallin matematiikka ilman verkkoyhteyksiä tai tiedostoja.
Kaikki funktiot ottavat numpy-taulukoita tai pandas-sarakkeita (vektorisoitu).
"""
import numpy as np
import pandas as pd

import config as C


# ---------------------------------------------------------------------------
# Jakaumien häntätodennäköisyydet P(X >= k) ilman scipyä
# ---------------------------------------------------------------------------
def _pois_lt(k, mu):
    mu = np.asarray(mu, dtype=float)
    p = np.exp(-mu)
    tot = np.zeros_like(mu)
    for j in range(int(k)):
        tot = tot + p
        p = p * mu / (j + 1)
    return tot


def _nb_lt(k, mu, r):
    mu = np.asarray(mu, dtype=float)
    p = (r / (r + mu)) ** r
    ratio = mu / (r + mu)
    tot = np.zeros_like(mu)
    for j in range(int(k)):
        tot = tot + p
        p = p * (j + r) / (j + 1) * ratio
    return tot


def tail_ge_poisson(k, mu):
    return np.clip(1.0 - _pois_lt(k, mu), 0.0, 1.0)


def tail_ge_nb(k, mu, r):
    return np.clip(1.0 - _nb_lt(k, mu, r), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Ottelumalli: Poisson-maalit + jatkoaika -> voittotodennäköisyydet
# ---------------------------------------------------------------------------
def _pois_pmf_vec(mu, gmax):
    p = np.empty(gmax + 1)
    p[0] = np.exp(-mu)
    for k in range(1, gmax + 1):
        p[k] = p[k - 1] * mu / k
    return p


def score_matrix(lam_home, lam_away, gmax=16):
    """Normaaliajan lopputulosten todennäköisyydet (koti x vieras), tasapelejä korostettuna."""
    ph = _pois_pmf_vec(lam_home, gmax)
    pa = _pois_pmf_vec(lam_away, gmax)
    m = np.outer(ph, pa)
    idx = np.arange(gmax + 1)
    m[idx, idx] *= C.TIE_INFLATION        # tasapelien (-> jatkoaika) todellinen osuus on Poissonia suurempi
    return m / m.sum()


def p_total_over(lam_home, lam_away, line, gmax=16):
    """P(lopullinen maalimäärä > line | ei push). Lopullinen = normaaliaika + 1, jos tasan (jatkoaika/vl-kilpailu
    lisää voittomaalin, kuten vedonlyönnin maalimäärissä)."""
    m = score_matrix(lam_home, lam_away, gmax)
    i, j = np.indices(m.shape)
    tot = i + j + (i == j)
    over, under = m[tot > line].sum(), m[tot < line].sum()
    return over / (over + under) if over + under > 0 else 0.5


def total_from_line(line, p_over, share=0.5, iters=60):
    """Muuntaa maalimäärälinjan (esim. 6.5, P(yli) = 0.47) odotetuksi normaaliajan maalimääräksi (koti + vieras)."""
    lo, hi = 1.5, 14.0
    target = float(np.clip(p_over, 0.02, 0.98))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if p_total_over(mid * share, mid * (1 - share), line) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def game_probs(lam_home, lam_away, gmax=16):
    """Palauttaa sanakirjan: kotivoitto, vierasvoitto, jatkoaikatappiot, tasapeli normaaliajan jälkeen."""
    m = score_matrix(lam_home, lam_away, gmax)
    p_home_reg = np.tril(m, -1).sum()    # koti > vieras
    p_away_reg = np.triu(m, 1).sum()
    p_tie = np.trace(m)
    share = lam_home / (lam_home + lam_away)
    q = 0.5 + C.OT_WEIGHT * (share - 0.5)       # P(koti voittaa jatkoajalla | tasapeli)
    return {
        "p_home_win": p_home_reg + p_tie * q,
        "p_away_win": p_away_reg + p_tie * (1 - q),
        "p_home_otl": p_tie * (1 - q),
        "p_away_otl": p_tie * q,
        "p_tie": p_tie,
    }


def calibrate_split(total, p_home_target, iters=50):
    """Jakaa kokonaismaaliodottaman (total) kodin ja vieraan kesken niin, että
    kodin voittotodennäköisyys (jatkoaika mukaan) vastaa annettua arvoa."""
    lo, hi = 0.15, 0.85
    target = float(np.clip(p_home_target, 0.03, 0.97))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p = game_probs(total * mid, total * (1 - mid))["p_home_win"]
        if p < target:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    return total * s, total * (1 - s)


# ---------------------------------------------------------------------------
# Kenttäpelaajan odotetut pisteet / ottelu
# ---------------------------------------------------------------------------
SITS = ("ES", "PP", "SH")


def skater_expectation(d, S=None):
    """d: DataFrame, jossa sarakkeet
       toi_{ES,PP,SH} (min), sog60_*, conv_*, a60_*, blk60_*,
       f_score, f_sog, f_blk, p_so, so_att, avail.
       Palauttaa DataFrame: odotusarvot, todennäköisyydet ja pistekomponentit."""
    S = S or C.SCORING
    out = pd.DataFrame(index=d.index)
    h = {s: d[f"toi_{s}"] / 60.0 for s in SITS}

    mu_sog_b = sum(d[f"sog60_{s}"] * h[s] for s in SITS)
    mu_g_b = sum(d[f"sog60_{s}"] * d[f"conv_{s}"] * h[s] for s in SITS)
    mu_a_b = sum(d[f"a60_{s}"] * h[s] for s in SITS)
    mu_blk_b = sum(d[f"blk60_{s}"] * h[s] for s in SITS)
    mu_shp_b = (d["sog60_SH"] * d["conv_SH"] + d["a60_SH"]) * h["SH"]

    fg = d["f_goal"] if "f_goal" in d else 1.0           # joukkueen summan normalisointi (model.normalize_team_points)
    fa = d["f_ast"] if "f_ast" in d else 1.0
    out["mu_g"] = mu_g_b * d["f_score"] * fg
    out["mu_a"] = mu_a_b * d["f_score"] * fa
    out["mu_shp"] = mu_shp_b * d["f_score"]
    out["mu_sog"] = mu_sog_b * d["f_sog"]
    out["mu_blk"] = mu_blk_b * d["f_blk"]
    out["mu_pts"] = out["mu_g"] + out["mu_a"]
    out["mu_so_goals"] = d["p_so"] * d["so_att"] * C.SO_CONV

    out["p_sog5"] = tail_ge_nb(5, out["mu_sog"], C.SOG_R)
    out["p_blk3"] = tail_ge_nb(3, out["mu_blk"], C.BLK_R)
    out["p_pts3"] = tail_ge_nb(3, out["mu_pts"], C.PTS_R)
    out["p_hat"] = tail_ge_poisson(3, out["mu_g"])

    out["pts_goals"] = S["goal"] * out["mu_g"]
    out["pts_assists"] = S["assist"] * out["mu_a"]
    out["pts_sh"] = S["sh_point_bonus"] * out["mu_shp"]
    out["pts_shots"] = S["shot_on_goal"] * out["mu_sog"]
    out["pts_blocks"] = S["blocked_shot"] * out["mu_blk"]
    out["pts_so"] = S["shootout_goal"] * out["mu_so_goals"]
    out["pts_bonus"] = (S["shots_5plus_bonus"] * out["p_sog5"]
                        + S["blocks_3plus_bonus"] * out["p_blk3"]
                        + S["points_3plus_bonus"] * out["p_pts3"]
                        + S["hat_trick_bonus"] * out["p_hat"])
    comp = ["pts_goals", "pts_assists", "pts_sh", "pts_shots", "pts_blocks", "pts_so", "pts_bonus"]
    out["e_pts_if_plays"] = out[comp].sum(axis=1)
    out["e_pts"] = out["e_pts_if_plays"] * d["avail"]
    return out


# ---------------------------------------------------------------------------
# Maalivahdin odotetut pisteet / ottelu
# ---------------------------------------------------------------------------
def goalie_play_share(mu_ga):
    """Maalivahdin peliaikaosuus: selvä altavastaaja (korkea mu_ga) vedetään vaihtoon / 6v5-tilanteeseen useammin.
    Muutos alkaa vasta kynnyksen GOALIE_PULL_GA0 (oletus 3.0) yläpuolella, joten normaalit/suosikkivahdit säilyvät."""
    base = float(getattr(C, "GOALIE_PLAY_SHARE", 0.965))
    slope = float(getattr(C, "GOALIE_PULL_SLOPE", 0.055))
    ga0 = float(getattr(C, "GOALIE_PULL_GA0", 3.0))
    if slope <= 0:
        return np.full_like(np.asarray(mu_ga, dtype=float), base)
    excess = np.maximum(np.asarray(mu_ga, dtype=float) - ga0, 0.0)
    return np.clip(base - slope * excess, max(0.85, base - 0.06), base)


def goalie_expectation(d, S=None):
    """d: sarakkeet p_start, p_win, p_otl (joukkueen todennäköisyydet),
       mu_ga (odotetut päästetyt maalit), mu_sa (odotetut laukaukset vastaan)."""
    S = S or C.SCORING
    out = pd.DataFrame(index=d.index)
    base_ps = float(getattr(C, "GOALIE_PLAY_SHARE", 0.965))
    mu_ga = d["mu_ga"]
    play_share = goalie_play_share(mu_ga)
    stay_ratio = play_share / max(base_ps, 1e-6)
    mu_net = mu_ga * (1.0 - C.ENG_SHARE)                   # tyhjät maalit eivät riko maalivahdin nollapeliä
    mu_ga_net = mu_net * play_share
    mu_sa_net = d["mu_sa"] * play_share
    mu_sv = (mu_sa_net - mu_ga_net).clip(lower=0.5)

    out["p_win_credit"] = d["p_win"] * C.WIN_CREDIT * stay_ratio
    out["p_saves35"] = tail_ge_nb(35, mu_sv, C.SV_R)
    out["p_shutout"] = (C.GA_R / (C.GA_R + mu_net)) ** C.GA_R * (C.FULL_GAME_PROB * stay_ratio)

    out["pts_win"] = S["g_win"] * out["p_win_credit"]
    out["pts_otl"] = S["g_otl"] * d["p_otl"]
    out["pts_ga"] = S["g_goal_against"] * mu_ga_net
    out["pts_saves"] = S["g_save"] * mu_sv
    out["pts_bonus"] = S["g_saves_35plus_bonus"] * out["p_saves35"] + S["g_shutout"] * out["p_shutout"]
    comp = ["pts_win", "pts_otl", "pts_ga", "pts_saves", "pts_bonus"]
    out["e_pts_if_starts"] = out[comp].sum(axis=1)
    out["e_pts"] = out["e_pts_if_starts"] * d["p_start"]
    out["mu_ga"] = mu_ga
    out["mu_sv"] = mu_sv
    return out
