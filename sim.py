"""
Illan simulointi: jokainen ottelu arvotaan monta kertaa (oletus 10 000), ja jokaisessa simulaatiossa lasketaan
jokaisen pelaajan fantasypisteet. Toisin kuin pelkkä odotusarvo, simulaatio näyttää pisteiden hajonnan ja sen,
ketkä onnistuvat samana iltana yhdessä (ketjukaverit, saman joukkueen maalivahti ja hyökkääjät).

Simulaation kulku (ottelu kerrallaan):
  1. Kuka pelaa (pelaamisen todennäköisyys) ja kuka aloittaa maalissa (aloitustodennäköisyys).
  2. Joukkueiden maalit varsinaisella peliajalla mallin odotetuista maaleista (markkinaan sovitettu), aloittavan
     maalivahdin tasolla korjattuna; tasapelit korostettuna kuten mallissa. Jatkoaika / voittolaukauskilpailu.
  3. Jokaiselle maalille tekijä (pelaajan maaliodotuksen osuus) ja 0-2 syöttäjää; samasta ketjusta, parista tai
     ylivoimakentästä olevat saavat syötön todennäköisemmin -> ketjukavereiden pisteet korreloivat. Tasakentällä
     muiden ketjujen hyökkääjät (hyökkääjän maalissa) ja muiden parien puolustajat (puolustajan maalissa) saavat
     pienen painon, koska he eivät ole jäällä. Painot on sovitettu seurannan toteumiin (28.11.2026, 29 iltaa,
     maalit + syötöt, toteuma vs simulointi): sama ketju + sama YV +0,45 / +0,45, sama ketju eri YV +0,27 / +0,30,
     hyökkääjä + puolustaja samassa YV:ssä +0,20 / +0,21, hyökkääjä + puolustaja muuten +0,08 / +0,09, sama pari
     +0,15 / +0,10, muut joukkuekaverit +0,03 / +0,05 (ennen +0,08).
  4. Laukaukset (maalit + muut laukaukset, joukkueen pelitempo yhteinen), blokit.
  5. Maalivahdille voitto/jatkoaikatappio, päästetyt, torjunnat (vastustajan laukauksista), bonukset.
Pisteytys on sama kuin mallissa ja seurannassa (config.SCORING).

Käyttö: python sim.py [--dir output_daily] [--n 10000]   (tulostaa simuloidut keskiarvot vs. mallin odotukset)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

import config as C
import scoring as SC
import sources as SRC

HERE = os.path.dirname(os.path.abspath(__file__))

# Syöttäjän painon lisäys (paino x (1 + lisäys)), kun syöttäjä on maalintekijän kanssa samassa yksikössä.
# Sovitettu seurannan korrelaatioihin 28.11.2026 (ennen 10.11: FF 7, DD 2,5, ei OTHER-kerrointa);
# config: SIM_ASSIST_FF / _DD / _FD / _PP / SIM_OTHER_SAMEPOS.
B_FF = 2.0                  # hyökkääjä - hyökkääjä samassa ketjussa (tasakenttämaali)
B_DD = 0.5                  # puolustaja - puolustaja samassa parissa
B_FD = 0.0                  # hyökkääjä ketjussa k - puolustaja parissa k (numerot eivät vastaa toisiaan)
B_PP = 25.0                 # sama ylivoimakenttä (ylivoimamaali)
OTHER_SAMEPOS = 0.2         # tasakenttämaali: saman pelipaikan pelaaja toisesta ketjusta / parista (paino x 0,2)
PP_GOAL_SHARE = 0.2         # osuus maaleista ylivoimalla (silloin "sama kenttä" = sama YV-kenttä)
PACE_K = 40.0               # joukkueen pelitempon hajonta (gamma, keskiarvo 1): laukaukset korreloivat
P_NO_ASSIST = 0.06          # maaleista ilman syöttöä
ASSISTS_PER_GOAL = 1.7      # syöttöjä maalia kohden koko joukkueessa (mallin oletus; config SIM_ASSISTS_PER_GOAL)


def _assist_weights(av, mg, ma, line, unit, pp, p_listed, full_apg, bff, bdd, bfd, bpp, oth, pp_share, n_iter=8):
    """Tasapainottaa syöttäjäpainot niin, että ketju-/YV-korrelaatiot säilyvät mutta jokaisen pelaajan
    simuloitu syöttökeskiarvo vastaa mallin avail * mu_a -odotusta (poistaa pelipaikka-/tähtivääristymän)."""
    m = len(av)
    if m <= 1 or ma.sum() <= 0 or (av * mg).sum() <= 0:
        return ma.copy()
    p_sc = (av * mg) / (av * mg).sum()
    target = av * ma
    if target.sum() <= 0:
        return ma.copy()
    target = target / target.sum()
    fw = line > 0
    same_es = (unit[None, :] == unit[:, None]) & (unit[:, None] > 0)
    same_pp = ((pp[None, :] == pp[:, None]) | (pp[None, :] == 3) | (pp[:, None] == 3)) & (pp[None, :] > 0) & (pp[:, None] > 0)
    kind = np.where(fw[:, None] & fw[None, :], bff, np.where(~fw[:, None] & ~fw[None, :], bdd, bfd))
    samepos_other = (fw[:, None] == fw[None, :]) & ~same_es & (unit[:, None] > 0) & (unit[None, :] > 0)
    K_es = (1.0 + kind * same_es) * np.where(samepos_other, oth, 1.0)
    K_pp = 1.0 + bpp * same_pp
    np.fill_diagonal(K_es, 0.0)
    np.fill_diagonal(K_pp, 0.0)
    K_unl = np.ones((m, m))
    p2 = float(np.clip(full_apg - (1 - P_NO_ASSIST), 0, 1 - P_NO_ASSIST))
    p1 = 1 - P_NO_ASSIST - p2
    w_a1, w_a2 = p1 + p2, p2
    w = ma.copy()
    regimes = ((p_listed * (1.0 - pp_share), K_es), (p_listed * pp_share, K_pp), (1.0 - p_listed, K_unl))
    for _ in range(n_iter):
        exp_j = np.zeros(m)
        for reg_p, K in regimes:
            if reg_p <= 0:
                continue
            W = K * (av * w)[None, :]
            rs = W.sum(axis=1, keepdims=True)
            P1 = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)
            denom = rs - W
            ratio = np.divide(P1, denom, out=np.zeros_like(P1), where=denom > 1e-12)
            P2 = W * (ratio.sum(axis=1, keepdims=True) - ratio)
            exp_j += reg_p * (p_sc @ (w_a1 * P1 + w_a2 * P2))
        tot_e = exp_j.sum()
        if tot_e <= 0:
            break
        exp_share = exp_j / tot_e
        upd = np.divide(target, exp_share, out=np.ones(m), where=(exp_share > 1e-12) & (target > 0))
        w = w * np.clip(upd, 0.25, 4.0)
    return w


def _team(code):
    return SRC.team_code_any(code)


def load(out_dir):
    pg = pd.read_csv(os.path.join(out_dir, "expected_points_per_game.csv"), encoding="utf-8-sig")
    gm = pd.read_csv(os.path.join(out_dir, "expected_games.csv"), encoding="utf-8-sig")
    return pg, gm


class Night:
    """Yhden illan pelaajat ja ottelut simulointia varten."""

    def __init__(self, pg, gm, auto_sub=True):
        dates = sorted(pg["date"].astype(str).unique())
        if len(dates) != 1:
            raise ValueError(f"Simulointi tarvitsee yhden illan datan ({len(dates)} päivää)")
        self.date = dates[0]
        gm = gm[gm["date"].astype(str) == self.date].reset_index(drop=True)
        self.df = pg.reset_index(drop=True).copy()
        self.df["team"] = self.df["Club"].map(_team)
        teams = set(self.df["team"])
        gm = gm.assign(home=gm["home"].map(_team), away=gm["away"].map(_team))
        self.games = gm[gm["home"].isin(teams) | gm["away"].isin(teams)].reset_index(drop=True)
        self.auto_sub = auto_sub
        sk = self.df["Position"] != "goalkeeper"
        self.sk = np.flatnonzero(sk.to_numpy())
        self.gk = np.flatnonzero((~sk).to_numpy())

    def run(self, n=10000, seed=1, S=None):
        """Palauttaa pistematriisin (n x pelaajat, float32) self.df:n rivijärjestyksessä."""
        S = S or C.SCORING
        rng = np.random.default_rng(seed)
        df = self.df
        f = lambda c, d=0.0: pd.to_numeric(df[c], errors="coerce").fillna(d).to_numpy(float) if c in df else np.full(len(df), d)  # noqa: E731
        avail, mu_g, mu_a, mu_sog, mu_blk = f("avail", 1.0), f("mu_g"), f("mu_a"), f("mu_sog"), f("mu_blk")
        mu_shp, mu_so = f("mu_shp"), f("mu_so_goals")
        line, pair, pp = f("line"), f("pair"), f("pp")
        unit = np.where(line > 0, line, np.where(pair > 0, pair, 0))          # ketju k ~ puolustajapari k
        p_start, g_ratio, mu_sa = f("p_start"), f("g_ratio", 1.0), f("mu_sa")
        mu_ga_col = f("mu_ga", 3.0)
        team = df["team"].to_numpy()

        pts = np.zeros((n, len(df)), np.float32)
        goals = np.zeros((n, len(df)), np.int16)
        assists = np.zeros((n, len(df)), np.int16)
        active = rng.random((n, len(df))) < avail
        shots = np.zeros((n, len(df)), np.int16)

        team_list = sorted(set(self.games["home"]) | set(self.games["away"]))
        pace_k = float(getattr(C, "SIM_PACE_K", PACE_K))
        pace = {t: rng.gamma(pace_k, 1.0 / pace_k, n) for t in team_list}
        # aloittava maalivahti joukkueittain (-1 = joku listan ulkopuolinen)
        starter = {}
        for t in team_list:
            gi = [i for i in self.gk if team[i] == t]
            p = np.clip(p_start[gi], 0, None) if gi else np.zeros(0)
            tot = p.sum()
            if self.auto_sub and tot > 0:
                probs = np.append(p / tot, 0.0)
            else:
                probs = np.append(p, max(0.0, 1.0 - tot)) / max(tot, 1.0) if tot <= 1 else np.append(p / tot, 0.0)
            probs = probs / probs.sum()
            pick = rng.choice(len(probs), size=n, p=probs)
            starter[t] = np.where(pick < len(gi), np.array(gi + [-1])[pick], -1)

        bff = float(getattr(C, "SIM_ASSIST_FF", B_FF))
        bdd = float(getattr(C, "SIM_ASSIST_DD", B_DD))
        bfd = float(getattr(C, "SIM_ASSIST_FD", B_FD))
        bpp = float(getattr(C, "SIM_ASSIST_PP", B_PP))
        oth = float(getattr(C, "SIM_OTHER_SAMEPOS", OTHER_SAMEPOS))
        tie_inf = float(getattr(C, "TIE_INFLATION", 1.5))
        ot_goal = float(getattr(C, "OT_GOAL_SHARE", 0.6))
        ot_w = float(getattr(C, "OT_WEIGHT", 0.5))
        G = {}                                                      # joukkue -> (maalit, päästetyt, voitto, jatkoaikatappio)
        for g in self.games.itertuples():
            h, a = g.home, g.away
            gr_h = np.where(starter[h] >= 0, g_ratio[np.maximum(starter[h], 0)], 1.0)   # kodin maalivahti
            gr_a = np.where(starter[a] >= 0, g_ratio[np.maximum(starter[a], 0)], 1.0)
            lh = float(g.lam_home) * gr_a                          # kodin maalit vastaan vieraan maalivahtia
            la = float(g.lam_away) * gr_h
            # varsinainen peliaika: Poisson, tasapelit korostettuna (hylkäysotanta)
            gh = rng.poisson(lh); ga = rng.poisson(la)
            tie = gh == ga
            # tasapelin painotus: hyväksytään tasatulos aina, epätasainen todennäköisyydellä 1/tie_inf
            redo = (~tie) & (rng.random(n) > 1.0 / tie_inf)
            while redo.any():
                k = np.flatnonzero(redo)
                gh[k] = rng.poisson(lh[k]); ga[k] = rng.poisson(la[k])
                tie[k] = gh[k] == ga[k]
                redo[k] = (~tie[k]) & (rng.random(len(k)) > 1.0 / tie_inf)
            q = 0.5 + ot_w * (lh / (lh + la) - 0.5)
            home_ot = rng.random(n) < q
            otgoal = tie & (rng.random(n) < ot_goal)
            gh = gh + (otgoal & home_ot)
            ga = ga + (otgoal & ~home_ot)
            hw = (gh > ga) | (tie & home_ot)
            G[h] = (gh, ga, hw, tie & ~home_ot)
            G[a] = (ga, gh, ~hw, tie & home_ot)

        # maalintekijät ja syöttäjät joukkueittain
        for t in team_list:
            idx = np.array([i for i in self.sk if team[i] == t])
            if len(idx) == 0:
                continue
            ng_raw = G[t][0].astype(int)
            exp_listed_g = float((avail[idx] * mu_g[idx]).sum())
            exp_goals_raw = float(ng_raw.mean())
            ng = ng_raw + rng.poisson(exp_listed_g - exp_goals_raw, n) if exp_listed_g > exp_goals_raw else ng_raw
            E = int(ng.sum())
            if E == 0:
                continue
            ev_s = np.repeat(np.arange(n), ng)                     # maalitapahtuman simulaatio
            act = active[ev_s][:, idx]
            wg = act * mu_g[idx]
            wg[wg.sum(1) == 0] = act[wg.sum(1) == 0] * 1.0 + 1e-9
            sc = _pick(rng, wg)
            # listan pelaajat tekevät keskimäärin mallin odotuksen verran maaleja; loput listan ulkopuolisille
            exp_goals = float(ng.mean())
            p_listed = min(1.0, exp_listed_g / max(exp_goals, 1e-6))
            listed = rng.random(E) < p_listed
            # syöttöjen määrä: koko joukkueen syöttöjä maalia kohden vähintään ASSISTS_PER_GOAL; jos listalla on vain osa
            # joukkueesta (esim. Pafin listalla yksi joukkueen pelaaja), listan pelaajat saavat syötöistä vain oman
            # osuutensa (share) eivätkä kaikkia joukkueen syöttöjä (korjattu 22.11.2026: Sasson yksin NYR:stä)
            rate = float((avail[idx] * mu_a[idx]).sum()) / max(exp_goals, 1e-6)
            full = max(rate, float(getattr(C, "SIM_ASSISTS_PER_GOAL", ASSISTS_PER_GOAL)))
            share = rate / full
            p2 = float(np.clip(full - (1 - P_NO_ASSIST), 0, 1 - P_NO_ASSIST))
            p1 = 1 - P_NO_ASSIST - p2
            r = rng.random(E)
            na = np.where(r < P_NO_ASSIST, 0, np.where(r < P_NO_ASSIST + p1, 1, 2))
            is_pp = rng.random(E) < PP_GOAL_SHARE
            w_cal = _assist_weights(avail[idx], mu_g[idx], mu_a[idx], line[idx], unit[idx], pp[idx],
                                    p_listed, full, bff, bdd, bfd, bpp, oth, PP_GOAL_SHARE)
            sc_unit, sc_pp = unit[idx][sc], pp[idx][sc]
            same_es = (unit[idx][None, :] == sc_unit[:, None]) & (sc_unit[:, None] > 0)
            ppu = pp[idx][None, :]
            same_pp = ((ppu == sc_pp[:, None]) | (ppu == 3) | (sc_pp[:, None] == 3)) & (ppu > 0) & (sc_pp[:, None] > 0)
            fw = line[idx] > 0                                   # hyökkääjä (ketju), muuten puolustaja (pari)
            fsc = fw[sc][:, None]
            kind = np.where(fsc & fw[None, :], bff, np.where(~fsc & ~fw[None, :], bdd, bfd))
            boost = np.where(is_pp[:, None], bpp * same_pp, kind * same_es) * listed[:, None]
            wa = act * w_cal[None, :] * (1.0 + boost)
            # tasakentällä jäällä on yksi ketju ja yksi pari: muiden ketjujen hyökkääjät / parien puolustajat harvoin syöttäjinä
            samepos_other = ((fsc == fw[None, :]) & ~same_es & ~is_pp[:, None] & listed[:, None]
                             & (sc_unit[:, None] > 0) & (unit[idx][None, :] > 0))   # vain kun roolit tiedossa
            wa = wa * np.where(samepos_other, oth, 1.0)
            rows = np.arange(E)
            wa[rows[listed], sc[listed]] = 0
            a1 = _pick(rng, wa)
            wa2 = wa.copy(); wa2[rows, a1] = 0
            a2 = _pick(rng, wa2)
            np.add.at(goals, (ev_s[listed], idx[sc[listed]]), 1)
            keep1, keep2 = rng.random(E) < share, rng.random(E) < share
            m1 = (na >= 1) & keep1 & (wa[rows].sum(1) > 0)
            np.add.at(assists, (ev_s[m1], idx[a1[m1]]), 1)
            m2 = (na >= 2) & keep2 & (wa2[rows].sum(1) > 0)
            np.add.at(assists, (ev_s[m2], idx[a2[m2]]), 1)

        # laukaukset ja blokit
        sk = self.sk
        rest = np.clip(mu_sog[sk] - mu_g[sk], 0.02, None)
        pace_t = np.stack([pace[t] for t in team[sk]], axis=1) if len(sk) else np.zeros((n, 0))
        opp_of = {}
        for g in self.games.itertuples():
            opp_of[g.home], opp_of[g.away] = g.away, g.home
        pace_o = np.stack([pace[opp_of[t]] for t in team[sk]], axis=1) if len(sk) else np.zeros((n, 0))
        sr = float(getattr(C, "SOG_R", 8.0)); br = float(getattr(C, "BLK_R", 6.0))
        lam_s = rest * pace_t * rng.gamma(sr, 1.0 / sr, (n, len(sk)))
        shots[:, sk] = goals[:, sk] + rng.poisson(lam_s)
        blk = rng.poisson(mu_blk[sk] * pace_o * rng.gamma(br, 1.0 / br, (n, len(sk))))
        shots[:, sk] *= active[:, sk]
        blk = blk * active[:, sk]
        gl, asl, sh = goals[:, sk], assists[:, sk], shots[:, sk]
        ptsn = gl + asl
        shp = rng.poisson(mu_shp[sk], (n, len(sk))) * active[:, sk]
        so_g = rng.poisson(mu_so[sk], (n, len(sk))) * active[:, sk]
        p = (S["goal"] * gl + S["assist"] * asl + S["shot_on_goal"] * sh + S["blocked_shot"] * blk
             + S["sh_point_bonus"] * shp + S["shootout_goal"] * so_g
             + S["shots_5plus_bonus"] * (sh >= 5) + S["blocks_3plus_bonus"] * (blk >= 3)
             + S["points_3plus_bonus"] * (ptsn >= 3) + S["hat_trick_bonus"] * (gl >= 3))
        pts[:, sk] = p

        # maalivahdit
        eng = float(getattr(C, "ENG_SHARE", 0.045)); full = float(getattr(C, "FULL_GAME_PROB", 0.94))
        credit = float(getattr(C, "WIN_CREDIT", 0.985))
        base_ps = float(getattr(C, "GOALIE_PLAY_SHARE", 0.965))
        svr = float(getattr(C, "SV_R", 200.0))
        ps_all = SC.goalie_play_share(mu_ga_col)
        team_pts = {}
        for t in team_list:
            gf, gaa, win, otl = G[t]
            opp = opp_of[t]
            opp_idx = sk[[k for k, i in enumerate(sk) if team[i] == opp]]
            opp_shots = shots[:, opp_idx].sum(1).astype(float) if len(opp_idx) else np.zeros(n)
            exp_opp_sog = float((avail[opp_idx] * mu_sog[opp_idx]).sum()) if len(opp_idx) else 0.0
            st = starter[t]
            ps_st = np.where(st >= 0, ps_all[np.maximum(st, 0)], base_ps)
            stay = ps_st / max(base_ps, 1e-6)
            ga_no_eng = rng.binomial(gaa.astype(int), 1.0 - eng)
            ga_g = rng.binomial(ga_no_eng, ps_st)
            sa_raw = np.where(st >= 0, mu_sa[np.maximum(st, 0)], 0.0)
            sa_mu = sa_raw * ps_st
            # Korreloidaan vain listalla olevien vastustajien osuus; puuttuva osuus (vajaa erä) simuloidaan NB:llä
            cov = np.where(sa_raw > 1e-6, np.minimum(1.0, exp_opp_sog / np.maximum(sa_raw, 1e-6)), 0.0)
            obs_mean = float(opp_shots.mean())
            listed_sa = opp_shots * (cov * sa_mu / obs_mean) if (exp_opp_sog > 1e-6 and obs_mean > 1e-6) else np.zeros(n)
            rem_mu = np.maximum(0.0, (1.0 - cov) * sa_mu)
            extra_sa = rng.poisson(rem_mu * pace[opp] * rng.gamma(svr, 1.0 / svr, n)) if (rem_mu > 1e-6).any() else np.zeros(n)
            saves = np.maximum(np.rint(listed_sa + extra_sa) - ga_g, 0)
            w = win & (rng.random(n) < np.clip(credit * stay, 0.0, 1.0))
            so = (ga_no_eng == 0) & win & (rng.random(n) < np.clip(full * stay, 0.0, 1.0))
            gp = (S["g_win"] * w + S["g_otl"] * otl + S["g_goal_against"] * ga_g + S["g_save"] * saves
                  + S["g_saves_35plus_bonus"] * (saves >= 35) + S["g_shutout"] * so)
            team_pts[t] = np.where(st >= 0, gp, 0.0)
            for i in self.gk:
                if team[i] != t:
                    continue
                pts[:, i] = team_pts[t] if self.auto_sub else np.where(st == i, gp, 0.0)
        self.goals, self.assists = goals, assists
        return pts


def _pick(rng, w):
    """Valitsee jokaiselle riville sarakkeen painojen mukaan."""
    c = np.cumsum(w, axis=1)
    tot = c[:, -1]
    u = rng.random(len(w)) * tot
    return np.minimum((c < u[:, None]).sum(1), w.shape[1] - 1)


def compare(night, pts, top=15, log=print):
    """Simuloitu keskiarvo vs. mallin odotus (tarkistus)."""
    df = night.df.copy()
    df["sim"] = pts.mean(0)
    df["sd"] = pts.std(0)
    df["p90"] = np.percentile(pts, 90, axis=0)
    sk = df[df["Position"] != "goalkeeper"]
    gk = df[(df["Position"] == "goalkeeper") & (df.get("g_pick", 1) == 1)] if "g_pick" in df else df[df["Position"] == "goalkeeper"]
    rel = sk["sim"].sum() / max(sk["e_pts"].sum(), 1e-9)
    log(f"  Simulointi: kenttäpelaajat yhteensä {sk['sim'].sum():.0f} vs. malli {sk['e_pts'].sum():.0f} ({(rel - 1) * 100:+.1f} %)")
    if len(gk):
        log(f"  Maalivahdit (vaihtosäännöllä): sim {gk['sim'].mean():.2f} vs. malli {gk['e_pts'].mean():.2f} / joukkue")
    return df


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Illan simulointi")
    ap.add_argument("--dir", default=os.path.join(HERE, "output_daily"))
    ap.add_argument("--n", type=int, default=10000)
    a = ap.parse_args(argv)
    pg, gm = load(a.dir)
    night = Night(pg, gm, auto_sub=bool(getattr(C, "GOALIE_AUTO_SUB", True)))
    pts = night.run(a.n)
    df = compare(night, pts)
    cols = ["FName", "Name", "Club", "Position", "Price", "e_pts", "sim", "sd", "p90"]
    print(df.sort_values("sim", ascending=False)[cols].head(25).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
