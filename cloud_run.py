"""
Pilviajo (GitHub Actions): päivittää Daily Fantasyn, Vedonlyönnin ja Seurannan suoraan GitHub Pages -kansioon
(data/latest.json, data/bets.json, data/tracking.json ja index.html) ilman paikallista konetta tai VS Codea.

Käyttö (GitHub Actions kutsuu automaattisesti; voidaan ajaa myös paikallisesti --no-copy -lipulla):
    python cloud_run.py --mode both --budget 116.5
    python cloud_run.py --mode daily
    python cloud_run.py --mode betting
    python cloud_run.py --mode tracking --cutline-date 2026-12-20 --cutline-txt "145,6 108 157,7" --cutline-slate yo
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(HERE, "cloud_daily.json")


def _parse_float(s):
    s = str(s or "").strip().replace(",", ".")
    if not s:
        return None
    val = float(s)
    if val <= 0 or val > 500:
        raise ValueError(f"Virheellinen budjetti: {s}")
    return round(val, 2)


def _parse_int(s):
    s = str(s or "").strip()
    if not s:
        return None
    val = int(round(float(s.replace(",", "."))))
    if val < 0 or val > 20:
        raise ValueError(f"Virheellinen joukkueraja: {s}")
    return val


def _parse_bool(s):
    s = str(s or "").strip().lower()
    if s in ("1", "true", "yes", "kylla", "6p", "on"):
        return True
    if s in ("0", "false", "no", "ei", "off"):
        return False
    return None


def _valid_date(s):
    s = str(s or "").strip()
    if not s:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        raise ValueError(f"Päivämäärän pitää olla muodossa VVVV-KK-PP (annettu: {s})")
    dt.date.fromisoformat(s)
    return s


def load_daily_state(path=STATE_FILE):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
            return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_daily_state(state, path=STATE_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def resolve_daily_params(budget_str="", max_team_str="", six_str="", state=None):
    """Yhdistää annetut arvot aiemmin tallennettuihin (cloud_daily.json), jotta saman illan uusinta-ajo
    puhelimesta tai läppäriltä ei vaadi budjetin tai 6p-valinnan syöttämistä uudelleen."""
    st = dict(state or {})
    b = _parse_float(budget_str)
    if b is None:
        b = st.get("budget")
    mt = _parse_int(max_team_str)
    if mt is None:
        mt = st.get("max_per_team")
    six = _parse_bool(six_str)
    if six is None:
        six = bool(st.get("six_player", False))
    return {
        "budget": b,
        "max_per_team": mt,
        "six_player": bool(six),
        "updated": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"),
    }


def _sync_web_files(data_dir, sync_page=True):
    os.makedirs(data_dir, exist_ok=True)
    tp = os.path.join(HERE, "tracking", "summary.json")
    if os.path.exists(tp):
        shutil.copyfile(tp, os.path.join(data_dir, "tracking.json"))
    if sync_page:
        page = os.path.join(HERE, "pages", "index.html")
        if os.path.exists(page):
            shutil.copyfile(page, os.path.join(HERE, "index.html"))
        nj = os.path.join(HERE, ".nojekyll")
        if not os.path.exists(nj):
            open(nj, "wb").close()


def run_tracking_step(cutline_date="", cutline_txt="", cutline_slate="", log=print):
    import bet_track as BT
    import track as T

    T.import_ownership(log=lambda *a: None)
    txt = str(cutline_txt or "").strip()
    if txt:
        cdate = _valid_date(cutline_date) or T.last_played_date()
        cslate = str(cutline_slate or "").strip().lower()
        if cslate not in ("", "ilta", "yo"):
            raise ValueError(f"Tuntematon erä: {cslate}")
        parsed = T.parse_cut(txt)
        if parsed:
            score, entries, winner = parsed
            T.cutline(cdate, 5.75, score, entries, winner, log=log, slate=cslate)
    n_ev = T.evaluate(log=log)
    if n_ev:
        T.report(log=log)
    T.write_summary()
    try:
        BT.main(["--dir", T.TRACK, "--save"])
    except Exception as e:                                   # noqa: BLE001
        log(f"  (vedonlyöntiseurannan päivitys ohitettiin: {e})")


def maybe_refresh_odds(log=print):
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        log("  ODDS_API_KEY ei ole asetettu: käytetään olemassa olevaa win_probs.csv:tä tai mallin omia kertoimia.")
        return
    try:
        import odds_to_winprobs as ODDS
        ODDS.main([])
    except ( Exception, SystemExit ) as e:                   # noqa: BLE001
        log(f"  ! Pinnaclen kertoimien haku epäonnistui ({e}); jatketaan mallin arvioilla.")


def _common_model_args(date_str=""):
    args = []
    d = _valid_date(date_str)
    if d:
        args += ["--start", d]
    if os.path.exists(os.path.join(HERE, "win_probs.csv")):
        args += ["--win-probs", os.path.join(HERE, "win_probs.csv")]
    if os.path.exists(os.path.join(HERE, "config_daily.py")):
        args += ["--config", os.path.join(HERE, "config_daily.py")]
    if os.path.exists(os.path.join(HERE, "overrides.csv")):
        args += ["--overrides", os.path.join(HERE, "overrides.csv")]
    return args


def run_daily_step(params, date_str="", data_dir=None, log=print):
    import model as M
    import optimize as OPT
    import ownpred as OP
    import publish as PUB
    import track as T
    import win as W

    players_csv = os.path.join(HERE, "players_daily.csv")
    if not os.path.exists(players_csv):
        raise FileNotFoundError("players_daily.csv puuttuu. Lataa Pafin päivän pelaajalista sivulta.")
    out_dir = os.path.join(HERE, "output_daily")
    os.makedirs(out_dir, exist_ok=True)

    old_rules_env = os.environ.get("DFS_RULES")
    try:
        if params.get("six_player"):
            os.environ["DFS_RULES"] = "rules_6.json"
            rules_path = os.path.join(HERE, "rules_6.json")
        else:
            os.environ.pop("DFS_RULES", None)
            rd = os.path.join(HERE, "rules_daily.json")
            rules_path = rd if os.path.exists(rd) else os.path.join(HERE, "rules.json")

        m_args = ["--players", players_csv, "--days", "1", "--out", out_dir, "--goalie-auto-sub"] + _common_model_args(date_str)
        M.main(m_args)

        bud = params.get("budget")
        mpt = params.get("max_per_team")
        bud_args = ["--budget", str(bud)] if bud is not None else []
        mpt_args = ["--max-per-team", str(mpt)] if mpt is not None else []

        if os.path.exists(rules_path):
            OPT.main(["--file", os.path.join(out_dir, "expected_points_rounds.csv"), "--rules", rules_path,
                      "--alternatives", "3", "--html", os.path.join(out_dir, "lineup.html")] + bud_args + mpt_args)
        T.record(out_dir, budget=bud, max_team=mpt)
        OP.run(out_dir, log=log)
        W.main(["--dir", out_dir] + bud_args + mpt_args)
        PUB.main(["--dir", out_dir, "--dry-run"] + bud_args + mpt_args)
        T.write_summary(out_dir)

        if data_dir:
            os.makedirs(data_dir, exist_ok=True)
            shutil.copyfile(os.path.join(out_dir, "latest.json"), os.path.join(data_dir, "latest.json"))
    finally:
        if old_rules_env is None:
            os.environ.pop("DFS_RULES", None)
        else:
            os.environ["DFS_RULES"] = old_rules_env


def run_betting_step(date_str="", data_dir=None, log=print):
    import betting as BET
    import model as M
    import paf_odds as PAF
    import publish as PUB

    out_dir = os.path.join(HERE, "output_bets")
    os.makedirs(out_dir, exist_ok=True)
    pb = os.path.join(HERE, "players_betting.csv")
    pl = pb if os.path.exists(pb) else "auto"

    m_args = ["--players", pl, "--days", "1", "--out", out_dir, "--goalie-auto-sub"] + _common_model_args(date_str)
    M.main(m_args)

    paf_json = os.path.join(out_dir, "paf_odds.json")
    if os.path.exists(paf_json):
        os.remove(paf_json)
    d = _valid_date(date_str)
    try:
        PAF.main(["--date", d] if d else [])
    except (Exception, SystemExit) as e:                     # noqa: BLE001
        log(f"  ! Pafin kertoimien haku epäonnistui ({e}); rakennetaan vedonlyöntitaulukko ilman kertoimia.")

    b_args = ["--dir", out_dir, "--html", os.path.join(out_dir, "betting.html"), "--archive-expected", "--no-open"]
    custom_odds = os.path.join(HERE, "kertoimet.csv")
    if os.path.exists(custom_odds):
        b_args += ["--odds", custom_odds]
    elif os.path.exists(paf_json):
        b_args += ["--paf", paf_json]
    BET.main(b_args)
    PUB.main(["--bets", "--dry-run"])

    if data_dir:
        os.makedirs(data_dir, exist_ok=True)
        shutil.copyfile(os.path.join(out_dir, "bets.json"), os.path.join(data_dir, "bets.json"))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Pistekoneen pilviajo (GitHub Actions)")
    ap.add_argument("--mode", choices=("both", "daily", "betting", "tracking"), default="both")
    ap.add_argument("--budget", default="")
    ap.add_argument("--max-per-team", default="")
    ap.add_argument("--six-player", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--cutline-date", default="")
    ap.add_argument("--cutline-txt", default="")
    ap.add_argument("--cutline-slate", default="")
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--no-sync-page", action="store_true")
    a = ap.parse_args(argv)

    print(f"=== Pistekone pilviajo: tila={a.mode} ===")
    run_tracking_step(a.cutline_date, a.cutline_txt, a.cutline_slate)

    if a.mode in ("daily", "betting", "both"):
        maybe_refresh_odds()

    if a.mode in ("daily", "both"):
        prev = load_daily_state()
        params = resolve_daily_params(a.budget, a.max_per_team, a.six_player, prev)
        save_daily_state(params)
        print(f"  Daily-parametrit: budjetti={params['budget']}, max_per_team={params['max_per_team']}, 6p={params['six_player']}")
        run_daily_step(params, date_str=a.date, data_dir=a.data_dir)

    if a.mode in ("betting", "both"):
        run_betting_step(date_str=a.date, data_dir=a.data_dir)

    _sync_web_files(a.data_dir, sync_page=not a.no_sync_page)
    print("=== Pilviajo valmis ===")


if __name__ == "__main__":
    main()
