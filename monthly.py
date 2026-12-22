"""
NHL Monthly -turnaus (daily-vaihdot): malli koko jäljellä olevalle jaksolle ja Kuukausikone-sivun data.

Käyttö:  run_monthly.bat            (tai: python monthly.py)
Tiedostot samassa kansiossa:
  players_monthly.csv   turnauksen pelaajalista (hinnat pysyvät samoina koko jakson)
  rules_monthly.json    turnauksen säännöt (budjetti, joukkueraja, jakso, vaihdot); oletukset publish.py:ssä
  config_daily.py       käytetään, jos on olemassa (sama pisteytys kuin dailyssa)
Tulokset: output_monthly\\  (expected_points_per_game.csv, monthly.json)
Sivu päivittyy GitHub Pagesiin (monthly.html), jos PISTEKONE_REPO ja PISTEKONE_TOKEN on asetettu.
"""
import argparse
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import model as M          # noqa: E402
import publish as PUB      # noqa: E402
import sources as SRC      # noqa: E402


def current_round(ds, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    for i, (d, utc, _n) in enumerate(ds["days"]):
        t = dt.datetime.fromisoformat(utc.replace("Z", "+00:00")) if utc else \
            dt.datetime.fromisoformat(d + "T23:00:00+00:00")
        if t > now:
            return i
    return None


def find_state_file():
    """Sivulta tallennettu tilanne (kuukausikone_tila*.json) mallikansiosta tai Lataukset-kansiosta."""
    import glob
    dirs = [HERE, os.path.join(os.path.expanduser("~"), "Downloads"), os.path.join(os.path.expanduser("~"), "Lataukset")]
    files = [f for d in dirs for f in glob.glob(os.path.join(d, "kuukausikone_tila*.json"))]
    return max(files, key=os.path.getmtime) if files else None


def exact_plan(ds, out_dir, time_limit):
    import monthly_exact as EX
    rules = ds["rules"]
    cur = current_round(ds)
    if cur is None:
        return None
    cur_date = ds["days"][cur][0]
    rounds = ds.get("rounds") or [d[0] for d in ds["days"]]
    first_round = cur_date == rounds[0]
    prev_path = os.path.join(out_dir, "exact_prev.json")
    prev = None
    if os.path.exists(prev_path):
        try:
            with open(prev_path, encoding="utf-8") as f:
                prev = json.load(f)
        except Exception:                            # noqa: BLE001
            prev = None
    state, src = None, None
    sf = find_state_file()
    if sf and (prev is None or os.path.getmtime(sf) > prev.get("created_ts", 0)):
        with open(sf, encoding="utf-8") as f:
            fs = json.load(f)
        if fs.get("squad") and len(fs["squad"]) == 9 and fs.get("date") and fs["date"] <= cur_date:
            passed = sum(1 for d in rounds if fs["date"] <= d < cur_date)
            bank = min(rules.get("bank_max", 32), (0 if fs.get("pre") else int(fs.get("bank", 0))) + passed)
            state, src = ({"squad": fs["squad"], "bank": bank, "left": int(fs.get("left", 32)),
                           "wc_used": bool(fs.get("wcUsed"))}, os.path.basename(sf))
    if state is None and prev is not None:
        st = EX.follow(rounds, prev, cur_date, rules.get("free_per_round", 1), rules.get("bank_max", 32))
        if st is not None or (prev.get("state") is None and cur_date == prev["dates"][0]):
            state, src = st, "edellinen suunnitelma"
    if first_round:
        state, src = None, "aloitusjoukkue"                       # ennen 1. kierrosta joukkueen saa valita vapaasti
    elif state is None:
        print("  Tarkka optimointi ohitetaan: oma joukkueesi ei ole tiedossa. Tallenna tilanne Kuukausikone-sivulla "
              "(Oma joukkue -> Tallenna tilanne koneelle), niin seuraava ajo laskee tarkan suunnitelman.")
        return None
    print(f"  Tarkka optimointi kierroksesta {cur_date} ({src})")
    res = EX.solve(ds, cur, state, time_limit=time_limit, alternatives=0 if state is None else 4,
                   alt_time=max(15.0, time_limit / 4))
    if not res:
        return None
    now = dt.datetime.now()
    dates = [d[0] for d in ds["days"][cur:]]
    res.update({"created": now.strftime("%Y-%m-%dT%H:%M"), "created_ts": now.timestamp(), "date": cur_date,
                "dates": dates, "state": state, "source": src,
                "wc_date": dates[res["wc"]] if res.get("wc") is not None else None})
    if res.get("wc_date"):
        print(f"  Villi kortti suunnitelmassa: kierros {res['wc_date']}")
    with open(prev_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="NHL Monthly: ennusteet koko jaksolle + Kuukausikone-sivu")
    ap.add_argument("--players", default=os.path.join(HERE, "players_monthly.csv"))
    ap.add_argument("--rules", default=os.path.join(HERE, "rules_monthly.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "output_monthly"))
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--start", help="Alkupäivä (oletus: tämän päivän NHL-päivä tai jakson alku)")
    ap.add_argument("--no-publish", action="store_true", help="Älä lähetä sivua GitHubiin")
    ap.add_argument("--exact-time", type=float, default=120.0,
                    help="Tarkan optimoinnin aikaraja sekunteina (0 = pois; sivu laskee silloin vain selaimessa)")
    ap.add_argument("--keep", default="", help="Pidä nämä pelaajat joukkueessa koko jakson (nimen osa, pilkuilla "
                                               "eroteltuna), esim. --keep Wallstedt")
    ap.add_argument("--wc-from", help="Villi kortti aikaisintaan tältä kierrokselta (pvm, esim. 2026-11-20); "
                                      "oletus: optimoija valitsee vapaasti")
    a = ap.parse_args(argv)

    rules = PUB.load_monthly_rules(a.rules)
    if a.wc_from:
        rules["wildcard_from"] = a.wc_from
    first, last = dt.date.fromisoformat(rules["start"]), dt.date.fromisoformat(rules["end"])
    start = dt.date.fromisoformat(a.start) if a.start else max(SRC.nhl_today(), first)
    if start > last:
        sys.exit(f"Jakso {first} – {last} on päättynyt.")
    if not os.path.exists(a.players):
        sys.exit(f"Pelaajatiedostoa {a.players} ei löydy. Tallenna turnauksen pelaajalista nimellä players_monthly.csv.")

    args = ["--players", a.players, "--start", start.isoformat(), "--end", last.isoformat(), "--out", a.out, "--cache", a.cache]
    wp = os.path.join(HERE, "win_probs.csv")
    if os.path.exists(wp):
        args += ["--win-probs", wp]
    ov = os.path.join(HERE, "overrides.csv")
    if os.path.exists(ov):
        args += ["--overrides", ov]
    cfg = os.path.join(HERE, "config_daily.py")
    if os.path.exists(cfg):
        args += ["--config", cfg]
    print(f"Monthly: ennusteet {start} – {last}")
    M.main(args)

    try:                                             # kaikki jakson kierrokset (myös menneet): vaihtojen laskenta sivulla
        sch = SRC.load_schedule(first, last, a.cache)
        rounds = sorted({d.isoformat() for d in sch["date"]})
    except Exception as e:                           # noqa: BLE001
        print(f"  ! Koko jakson otteluohjelmaa ei saatu ({e})")
        rounds = None
    pg = PUB.read_csv(os.path.join(a.out, "expected_points_per_game.csv"))
    gm = PUB.read_csv(os.path.join(a.out, "expected_games.csv")) or []
    ds = PUB.build_monthly(pg, gm, rules, rounds=rounds)
    if a.keep:
        F = ds["pfields"]
        keep = []
        for q in [x.strip().lower() for x in a.keep.split(",") if x.strip()]:
            hit = [dict(zip(F, r)) for r in ds["players"] if q in f"{dict(zip(F, r))['fn']} {dict(zip(F, r))['ln']}".lower()]
            if len(hit) == 1:
                keep.append(hit[0]["id"])
                print(f"  Pidetään koko jakson: {hit[0]['fn']} {hit[0]['ln']} ({hit[0]['club']})")
            else:
                print(f"  ! --keep '{q}': {len(hit)} osumaa, ohitetaan (tarkenna nimeä)")
        ds["rules"]["keep"] = keep
    if a.exact_time > 0:
        try:
            ds["exact"] = exact_plan(ds, a.out, a.exact_time)
        except Exception as e:                       # noqa: BLE001
            print(f"  ! Tarkka optimointi epäonnistui ({e}); sivu laskee suunnitelman selaimessa")
    path = os.path.join(a.out, "monthly.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ds, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Kirjoitettu {path}: {len(ds['players'])} pelaajaa, {len(ds['days'])} kierrosta.")

    repo, token = PUB.settings()
    if not a.no_publish and repo and token:
        PUB.main(["--monthly"])
    elif not a.no_publish:
        print("  (Sivua ei lähetetty: PISTEKONE_REPO / PISTEKONE_TOKEN puuttuu.)")


if __name__ == "__main__":
    main()
