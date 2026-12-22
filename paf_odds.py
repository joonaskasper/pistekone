"""Pafin NHL-kertoimet (Kambin julkinen kerroinsyöte, sama jota paf.fi:n sivu käyttää) vedonlyöntiosiota varten.

  python paf_odds.py                 # NHL:n pelipäivä (itärannikon aika)
  python paf_odds.py --date 2026-11-24

Kirjoittaa:
  output_bets/paf_odds.json    sivulle (publish.py --bets liittää kertoimet pelaajiin)
  paf_kertoimet.csv            betting.py --odds -muodossa (pelaaja;markkina;kerroin)

Markkinat: piste (yli 0,5), 2+ pistettä, maali (tekee maalin, sis. jatkoaika), 3+ ja 4+ laukausta (yli 2,5 / 3,5),
otteluvoittaja ja maalit yli/alle 5,5 ja 6,5 (kaikki sis. jatkoajan ja voittolaukaukset). Jokaisesta vedosta otetaan
myös vastakerroin (Ei / Alle), jolloin Pafin oma katteeton todennäköisyys voidaan laskea.
Syöte ei ole virallinen rajapinta: se voi muuttua, ja kertoimet ovat hakuhetken tilannekuva.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://eu-offering-api.kambicdn.com/offering/v2018/paf/"
Q = "lang=en_GB&market=FI"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Accept": "application/json"}
# sivun avaimet (pages/index.html PROPS) ja betting.py:n markkinanimet
PLAYER_MK = {"pts1": "piste", "pts2": "2pistetta", "goal": "maali", "sog3": "3laukausta", "sog4": "4laukausta"}


def _get(url, tries=2):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:                                # noqa: BLE001
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(1.5)


def et_date(iso):
    """Kambin UTC-aloitusaika -> NHL:n pelipäivä (itärannikon aika)."""
    t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    try:
        from zoneinfo import ZoneInfo
        return t.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    except Exception:                                         # noqa: BLE001
        return (t - dt.timedelta(hours=5)).date().isoformat()


def _odds(o):
    return round(o["odds"] / 1000.0, 3) if o.get("odds") else None


def parse_event(ev, offers, code):
    """Yhden ottelun vedot riveiksi: {who, team?, mk, o, ov}."""
    home, away = code(ev["homeName"]), code(ev["awayName"])
    g = f"{home}-{away}"
    rows = []
    for b in offers:
        lab = (b.get("criterion") or {}).get("englishLabel", "")
        outs = b.get("outcomes") or []
        typ = {o.get("type"): o for o in outs}
        if lab.startswith("Moneyline - Including Overtime"):
            h, a = typ.get("OT_ONE"), typ.get("OT_TWO")
            if h and a:
                rows += [{"who": g, "mk": "koti", "o": _odds(h), "ov": _odds(a)},
                         {"who": g, "mk": "vieras", "o": _odds(a), "ov": _odds(h)}]
        elif lab.startswith("Total Goals - Including Overtime"):
            ov, un = typ.get("OT_OVER"), typ.get("OT_UNDER")
            if ov and un and ov.get("line") in (5500, 6500):
                ln = f"{ov['line'] / 1000:.1f}"
                rows += [{"who": g, "mk": f"yli{ln}", "o": _odds(ov), "ov": _odds(un)},
                         {"who": g, "mk": f"alle{ln}", "o": _odds(un), "ov": _odds(ov)}]
        elif lab.startswith(("Player to score at least 1 points", "Player to score at least 2 points")):
            mk = "pts1" if "at least 1 " in lab else "pts2"
            y, n = typ.get("OT_YES"), typ.get("OT_NO")
            if y and y.get("participant"):
                rows.append({"who": y["participant"], "g": g, "mk": mk, "o": _odds(y), "ov": _odds(n) if n else None})
        elif lab.lower().startswith(("to score - including overtime", "anytime goalscorer")):
            for o in outs:
                if o.get("type") in ("OT_YES", "OT_UNTYPED", None) and o.get("participant"):
                    rows.append({"who": o["participant"], "g": g, "mk": "goal", "o": _odds(o), "ov": None})
        elif lab.startswith("Player's shots on goal"):
            ov, un = typ.get("OT_OVER"), typ.get("OT_UNDER")
            if ov and ov.get("participant") and ov.get("line") in (2500, 3500):
                rows.append({"who": ov["participant"], "g": g, "mk": "sog3" if ov["line"] == 2500 else "sog4",
                             "o": _odds(ov), "ov": _odds(un) if un else None})
    return [r for r in rows if r["o"]]


def fetch(date, log=print):
    import sources as SRC
    lv = _get(BASE + "listView/ice_hockey/nhl/all/all/matches.json?" + Q + "&useCombined=true")
    evs = [e["event"] for e in lv.get("events", [])
           if e["event"].get("state") == "NOT_STARTED" and et_date(e["event"]["start"]) == date]
    rows, games = [], []
    for ev in evs:
        try:
            j = _get(BASE + f"betoffer/event/{ev['id']}.json?" + Q)
        except RuntimeError as e:
            log(f"  {ev.get('name')}: kertoimia ei saatu ({e})")
            continue
        r = parse_event(ev, j.get("betOffers", []), SRC.team_code_any)
        rows += r
        games.append({"home": SRC.team_code_any(ev["homeName"]), "away": SRC.team_code_any(ev["awayName"]),
                      "start": ev["start"], "n": len(r)})
        time.sleep(0.3)
    return {"kind": "paf", "date": date, "fetched": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"), "games": games, "rows": rows}


def write_csv(res, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("pelaaja;markkina;kerroin\n")
        for r in res["rows"]:
            mk = PLAYER_MK.get(r["mk"], r["mk"])
            f.write(f"{r['who']};{mk};{str(r['o']).replace('.', ',')}\n")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, HERE)
    import sources as SRC
    ap = argparse.ArgumentParser(description="Pafin NHL-kertoimet vedonlyöntiosioon")
    ap.add_argument("--date", help="NHL:n pelipäivä (oletus tänään itärannikon aikaa)")
    ap.add_argument("--out", default=os.path.join(HERE, "output_bets"))
    ap.add_argument("--csv", default=os.path.join(HERE, "paf_kertoimet.csv"))
    ap.add_argument("--archive-dir", default=os.path.join(HERE, "tracking"),
                    help="Kansio päiväkohtaiselle paf_YYYY-MM-DD.json-arkistolle (vedonlyöntiseuranta)")
    ap.add_argument("--no-archive", action="store_true", help="Älä tallenna arkistokopiota tracking/-kansioon")
    a = ap.parse_args(argv)
    date = a.date or SRC.nhl_today().isoformat()
    try:
        res = fetch(date)
    except RuntimeError as e:
        sys.exit(f"Pafin kertoimia ei saatu: {e}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "paf_odds.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    if not a.no_archive and a.archive_dir and res["games"]:
        os.makedirs(a.archive_dir, exist_ok=True)
        with open(os.path.join(a.archive_dir, f"paf_{date}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False)
    write_csv(res, a.csv)
    cnt = {}
    for r in res["rows"]:
        cnt[r["mk"]] = cnt.get(r["mk"], 0) + 1
    print(f"Pafin kertoimet {date}: {len(res['games'])} ottelua, {len(res['rows'])} kerrointa "
          + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + f" (haettu {res['fetched']})")
    if not res["games"]:
        print("  Paf ei vielä tarjoa tämän päivän NHL-otteluita tai ne ovat jo alkaneet.")


if __name__ == "__main__":
    main()
