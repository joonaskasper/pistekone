"""
Hakee Pinnaclen NHL-moneyline-kertoimet The Odds API:n kautta ja muuntaa ne
voittotodennäköisyyksiksi -> win_probs.csv, jonka model.py lukee valinnalla --win-probs.

Pinnaclen oma rajapinta on suljettu yleisöltä (heinäkuusta 2025), joten hinnat haetaan kolmannen osapuolen
palvelusta (the-odds-api.com, ilmainen taso 500 krediittiä/kk). Palvelun dokumentaation mukaan Pinnaclen
hinnat tulevat julkiselta verkkosivulta ja voivat viivästyä.

Käyttö:
  1) Hae ilmainen avain osoitteesta https://the-odds-api.com/
  2) PowerShell:  $env:ODDS_API_KEY="avaimesi"        (cmd: set ODDS_API_KEY=avaimesi)
  3) python odds_to_winprobs.py
  4) python model.py --players players.csv --start ... --end ... --win-probs win_probs.csv

Yksi ajo kuluttaa 2 krediittiä (voittaja + maalimäärä, 1 alue); --no-totals: 1 krediitti.
Maalimäärälinja (esim. yli/alle 6.5) tarkentaa päästettyjen maalien, nollapelin ja maalien odottamia.
"""
import argparse
import csv
import datetime as dt
import os
import re
import sys
import unicodedata

import requests

API = "https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds"

# Joukkueen lempinimi (normalisoituna) -> NHL-koodi. Haku: nimen loppu täsmää lempinimeen.
NICK = {
    "ducks": "ANA", "bruins": "BOS", "sabres": "BUF", "flames": "CGY", "hurricanes": "CAR",
    "blackhawks": "CHI", "avalanche": "COL", "blue jackets": "CBJ", "stars": "DAL", "red wings": "DET",
    "oilers": "EDM", "panthers": "FLA", "kings": "LAK", "wild": "MIN", "canadiens": "MTL",
    "predators": "NSH", "devils": "NJD", "islanders": "NYI", "rangers": "NYR", "senators": "OTT",
    "flyers": "PHI", "penguins": "PIT", "sharks": "SJS", "kraken": "SEA", "blues": "STL",
    "lightning": "TBL", "maple leafs": "TOR", "mammoth": "UTA", "hockey club": "UTA", "canucks": "VAN",
    "golden knights": "VGK", "capitals": "WSH", "jets": "WPG",
}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()


def team_code(name):
    n = _norm(name)
    for nick, code in NICK.items():
        if n.endswith(nick):
            return code
    return None


# ---------------------------------------------------------------------------
# Marginaalin poisto: kertoimet (desimaali) -> todennäköisyydet, summa 1
# ---------------------------------------------------------------------------
def devig_proportional(odds):
    inv = [1.0 / o for o in odds]
    s = sum(inv)
    return [x / s for x in inv]


def devig_power(odds):
    """Potenssimenetelmä: etsii k:n, jolla sum((1/o)^k) = 1. Siirtää marginaalia enemmän altavastaajalle."""
    inv = [1.0 / o for o in odds]
    lo, hi = 0.2, 20.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sum(x ** mid for x in inv) > 1:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    return [x ** k for x in inv]


DEVIG = {"proportional": devig_proportional, "power": devig_power}


def three_way_to_inclusive(p_home_reg, p_draw, p_away_reg):
    """Normaaliajan 3-tiemarkkina -> kodin voittotodennäköisyys jatkoaika/voittolaukauskilpailu mukaan.
    Tasapelin todennäköisyys jaetaan: parempi joukkue voittaa jatkoajan hieman useammin kuin puolet.
    q = 0.5 + 0.25 * (normaaliajan voittosuhde - 0.5), mallin oman jatkoaikaoletuksen mukainen likiarvo."""
    share = p_home_reg / (p_home_reg + p_away_reg)
    q = 0.5 + 0.25 * (share - 0.5)
    return p_home_reg + p_draw * q


# ---------------------------------------------------------------------------
# Tapahtuman jäsennys
# ---------------------------------------------------------------------------
def local_date(commence_iso):
    """commence_time (UTC) -> pelipäivä Yhdysvaltain itärannikon ajassa (kuten NHL:n otteluohjelma)."""
    t = dt.datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
    try:
        from zoneinfo import ZoneInfo
        return t.astimezone(ZoneInfo("America/New_York")).date()
    except Exception:                       # tzdata puuttuu: model.py sietää +-1 päivän eron
        return t.date()


def parse_totals(bm):
    """Maalimäärämarkkina: (linja, P(yli) marginaali poistettuna) tai (None, None)."""
    for mk in bm.get("markets", []):
        if mk.get("key") != "totals":
            continue
        o = {x.get("name", "").lower(): x for x in mk.get("outcomes", [])}
        if "over" in o and "under" in o and o["over"].get("point") is not None \
                and o["over"].get("point") == o["under"].get("point") and min(o["over"]["price"], o["under"]["price"]) > 1.0:
            p_over = devig_proportional([float(o["over"]["price"]), float(o["under"]["price"])])[0]
            return float(o["over"]["point"]), round(p_over, 4)
    return None, None


def parse_event(ev, bookmaker="pinnacle", devig="proportional"):
    """Palauttaa sanakirjan tai None, jos tapahtumalle ei löydy kelvollista h2h-hintaa kyseiseltä kirjanpitäjältä."""
    home, away = team_code(ev.get("home_team", "")), team_code(ev.get("away_team", ""))
    if not home or not away:
        return None
    for bm in ev.get("bookmakers", []):
        if bm.get("key") != bookmaker:
            continue
        line, p_over = parse_totals(bm)
        for mk in bm.get("markets", []):
            if mk.get("key") != "h2h":
                continue
            out = {o["name"]: float(o["price"]) for o in mk.get("outcomes", [])}
            if ev["home_team"] not in out or ev["away_team"] not in out or min(out.values()) <= 1.0:
                continue
            three = any(k.lower() == "draw" for k in out)
            names = [ev["home_team"], ev["away_team"]] + ([next(k for k in out if k.lower() == "draw")] if three else [])
            p = DEVIG[devig]([out[n] for n in names])
            if three:
                p_h_reg, p_a_reg, p_d = p
                p_home = three_way_to_inclusive(p_h_reg, p_d, p_a_reg)
            else:
                p_home, p_h_reg, p_a_reg, p_d = p[0], "", "", ""
            if not 0.03 < p_home < 0.97:
                continue
            return {"date": local_date(ev["commence_time"]).isoformat(), "home": home, "away": away,
                    "p_home": round(p_home, 4), "market": "3-way (60 min)" if three else "2-way (incl. OT)",
                    "p_home_reg": round(p_h_reg, 4) if three else "", "p_draw": round(p_d, 4) if three else "",
                    "p_away_reg": round(p_a_reg, 4) if three else "", "source": bookmaker,
                    "last_update": bm.get("last_update", ""),
                    "total_line": line if line is not None else "", "p_over": p_over if p_over is not None else ""}
    return None


def fetch_events(api_key, bookmaker="pinnacle", regions="eu", timeout=30, markets="h2h,totals"):
    r = requests.get(API, params={"apiKey": api_key, "regions": regions, "markets": markets,
                                  "oddsFormat": "decimal", "dateFormat": "iso", "bookmakers": bookmaker},
                     timeout=timeout)
    if r.status_code == 401:
        sys.exit("The Odds API hylkäsi avaimen (401). Tarkista ODDS_API_KEY.")
    if r.status_code == 429:
        sys.exit("The Odds API: pyyntöraja tai krediitit täynnä (429).")
    r.raise_for_status()
    return r.json(), r.headers.get("x-requests-remaining"), r.headers.get("x-requests-used")


FIELDS = ["date", "home", "away", "p_home", "market", "p_home_reg", "p_draw", "p_away_reg", "source", "last_update",
          "total_line", "p_over"]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["date"], r["home"])))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pinnacle-kertoimet -> win_probs.csv (The Odds API)")
    ap.add_argument("--api-key", default=os.environ.get("ODDS_API_KEY"), help="Oletus: ympäristömuuttuja ODDS_API_KEY")
    ap.add_argument("--bookmaker", default="pinnacle", help="The Odds API:n kirjanpitäjäavain (oletus pinnacle)")
    ap.add_argument("--regions", default="eu")
    ap.add_argument("--devig", choices=sorted(DEVIG), default="proportional")
    ap.add_argument("--out", default="win_probs.csv")
    ap.add_argument("--no-totals", action="store_true", help="Älä hae maalimäärälinjaa (säästää 1 krediitin/ajo)")
    a = ap.parse_args(argv)
    if not a.api_key:
        sys.exit("API-avain puuttuu: aseta ODDS_API_KEY tai käytä --api-key.")

    events, remaining, used = fetch_events(a.api_key, a.bookmaker, a.regions,
                                           markets="h2h" if a.no_totals else "h2h,totals")
    rows, skipped = [], []
    for ev in events:
        r = parse_event(ev, a.bookmaker, a.devig)
        (rows if r else skipped).append(r or f"{ev.get('away_team')} @ {ev.get('home_team')}")
    write_csv(rows, a.out)
    print(f"Ottelut: {len(events)}; hinta löytyi {len(rows)}:lle -> {a.out}")
    if skipped:
        print(f"Ilman {a.bookmaker}-hintaa (malli käyttää omaa arviota): {', '.join(skipped[:8])}{' ...' if len(skipped) > 8 else ''}")
    for r in sorted(rows, key=lambda r: (r["date"], r["home"]))[:40]:
        tl = f"   maalit {r['total_line']} (yli {r['p_over']:.0%})" if r.get("total_line") != "" else ""
        print(f"  {r['date']}  {r['away']:>3} @ {r['home']:<3}  koti {r['p_home']:.1%}   ({r['market']}){tl}")
    print(f"Krediittejä jäljellä: {remaining} (käytetty {used})")


if __name__ == "__main__":
    main()
