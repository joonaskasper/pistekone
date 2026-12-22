"""
Datalähteet ja verkkokutsut.

  * MoneyPuck: kausitason CSV:t (skaters / goalies / teams) - listattu heidän data-sivullaan
  * NHL:n virallinen API: otteluohjelma
  * Daily Faceoff: ketjut, ylivoimayksiköt, vammat (valinnainen, HTML-jäsennys)

HUOM MoneyPuck: data on ilmaista ei-kaupalliseen käyttöön ja lähde on mainittava.
Sivu kieltää "listaamattoman" datan skreippauksen ilman lupaa, joten päiväkohtaisia
voittotodennäköisyyksiä EI haeta automaattisesti (ks. win_probs.csv README:ssä).
"""
import datetime as dt
import hashlib
import io
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

UA = "Mozilla/5.0 (compatible; nhl-fantasy-model/1.0; personal non-commercial use)"

# ---------------------------------------------------------------------------
# Joukkuekoodit: kaikki lähteet -> NHL:n standardikoodit
# ---------------------------------------------------------------------------
_SYN = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "MON": "MTL", "NAS": "NSH",
        "VEG": "VGK", "WAS": "WSH", "ARI": "UTA", "UTAH": "UTA", "WIN": "WPG"}


def canon_team(code):
    c = re.sub(r"[^A-Za-z]", "", str(code)).upper()
    return _SYN.get(c, c)


DFO_SLUG = {
    "ANA": "anaheim-ducks", "BOS": "boston-bruins", "BUF": "buffalo-sabres", "CGY": "calgary-flames",
    "CAR": "carolina-hurricanes", "CHI": "chicago-blackhawks", "COL": "colorado-avalanche",
    "CBJ": "columbus-blue-jackets", "DAL": "dallas-stars", "DET": "detroit-red-wings",
    "EDM": "edmonton-oilers", "FLA": "florida-panthers", "LAK": "los-angeles-kings",
    "MIN": "minnesota-wild", "MTL": "montreal-canadiens", "NSH": "nashville-predators",
    "NJD": "new-jersey-devils", "NYI": "new-york-islanders", "NYR": "new-york-rangers",
    "OTT": "ottawa-senators", "PHI": "philadelphia-flyers", "PIT": "pittsburgh-penguins",
    "SJS": "san-jose-sharks", "SEA": "seattle-kraken", "STL": "st-louis-blues",
    "TBL": "tampa-bay-lightning", "TOR": "toronto-maple-leafs", "UTA": "utah-mammoth",
    "VAN": "vancouver-canucks", "VGK": "vegas-golden-knights", "WSH": "washington-capitals",
    "WPG": "winnipeg-jets",
}


NHL_CODES = set(DFO_SLUG)
_NICK = {
    "ducks": "ANA", "bruins": "BOS", "sabres": "BUF", "flames": "CGY", "hurricanes": "CAR", "blackhawks": "CHI",
    "avalanche": "COL", "blue jackets": "CBJ", "stars": "DAL", "red wings": "DET", "oilers": "EDM", "panthers": "FLA",
    "kings": "LAK", "wild": "MIN", "canadiens": "MTL", "predators": "NSH", "devils": "NJD", "islanders": "NYI",
    "rangers": "NYR", "senators": "OTT", "flyers": "PHI", "penguins": "PIT", "sharks": "SJS", "kraken": "SEA",
    "blues": "STL", "lightning": "TBL", "maple leafs": "TOR", "mammoth": "UTA", "hockey club": "UTA",
    "canucks": "VAN", "golden knights": "VGK", "capitals": "WSH", "jets": "WPG"}
_CITY = {
    "anaheim": "ANA", "boston": "BOS", "buffalo": "BUF", "calgary": "CGY", "carolina": "CAR", "chicago": "CHI",
    "colorado": "COL", "columbus": "CBJ", "dallas": "DAL", "detroit": "DET", "edmonton": "EDM", "florida": "FLA",
    "los angeles": "LAK", "minnesota": "MIN", "montreal": "MTL", "nashville": "NSH", "new jersey": "NJD",
    "ottawa": "OTT", "philadelphia": "PHI", "pittsburgh": "PIT", "san jose": "SJS", "seattle": "SEA",
    "st louis": "STL", "tampa bay": "TBL", "toronto": "TOR", "utah": "UTA", "vancouver": "VAN", "vegas": "VGK",
    "washington": "WSH", "winnipeg": "WPG"}


def team_code_any(x):
    """Joukkuekoodi mistä tahansa muodosta: 'TBL', 'T.B', 'TB', 'Tampa Bay Lightning', 'Lightning', 'Tampa Bay'."""
    c = canon_team(x)
    if c in NHL_CODES:
        return c
    import unicodedata
    n = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", n)).strip()
    for nick, code in _NICK.items():
        if n == nick or n.endswith(" " + nick):
            return code
    for city, code in _CITY.items():
        if n == city or n.startswith(city + " "):
            return code
    return c


def nhl_today(now=None):
    """NHL:n pelipäivä = päivämäärä Yhdysvaltain itärannikon ajassa.
    Suomessa illan ottelut alkavat vasta puolenyön jälkeen, joten koneen oma päivämäärä olisi jo "huominen"."""
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        return now.astimezone(ZoneInfo("America/New_York")).date()
    except Exception:                                   # tzdata puuttuu: talviaika UTC-5 riittää lähes aina
        return (now.astimezone(dt.timezone.utc) - dt.timedelta(hours=5)).date()


def season_start_year(today=None):
    today = today or dt.date.today()
    return today.year if today.month >= 9 else today.year - 1


# ---------------------------------------------------------------------------
# HTTP + levyvälimuisti
# ---------------------------------------------------------------------------
_session = requests.Session()
_session.headers.update({"User-Agent": UA})


def http_get(url, cache_dir=None, max_age_h=20.0, retries=3, timeout=60, sleep=0.0):
    """Palauttaa bytes tai None (404). Käyttää välimuistia, jos tiedosto on tuoreempi kuin max_age_h."""
    path = None
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        path = Path(cache_dir) / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".bin")
        if path.exists() and (time.time() - path.stat().st_mtime) < max_age_h * 3600:
            return path.read_bytes()
    last = None
    for attempt in range(retries):
        try:
            r = _session.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            if path:
                path.write_bytes(r.content)
            if sleep:
                time.sleep(sleep)
            return r.content
        except requests.RequestException as e:   # noqa: PERF203
            last = e
            time.sleep(1.5 * (attempt + 1))
    # verkko ei toimi: käytä vanhaa välimuistia jos sellainen on
    if path and path.exists():
        return path.read_bytes()
    raise RuntimeError(f"Haku epäonnistui: {url} ({last})")


# ---------------------------------------------------------------------------
# MoneyPuck
# ---------------------------------------------------------------------------
MP_URL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{year}/regular/{kind}.csv"


def load_moneypuck(kind, year, cache_dir=None):
    """kind: 'skaters' | 'goalies' | 'teams'. Palauttaa DataFrame tai None, jos tiedostoa ei (vielä) ole."""
    data = http_get(MP_URL.format(year=year, kind=kind), cache_dir=cache_dir)
    if data is None:
        return None
    return pd.read_csv(io.BytesIO(data))


# ---------------------------------------------------------------------------
# NHL:n otteluohjelma
# ---------------------------------------------------------------------------
NHL_SCHEDULE = "https://api-web.nhle.com/v1/schedule/{date}"
NHL_ROSTER = "https://api-web.nhle.com/v1/roster/{team}/current"
_NHL_POS = {"C": "center", "L": "winger", "R": "winger", "LW": "winger", "RW": "winger", "D": "defender", "G": "goalkeeper"}


def parse_nhl_roster(js, team):
    """Jäsentää NHL API:n /v1/roster/{team}/current -vastauksen players.csv-muotoon (sis. birth_year)."""
    t = canon_team(team)
    rows = []
    for sec, default_pos in (("forwards", "winger"), ("defensemen", "defender"), ("goalies", "goalkeeper")):
        for p in js.get(sec) or []:
            pid = p.get("id")
            fn = (p.get("firstName") or {}).get("default", "").strip()
            ln = (p.get("lastName") or {}).get("default", "").strip()
            if not pid or not ln:
                continue
            pc = str(p.get("positionCode") or "").upper()
            pos = _NHL_POS.get(pc, default_pos)
            bd = str(p.get("birthDate") or "")
            by = int(bd[:4]) if len(bd) >= 4 and bd[:4].isdigit() else None
            rows.append({"PlayerID": int(pid), "FName": fn, "Name": ln, "Club": t, "Position": pos,
                         "Price": 10.0, "Lineup": "", "birth_year": by})
    return rows


def fetch_nhl_rosters(teams, cache_dir=None, max_age_h=6.0, delay=0.15):
    """Hakee ajantasaiset joukkuekokoonpanot NHL API:sta -> (DataFrame, virheet)."""
    rows, errs = [], []
    for t in sorted({canon_team(x) for x in teams if x}):
        try:
            raw = http_get(NHL_ROSTER.format(team=t), cache_dir=cache_dir, max_age_h=max_age_h, sleep=delay)
            if not raw:
                errs.append((t, "tyhjä vastaus"))
                continue
            rows.extend(parse_nhl_roster(json.loads(raw), t))
        except Exception as e:                    # noqa: BLE001
            errs.append((t, str(e)))
    cols = ["PlayerID", "FName", "Name", "Club", "Position", "Price", "Lineup", "birth_year"]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.drop_duplicates("PlayerID").reset_index(drop=True)
    return df, errs


def load_schedule(start, end, cache_dir=None):
    """Runkosarjan ottelut päivämäärävälillä [start, end] -> DataFrame(game_id, date, home, away)."""
    rows, seen_calls = [], set()
    d = start
    while d <= end and d.isoformat() not in seen_calls:
        seen_calls.add(d.isoformat())
        raw = http_get(NHL_SCHEDULE.format(date=d.isoformat()), cache_dir=cache_dir, max_age_h=3)
        if raw is None:
            break
        js = json.loads(raw)
        for day in js.get("gameWeek", []):
            for g in day.get("games", []):
                if g.get("gameType") not in (2, None):       # 2 = runkosarja
                    continue
                rows.append({"game_id": g["id"], "date": day["date"],
                             "home": canon_team(g["homeTeam"]["abbrev"]),
                             "away": canon_team(g["awayTeam"]["abbrev"]),
                             "start_utc": g.get("startTimeUTC")})
        nxt = js.get("nextStartDate")
        d = dt.date.fromisoformat(nxt) if nxt else d + dt.timedelta(days=7)
    df = pd.DataFrame(rows, columns=["game_id", "date", "home", "away", "start_utc"])
    if df.empty:
        return df
    df = df.drop_duplicates("game_id")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[(df["date"] >= start) & (df["date"] <= end)].sort_values(["date", "game_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Daily Faceoff
# ---------------------------------------------------------------------------
DFO_URL = "https://www.dailyfaceoff.com/teams/{slug}/line-combinations"
_DFO_SECTIONS = {"forwards": "F", "defensive pairings": "D", "1st powerplay unit": "PP1",
                 "2nd powerplay unit": "PP2", "1st penalty kill unit": "PK1",
                 "2nd penalty kill unit": "PK2", "goalies": "G", "injuries": "INJ"}
_DFO_BADGES = {"ir", "out", "dtd", "gtd", "ltir"}


def parse_dfo_html(html):
    """Jäsentää Daily Faceoffin joukkuesivun. Palauttaa dictin:
       lines (4 x [LW,C,RW]), pairs (3 x [LD,RD]), pp1, pp2, pk1, pk2, goalies, injuries{nimi: status}
       tai None, jos rakenne ei vastaa odotettua."""
    from bs4 import BeautifulSoup, NavigableString
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    sec, badge = None, None
    got = {k: [] for k in ("F", "D", "PP1", "PP2", "PK1", "PK2", "G")}
    inj = {}
    for el in soup.descendants:
        if isinstance(el, NavigableString):
            t = str(el).strip()
            if not t:
                continue
            key = t.lower()
            if key in _DFO_SECTIONS:
                sec, badge = _DFO_SECTIONS[key], None
            elif sec == "INJ" and key in _DFO_BADGES:
                badge = key
        elif getattr(el, "name", None) == "a" and "/players/news/" in (el.get("href") or ""):
            name = el.get_text(" ", strip=True)
            if not name or name.startswith("/") or sec is None:
                continue
            if sec == "INJ":
                inj[name] = badge or "out"
                badge = None
            elif name not in got[sec]:
                got[sec].append(name)
    f, d = got["F"], got["D"]
    if len(f) < 11 or len(d) < 6 or len(got["PP1"]) != 5:
        return None
    return {"lines": [f[i:i + 3] for i in range(0, min(len(f), 12), 3)],
            "pairs": [d[i:i + 2] for i in range(0, min(len(d), 6), 2)],
            "pp1": got["PP1"], "pp2": got["PP2"], "pk1": got["PK1"], "pk2": got["PK2"],
            "goalies": got["G"], "injuries": inj}


DFO_SG_URL = "https://www.dailyfaceoff.com/starting-goalies/{date}"
SG_STATUSES = ("confirmed", "likely", "expected", "probable", "unconfirmed")


def parse_starting_goalies(html):
    """Daily Faceoffin aloittavat maalivahdit -sivu -> {maalivahdin nimi: tila}.
    Tila: confirmed / likely / expected / probable / unconfirmed. Kaksi tapaa: sivun JSON-data (__NEXT_DATA__)
    ja varalla näkyvä teksti, jossa tila on omalla rivillään maalivahdin nimen jälkeen."""
    import json as _json
    out = {}
    m = re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if m:
        try:
            data = _json.loads(m.group(1))
        except ValueError:
            data = None
        stack = [data]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                for side in ("home", "away"):
                    nm = x.get(f"{side}GoalieName")
                    st = next((v for k, v in x.items() if k.lower().startswith(side) and isinstance(v, str)
                               and ("strength" in k.lower() or "status" in k.lower())), None)
                    if isinstance(nm, str) and isinstance(st, str) and st.strip().lower() in SG_STATUSES:
                        out[nm.strip()] = st.strip().lower()
                stack.extend(x.values())
            elif isinstance(x, list):
                stack.extend(x)
    if out:
        return out
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    lines = [t.strip() for t in soup.get_text("\n").split("\n") if t.strip()]
    for i, t in enumerate(lines):
        if t.lower() in SG_STATUSES and i > 0:
            nm = lines[i - 1]
            if 3 <= len(nm) <= 40 and not any(ch.isdigit() for ch in nm):
                out[nm] = t.lower()
    return out


def fetch_starting_goalies(date, cache_dir=None):
    """Hakee päivän aloittajat (välimuisti 30 min, koska tila päivittyy päivän mittaan). Palauttaa dictin tai {}."""
    raw = http_get(DFO_SG_URL.format(date=date.isoformat()), cache_dir=cache_dir, max_age_h=0.5)
    return parse_starting_goalies(raw.decode("utf-8", "ignore")) if raw else {}


def _dfo_max_age_h():
    """DFO-välimuistin ikäraja tunteina (config.DFO_CACHE_MIN, oletus 10 min).
    DFO päivittää kokoonpanoja pitkin iltaa, joten vanha sivu voi antaa väärät ketjut."""
    try:
        import config
        return float(getattr(config, "DFO_CACHE_MIN", 10)) / 60.0
    except Exception:                             # noqa: BLE001
        return 10 / 60.0


def fetch_dfo(teams, cache_dir=None, delay=1.0, max_age_h=None):
    """teams: iterable NHL-koodeja. Palauttaa (data_by_team, virheet). Hakee max 1 sivu/s."""
    if max_age_h is None:
        max_age_h = _dfo_max_age_h()
    out, errs = {}, []
    for t in sorted(set(teams)):
        slug = DFO_SLUG.get(t)
        if not slug:
            errs.append((t, "tuntematon joukkue"))
            continue
        try:
            raw = http_get(DFO_URL.format(slug=slug), cache_dir=cache_dir, max_age_h=max_age_h, sleep=delay)
            parsed = parse_dfo_html(raw.decode("utf-8", "ignore")) if raw else None
        except Exception as e:                    # noqa: BLE001
            parsed, errs = None, errs + [(t, str(e))]
            continue
        if parsed is None:
            errs.append((t, "sivun rakennetta ei tunnistettu"))
        else:
            out[t] = parsed
    return out, errs
