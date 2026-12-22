"""
Pistekone-verkkosivun päivitys GitHub Pagesiin (ei vaadi Gitiä).

Muuntaa illan tulostiedostot (output_daily/expected_points_per_game.csv ja expected_games.csv)
sivun datatiedostoksi data/latest.json ja lähettää sen GitHubiin. Lähettää myös itse sivun
(pages/index.html), jos se on muuttunut. Kaverisi näkevät uudet luvut noin minuutin kuluttua.

Asetukset (kerran, PowerShellissä; avaa sen jälkeen uusi ikkuna):
    setx PISTEKONE_REPO "kayttajanimi/pistekone"
    setx PISTEKONE_TOKEN "github_pat_..."      (GitHubin fine-grained token, vain tähän repositorioon,
                                                 oikeus Contents: Read and write)
Käyttö:
    python publish.py                 päivitä sivu (run_dfs.bat tekee tämän automaattisesti)
    python publish.py --check         tarkista asetukset ja yhteys, älä lähetä mitään
    python publish.py --dry-run       kirjoita vain output_daily/latest.json koneelle
"""
import argparse
import base64
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys

API = "https://api.github.com"
FIELDS = ["id", "fn", "ln", "club", "pos", "price", "x", "xi", "av", "opp", "line", "pair", "pp", "toiES", "toiPP",
          "mg", "ma", "ms", "mb", "mp", "ps5", "pb3", "pp3", "mateES", "matePP", "pw", "sa", "ga", "sv", "s35", "so",
          "c1", "c2", "c3", "c4", "c5", "games", "toiSH"]
GFIELDS = ["date", "home", "away", "lh", "la", "lhm", "lam", "phw", "pot", "market", "totsrc", "start"]
POS = {"center": "C", "winger": "W", "defender": "D", "goalkeeper": "G"}
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Datatiedosto (sama muoto kuin sivun oma buildDataset)
# ---------------------------------------------------------------------------
def read_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return []
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, r)) for r in rows[1:] if len(r) > 1]


def num(v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return None if math.isnan(x) else x


def rnd(v, n=3):
    if v is None:
        return None
    x = math.floor(v * 10 ** n + 0.5) / 10 ** n          # kuten JavaScriptin Math.round
    return int(x) if n == 0 else x


def build_dataset(pg_rows, gm_rows, now=None):
    by = {}
    for r in pg_rows:
        by.setdefault(r["PlayerID"], []).append(r)
    players = []
    for pid, g in by.items():
        a = g[0]
        P = POS.get(a.get("Position"), "W")
        G = P == "G"
        n = lambda c: num(a.get(c))
        s = lambda c: sum(num(r.get(c)) or 0.0 for r in g)
        c5 = n("pts_bonus") if G else (n("pts_bonus") or 0) + (n("pts_sh") or 0) + (n("pts_so") or 0)
        players.append([
            int(float(pid)), a.get("FName"), a.get("Name"), a.get("Club"), P, rnd(n("Price"), 2),
            rnd(s("e_pts")), rnd(s("e_pts_if_starts" if G else "e_pts_if_plays")), rnd(n("p_start" if G else "avail")),
            " ".join(r.get("opp_str") or r.get("opp") or "" for r in g),
            rnd(n("line"), 0), rnd(n("pair"), 0), rnd(n("pp"), 0), rnd(n("toi_ES"), 2), rnd(n("toi_PP_base"), 2),
            rnd(n("mu_g")), rnd(n("mu_a")), rnd(n("mu_sog")), rnd(n("mu_blk")), rnd(n("mu_pts")),
            rnd(n("p_sog5")), rnd(n("p_blk3")), rnd(n("p_pts3")), rnd(n("mate_ES")), rnd(n("mate_PP")), rnd(n("p_win")),
            rnd(n("mu_sa"), 2), rnd(n("mu_ga"), 2), rnd(n("mu_sv"), 2), rnd(n("p_saves35")), rnd(n("p_shutout")),
            rnd(n("pts_win" if G else "pts_goals"), 2), rnd(n("pts_otl" if G else "pts_assists"), 2),
            rnd(n("pts_ga" if G else "pts_shots"), 2), rnd(n("pts_saves" if G else "pts_blocks"), 2),
            rnd(c5, 2), len(g), rnd(n("toi_SH_base"), 2)])
    games = [[x.get("date"), x.get("home"), x.get("away"), rnd(num(x.get("lam_home"))), rnd(num(x.get("lam_away"))),
              rnd(num(x.get("lam_home_model"))), rnd(num(x.get("lam_away_model"))), rnd(num(x.get("p_home_win"))),
              rnd(num(x.get("p_ot"))), 1 if str(x.get("market")).lower() == "true" else 0, x.get("total_src"),
              x.get("start_utc") or None]
             for x in (gm_rows or [])]
    dates = sorted({r["date"] for r in pg_rows})
    now = now or dt.datetime.now()
    return {"v": 1, "date": dates[0], "days": len(dates), "updated": now.strftime("%Y-%m-%dT%H:%M"),
            "fields": FIELDS, "players": players, "gfields": GFIELDS, "games": games}


# ---------------------------------------------------------------------------
# Monthly-turnauksen datatiedosto (monthly.html)
# ---------------------------------------------------------------------------
MONTHLY_RULES = {"budget": 103.0, "slots": {"G": 1, "D": [2, 3], "F": [5, 6], "C": [2, 3], "W": [3, 4]}, "size": 9, "max_per_team": 3,
                 "start": "2026-11-02", "end": "2026-12-06", "transfers_total": 32, "free_per_round": 1,
                 "bank_max": 32, "wildcards": 1}


def load_monthly_rules(path=None):
    r = json.loads(json.dumps(MONTHLY_RULES))
    path = path or os.path.join(HERE, "rules_monthly.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            r.update(json.load(f))
    return r


def build_monthly(pg_rows, gm_rows, rules, now=None, rounds=None):
    """Pelaajien ottelukohtaiset odotukset koko jaksolle. Kierros = NHL:n pelipäivä (itärannikon aika)."""
    start, end = rules["start"], rules["end"]
    pg_rows = [r for r in pg_rows if start <= r["date"] <= end]
    first = {}
    for g in gm_rows or []:
        d, t = g.get("date"), g.get("start_utc") or ""
        if start <= d <= end and t and (d not in first or t < first[d]):
            first[d] = t
    dates = sorted({r["date"] for r in pg_rows})
    di = {d: i for i, d in enumerate(dates)}
    ngames = {d: 0 for d in dates}
    for g in gm_rows or []:
        if g.get("date") in ngames:
            ngames[g["date"]] += 1
    by = {}
    for r in pg_rows:
        by.setdefault(r["PlayerID"], []).append(r)
    # vastustajat samoilla joukkuelyhenteillä kuin pelaajatiedostossa (esim. NSH -> NAS)
    try:
        import sources as SRC
        club_of = {SRC.team_code_any(r["Club"]): r["Club"] for r in pg_rows if r.get("Club")}
    except Exception:                                        # noqa: BLE001
        club_of = {}
    players = []
    for pid, g in by.items():
        g.sort(key=lambda r: r["date"])
        a = g[0]
        P = POS.get(a.get("Position"), "W")
        G = P == "G"
        n = lambda r, c: num(r.get(c))
        games = []
        for r in g:
            x = n(r, "e_pts") or 0.0
            opp = r.get("opp") or ""
            games.append([di[r["date"]], rnd(x, 2), club_of.get(opp, opp), 1 if str(r.get("home")) in ("1", "True", "1.0") else 0,
                          rnd(n(r, "p_start") if G else n(r, "mu_pts"), 2), rnd(n(r, "p_win") if G else n(r, "mu_sog"), 2),
                          int(n(r, "b2b") or 0) if G else 0])
        players.append([int(float(pid)), a.get("FName"), a.get("Name"), a.get("Club"), P, rnd(n(a, "Price"), 2),
                        rnd(n(a, "line"), 0), rnd(n(a, "pair"), 0), rnd(n(a, "pp"), 0),
                        rnd(n(a, "avail") if not G else None, 2), games])
    now = now or dt.datetime.now()
    return {"v": 1, "kind": "monthly", "updated": now.strftime("%Y-%m-%dT%H:%M"), "rules": rules,
            "days": [[d, first.get(d), ngames[d]] for d in dates],
            "rounds": sorted(set(rounds or []) | set(dates)),
            "pfields": ["id", "fn", "ln", "club", "pos", "price", "line", "pair", "pp", "av", "g"],
            "gfields": ["d", "x", "opp", "home", "a", "b", "b2b"], "players": players}


# ---------------------------------------------------------------------------
# GitHub (REST API, ei Gitiä)
# ---------------------------------------------------------------------------
def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class GitHub:
    def __init__(self, repo, token):
        import requests
        self.repo, self.s = repo, requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "pistekone-publish"})

    def get(self, path):
        return self.s.get(f"{API}/repos/{self.repo}{path}", timeout=30)

    def remote_sha(self, path):
        r = self.get(f"/contents/{path}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json().get("sha")

    def put(self, path, data: bytes, message):
        sha = self.remote_sha(path)
        if sha == blob_sha(data):
            return "ennallaan"
        body = {"message": message, "content": base64.b64encode(data).decode("ascii")}
        if sha:
            body["sha"] = sha
        r = self.s.put(f"{API}/repos/{self.repo}/contents/{path}", json=body, timeout=60)
        if r.status_code == 409 or r.status_code == 422 and sha:      # samanaikainen muutos: yritä kerran uudelleen
            body["sha"] = self.remote_sha(path)
            r = self.s.put(f"{API}/repos/{self.repo}/contents/{path}", json=body, timeout=60)
        if r.status_code >= 300:
            raise RuntimeError(f"{path}: GitHub vastasi {r.status_code}: {r.text[:300]}")
        return "päivitetty" if sha else "lisätty"

    def _write_req(self, method, path, payload, label, log=print, max_retries=5):
        import time
        for attempt in range(max_retries):
            r = self.s.request(method, f"{API}/repos/{self.repo}{path}", json=payload, timeout=90)
            txt_low = (r.text or "").lower()
            is_rl = r.status_code in (403, 429) and (
                "rate limit" in txt_low or "abuse" in txt_low or r.headers.get("Retry-After") is not None
            )
            if is_rl and attempt + 1 < max_retries:
                try:
                    wait = int(float(r.headers.get("Retry-After") or 65))
                except ValueError:
                    wait = 65
                wait = max(10, min(wait, 180))
                log(f"  GitHubin nopeusraja ({label}): odotetaan {wait} s ja jatketaan automaattisesti...")
                time.sleep(wait)
                continue
            return r
        return r

    def sync_tree(self, files_dict, message, branch="main", log=print, pause_s=1.0):
        """Lähettää kaikki muuttuneet tiedostot yhtenä atomisena Git-commitina.
        Tekstitiedostot niputetaan suoraan POST /git/trees -kutsuihin (~8-10 pyyntöä 300 yksittäisen blob-pyynnön
        sijaan), peräkkäin ajettuna ja automaattisella Retry-After -odotuksella, jotta GitHubin secondary rate limit
        ei laukea."""
        import time

        ref = self.get(f"/git/refs/heads/{branch}")
        if ref.status_code >= 300:
            raise RuntimeError(f"Haaraa {branch} ei saatu ({ref.status_code}): {ref.text[:200]}")
        head_sha = ref.json()["object"]["sha"]
        commit = self.get(f"/git/commits/{head_sha}")
        commit.raise_for_status()
        base_tree = commit.json()["tree"]["sha"]
        tr = self.get(f"/git/trees/{base_tree}?recursive=1")
        existing = {x["path"]: x["sha"] for x in (tr.json().get("tree") or []) if x.get("type") == "blob"} if tr.status_code == 200 else {}

        changed = {p: b for p, b in sorted(files_dict.items()) if existing.get(p) != blob_sha(b)}
        if not changed:
            return 0

        log(f"  Lähetetään {len(changed)} muuttunutta tiedostoa erissä (tarkistettu {len(files_dict)})...")

        entries = []
        for p, data in changed.items():
            try:
                text = data.decode("utf-8")
                if text.encode("utf-8") == data:
                    entries.append(({"path": p, "mode": "100644", "type": "blob", "content": text}, len(data)))
                    continue
            except UnicodeDecodeError:
                pass
            # Binääritiedosto (esim. .xlsx): ladataan yksittäisenä blobina peräkkäin
            rb = self._write_req("POST", "/git/blobs",
                                 {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"},
                                 f"blob {p}", log=log)
            if rb.status_code >= 300:
                raise RuntimeError(f"Blob {p}: GitHub vastasi {rb.status_code}: {rb.text[:200]}")
            entries.append(({"path": p, "mode": "100644", "type": "blob", "sha": rb.json()["sha"]}, 128))
            if pause_s > 0:
                time.sleep(pause_s)

        # Pilkotaan puupäivitykset enintään 45 tiedoston / 1,8 MB:n eriin ja ketjutetaan base_tree
        batches, cur, cur_bytes = [], [], 0
        for ent, sz in entries:
            if cur and (len(cur) >= 45 or cur_bytes + sz > 1_800_000):
                batches.append(cur)
                cur, cur_bytes = [], 0
            cur.append(ent)
            cur_bytes += sz
        if cur:
            batches.append(cur)

        cur_tree = base_tree
        for idx, batch in enumerate(batches, 1):
            log(f"  Erä {idx}/{len(batches)} ({len(batch)} tiedostoa)...")
            nt = self._write_req("POST", "/git/trees", {"base_tree": cur_tree, "tree": batch},
                                 f"puu {idx}/{len(batches)}", log=log)
            if nt.status_code >= 300:
                hint = ""
                if any(e["path"].startswith(".github/workflows/") for e in batch) and nt.status_code in (403, 404, 422):
                    hint = "\n  VINKKI: Anna GitHubin fine-grained tokenille oikeudet 'Workflows: Read and write' sekä 'Actions: Read and write'."
                raise RuntimeError(f"Puun luonti epäonnistui ({nt.status_code}): {nt.text[:250]}{hint}")
            cur_tree = nt.json()["sha"]
            if idx < len(batches) and pause_s > 0:
                time.sleep(pause_s)

        nc = self._write_req("POST", "/git/commits",
                             {"message": message, "tree": cur_tree, "parents": [head_sha]}, "commit", log=log)
        if nc.status_code >= 300:
            raise RuntimeError(f"Commit epäonnistui ({nc.status_code}): {nc.text[:250]}")
        up = self._write_req("PATCH", f"/git/refs/heads/{branch}", {"sha": nc.json()["sha"]}, "ref", log=log)
        if up.status_code >= 300:
            raise RuntimeError(f"Haaran päivitys epäonnistui ({up.status_code}): {up.text[:250]}")
        return len(changed)


def pages_url(repo):
    owner, name = repo.split("/", 1)
    return f"https://{owner.lower()}.github.io/" + ("" if name.lower() == f"{owner.lower()}.github.io" else f"{name}/")


def settings():
    repo = os.environ.get("PISTEKONE_REPO", "").strip().strip("/")
    token = os.environ.get("PISTEKONE_TOKEN", "").strip()
    if repo.startswith("https://github.com/"):
        repo = repo[len("https://github.com/"):]
    return repo, token


def check(gh, repo):
    r = gh.get("")
    if r.status_code == 401:
        sys.exit("Token ei kelpaa (401). Tarkista PISTEKONE_TOKEN tai luo uusi token.")
    if r.status_code == 404:
        sys.exit(f"Repositoriota {repo} ei löydy tällä tokenilla. Tarkista nimi ja että token koskee tätä repositoriota.")
    r.raise_for_status()
    info = r.json()
    print(f"Repositorio {info['full_name']} löytyi ({'julkinen' if not info.get('private') else 'yksityinen'}).")
    if not info.get("permissions", {}).get("push", True):
        print("  ! Tokenilla ei ole kirjoitusoikeutta. Anna tokenille oikeus Contents: Read and write.")
    p = gh.get("/pages")
    if p.status_code == 200:
        print(f"GitHub Pages on päällä: {p.json().get('html_url') or pages_url(repo)}")
    elif p.status_code == 404:
        print("GitHub Pages ei ole vielä päällä: Settings -> Pages -> Branch: main, / (root) -> Save.")
    else:
        print(f"Sivun osoite (kun Pages on päällä): {pages_url(repo)}")


def publish_monthly(gh, repo, data_path, page_path, dry=False):
    if not os.path.exists(data_path):
        sys.exit(f"Tiedostoa {data_path} ei löytynyt. Aja ensin run_monthly.bat.")
    data = open(data_path, "rb").read()
    ds = json.loads(data)
    if dry:
        print(f"{data_path}: {len(ds['players'])} pelaajaa, {len(ds['days'])} kierrosta (ei lähetetty).")
        return
    try:
        res = []
        if os.path.exists(page_path):
            res.append(("sivu", gh.put("monthly.html", open(page_path, "rb").read(), "Kuukausikone: sivun päivitys")))
            gh.put(".nojekyll", b"", "GitHub Pages: ei Jekyll-käsittelyä")
        res.append(("data", gh.put("data/monthly.json", data, f"Monthly {ds['days'][0][0]}– ({ds['updated']})")))
    except Exception as e:                                   # noqa: BLE001
        sys.exit(f"Sivun päivitys epäonnistui: {e}")
    print("Kuukausikone: " + ", ".join(f"{k} {v}" for k, v in res) + f". {len(ds['days'])} kierrosta jäljellä.")
    print(f"  {pages_url(repo)}monthly.html  (näkyy noin minuutin kuluttua)")


GAME_MK = ("koti", "vieras", "yli5.5", "alle5.5", "yli6.5", "alle6.5")


def attach_paf(ds, pg, out_dir, log=print):
    """Liittää paf_odds.py:n kertoimet sivun avaimiin: pelaajat "<id>|pts1" jne., ottelut "NJD-CBJ|koti" jne.
    Nimet täsmätään saman ottelun joukkueiden pelaajiin (syntymävuosi jos annettu, muuten koko nimi, sitten
    sukunimi + etukirjain jos yksiselitteinen). Samannimisten (YYYY)-törmäykset erotetaan syntymävuodella
    tai maaliodotuksen ja kertoimen järjestyksellä."""
    path = os.path.join(out_dir, "paf_odds.json")
    if not os.path.exists(path):
        return
    po = json.load(open(path, encoding="utf-8"))
    if po.get("date") != ds.get("date"):
        log(f"  Pafin kertoimet ovat päivältä {po.get('date')}, mallin data {ds.get('date')}: ei liitetty.")
        return
    import unicodedata
    import sources as SRC

    def nk(x):
        x = re.sub(r"\s*\([^)]*\)", "", str(x or ""))
        x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()
        return " ".join("".join(c if c.isalpha() else " " for c in x).split())

    def byear(x):
        m = re.search(r"\((\d{4})\)", str(x or ""))
        return int(m.group(1)) if m else None

    full, last_init, by_full, by_li, pid_mu, pid_by = {}, {}, {}, {}, {}, {}
    for r in pg:
        if (r.get("Position") or "") == "goalkeeper":
            continue
        t = SRC.team_code_any(r.get("Club"))
        pid = int(float(r["PlayerID"]))
        fn, ln = nk(r.get("FName", "")), nk(r.get("Name", ""))
        fn_full = nk(f"{fn} {ln}")
        full.setdefault((t, fn_full), []).append(pid)
        if ln:
            last_init.setdefault((t, ln.split(" ")[-1], fn[:1]), set()).add(pid)
        bv = r.get("birth_year")
        if bv not in (None, "", "nan"):
            try:
                bi = int(float(bv))
                pid_by[pid] = bi
                by_full[(t, fn_full, bi)] = pid
                if ln:
                    by_li.setdefault((t, ln.split(" ")[-1], fn[:1], bi), set()).add(pid)
            except (ValueError, TypeError):
                pass
        try:
            pid_mu[pid] = float(r.get("mu_g") or r.get("mu_pts") or 0.0)
        except (ValueError, TypeError):
            pid_mu[pid] = 0.0

    # Havaitse samannimiset (YYYY)-parit samassa ottelussa (esim. Elias Pettersson (1998) vs (2004))
    year_groups = {}
    for r in po.get("rows", []):
        if r["mk"] in GAME_MK:
            continue
        by = byear(r["who"])
        if by is not None:
            year_groups.setdefault((r.get("g", ""), nk(r["who"])), set()).add(by)
    colliding = {k for k, ys in year_groups.items() if len(ys) > 1}

    odds, exact_keys, miss = {}, set(), []
    col_buckets = {}
    for r in po.get("rows", []):
        if r["mk"] in GAME_MK:
            odds[f"{r['who']}|{r['mk']}"] = [r["o"], r.get("ov")]
            continue
        g = str(r.get("g", ""))
        teams = g.split("-")
        n = nk(r["who"])
        by = byear(r["who"])
        # 1. Jos Paf antaa syntymävuoden (YYYY) ja mallissa on birth_year, täsmää sillä ensin
        if by is not None and pid_by:
            pid = next((by_full[(t, n, by)] for t in teams if (t, n, by) in by_full), None)
            if pid is None and n:
                parts = n.split(" ")
                c = set().union(*[by_li.get((t, parts[-1], parts[0][:1], by), set()) for t in teams])
                pid = next(iter(c)) if len(c) == 1 else None
            if pid is not None:
                key = f"{pid}|{r['mk']}"
                exact_keys.add(key)
                odds[key] = [r["o"], r.get("ov")]
                continue
            # Jos joukkueissa on samannimisiä joilla birth_year tiedossa mutta eri vuosi -> ohita väärä vuosi
            parts = n.split(" ") if n else []
            any_same = set().union(*[last_init.get((t, parts[-1], parts[0][:1]), set()) for t in teams]) if parts else set()
            if any_same and all(p in pid_by for p in any_same):
                miss.append(r["who"])
                continue
        # 2. Ilman birth_year-tietoa: kerää törmäävät (g, n)-rivit paritettavaksi kertoimen ja mu_g:n mukaan
        if (g, n) in colliding:
            col_buckets.setdefault((g, r["mk"], n), []).append(r)
            continue
        # 3. Normaali täsmäys: tarkka koko nimi (jos yksiselitteinen), muuten sukunimi + etukirjain
        exact_cands = [p for t in teams for p in full.get((t, n), ())]
        pid = exact_cands[0] if len(exact_cands) == 1 else None
        exact = pid is not None
        if pid is None and not exact_cands and n:
            parts = n.split(" ")
            c = set().union(*[last_init.get((t, parts[-1], parts[0][:1]), set()) for t in teams])
            pid = next(iter(c)) if len(c) == 1 else None
        if pid is None:
            miss.append(r["who"])
            continue
        key = f"{pid}|{r['mk']}"
        if exact:
            exact_keys.add(key)
        elif key in exact_keys:
            continue
        odds[key] = [r["o"], r.get("ov")]

    # Parita törmäävät (YYYY)-ryhmät (kun birth_year ei ollut mallissa)
    for (g, mk, n), rlist in col_buckets.items():
        teams = g.split("-")
        parts = n.split(" ") if n else []
        cands = sorted(set().union(*[last_init.get((t, parts[-1], parts[0][:1]), set()) for t in teams]) if parts else set(),
                       key=lambda p: -pid_mu.get(p, 0.0))
        rlist = sorted(rlist, key=lambda x: float(x["o"]))
        if len(cands) == 1 and len(rlist) > 1:
            # Yksi ehdokas listassa: valitse rivi jonka kerroin on lähimpänä odotettua reilua kerrointa
            p0 = cands[0]
            mu0 = max(pid_mu.get(p0, 0.05), 0.02)
            fair_o = 1.0 / (1.0 - math.exp(-mu0))
            best = min(rlist, key=lambda x: abs(math.log(float(x["o"]) / fair_o)))
            odds[f"{p0}|{mk}"] = [best["o"], best.get("ov")]
        else:
            for p0, rr in zip(cands, rlist):
                odds[f"{p0}|{mk}"] = [rr["o"], rr.get("ov")]

    ds["paf"] = {"fetched": po.get("fetched"), "o": odds}
    log(f"  Pafin kertoimet: {len(odds)} liitetty" + (f", {len(set(miss))} nimeä ei tunnistettu (esim. {', '.join(sorted(set(miss))[:4])})" if miss else ""))


def publish_bets(gh, repo, out_dir, dry=False):
    """Vedonlyöntisivun pelaajat kaikista illan otteluista (run_betting.bat: malli koko liigan pelaajalistalla).
    Sivu käyttää näitä vedonlyöntiosiossa, kun päivä on sama kuin illan dailyn datassa."""
    pg = read_csv(os.path.join(out_dir, "expected_points_per_game.csv"))
    if not pg:
        sys.exit(f"Tiedostoa expected_points_per_game.csv ei löytynyt kansiosta {out_dir}. Aja ensin run_betting.bat.")
    gm = read_csv(os.path.join(out_dir, "expected_games.csv")) or []
    ds = build_dataset(pg, gm)
    ds["kind"] = "bets"
    attach_paf(ds, pg, out_dir)
    tpath = os.path.join(out_dir, "tickets.json")
    if os.path.exists(tpath):
        try:
            tk = json.load(open(tpath, encoding="utf-8"))
            if tk.get("date") == ds.get("date"):
                ds["tickets"] = tk
        except (OSError, ValueError):
            pass
    data = json.dumps(ds, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if dry:
        out = os.path.join(out_dir, "bets.json")
        open(out, "wb").write(data)
        print(f"Kirjoitettu {out}: {len(ds['players'])} pelaajaa, {len(ds['games'])} ottelua, päivä {ds['date']}.")
        return
    try:
        page = os.path.join(HERE, "pages", "index.html")
        if os.path.exists(page):                             # sivun uusin versio (osaa lukea bets.json:n)
            gh.put("index.html", open(page, "rb").read(), "Sivun päivitys")
        r = gh.put("data/bets.json", data, f"Vedonlyönti {ds['date']} ({ds['updated']})")
    except Exception as e:                                   # noqa: BLE001
        sys.exit(f"Vedonlyönnin päivitys epäonnistui: {e}")
    print(f"Pistekone-sivu, vedonlyönti: {r}. {len(ds['players'])} pelaajaa, {len(ds['games'])} ottelua ({ds['date']}).")
    print(f"  {pages_url(repo)}#bets  (näkyy noin minuutin kuluttua)")


def collect_cloud_files(root=HERE):
    """Kerää pilviajoon tarvittavat tiedostot (koodi, workflow, sivu, asetukset, tracking/ ja omistus/)
    sanakirjaksi {polku_repossa: bytes}."""
    files = {}

    def add_file(rel_path, disk_path=None):
        dp = disk_path or os.path.join(root, *rel_path.split("/"))
        if os.path.isfile(dp):
            files[rel_path] = open(dp, "rb").read()

    skip_py = {"calibrate_real.py", "compare_realized.py", "eval_synthetic.py", "fixtures.py"}
    for fn in sorted(os.listdir(root)):
        dp = os.path.join(root, fn)
        if not os.path.isfile(dp):
            continue
        if fn.endswith(".py") and not fn.startswith(("config_vanha_", "test_")) and fn not in skip_py:
            add_file(fn, dp)
        elif fn in ("requirements.txt", "README.md", ".gitignore", "rules.json", "rules_6.json", "rules_daily.json",
                    "rules_monthly.json", "players_daily.csv", "players_monthly.csv", "players_betting.csv",
                    "win_probs.csv", "overrides.csv", "kertoimet.csv", "cloud_daily.json"):
            add_file(fn, dp)
        elif fn.startswith("athletic_") and fn.endswith((".csv", ".xlsx")):
            add_file(fn, dp)

    add_file(".github/workflows/pistekone.yml")
    add_file("pages/index.html")
    add_file("pages/monthly.html")
    if "pages/index.html" in files:
        files["index.html"] = files["pages/index.html"]
    files[".nojekyll"] = b""

    tdir = os.path.join(root, "tracking")
    if os.path.isdir(tdir):
        for fn in sorted(os.listdir(tdir)):
            dp = os.path.join(tdir, fn)
            if os.path.isfile(dp) and fn.endswith((".csv", ".json")):
                add_file(f"tracking/{fn}", dp)
        if "tracking/summary.json" in files:
            files["data/tracking.json"] = files["tracking/summary.json"]

    odir = os.path.join(root, "omistus")
    if os.path.isdir(odir):
        for fn in sorted(os.listdir(odir)):
            dp = os.path.join(odir, fn)
            if os.path.isfile(dp) and fn.endswith(".txt"):
                add_file(f"omistus/{fn}", dp)

    return files


def sync_cloud(gh, repo, dry=False):
    files = collect_cloud_files(HERE)
    total_kb = sum(len(v) for v in files.values()) / 1024
    if dry:
        print(f"Pilvisynkronointi (kuiva-ajo): {len(files)} tiedostoa ({total_kb:.0f} KB) valmiina lähetettäväksi.")
        return
    try:
        n = gh.sync_tree(files, "Pistekone: pilviajo, malli ja seurantahistoria")
    except Exception as e:                                   # noqa: BLE001
        sys.exit(f"Pilvisynkronointi epäonnistui: {e}")
    if n == 0:
        print(f"Repositorio {repo} on jo täysin ajan tasalla ({len(files)} tiedostoa).")
    else:
        print(f"Pilvisynkronointi valmis: {n} tiedostoa päivitetty repositorioon {repo}.")
    print(f"  Sivu: {pages_url(repo)}#data")
    print("  Voit nyt käynnistää Daily- ja Vedonlyöntiajot suoraan Pistekoneen sivulta (Data ja malli -> Pilviajo).")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Päivitä Pistekone-sivu GitHub Pagesiin")
    ap.add_argument("--dir", default=os.path.join(HERE, "output_daily"), help="Mallin tuloskansio")
    ap.add_argument("--page", default=os.path.join(HERE, "pages", "index.html"), help="Sivun HTML")
    ap.add_argument("--check", action="store_true", help="Tarkista asetukset ja yhteys")
    ap.add_argument("--budget", type=float, help="Illan budjetti (run_dfs.bat antaa); sivun oletus")
    ap.add_argument("--max-per-team", type=int, help="Joukkueraja (run_dfs.bat antaa); sivun oletus")
    ap.add_argument("--dry-run", action="store_true", help="Kirjoita latest.json vain koneelle")
    ap.add_argument("--bets", action="store_true",
                    help="Vedonlyönti koko liigasta: lähetä output_bets-kansion luvut tiedostoon data/bets.json (run_betting.bat)")
    ap.add_argument("--monthly", action="store_true",
                    help="Monthly-sivu: lähetä output_monthly/monthly.json ja pages/monthly.html (monthly.py tekee tämän)")
    ap.add_argument("--sync-cloud", action="store_true",
                    help="Vie malli, seuranta ja GitHub Actions -työnkulku GitHubiin selaimesta ajoa varten")
    a = ap.parse_args(argv)

    repo, token = settings()
    if not a.dry_run and (not repo or not token):
        sys.exit("Aseta ensin PISTEKONE_REPO ja PISTEKONE_TOKEN (ohje: python publish.py --help).")
    gh = None if a.dry_run else GitHub(repo, token)
    if a.check:
        check(gh, repo)
        return

    if a.sync_cloud:
        sync_cloud(gh, repo, dry=a.dry_run)
        return

    if a.bets:
        publish_bets(gh, repo, os.path.join(HERE, "output_bets"), dry=a.dry_run)
        return

    if a.monthly:
        publish_monthly(gh, repo, os.path.join(HERE, "output_monthly", "monthly.json"),
                        os.path.join(HERE, "pages", "monthly.html"), dry=a.dry_run)
        return

    pg = read_csv(os.path.join(a.dir, "expected_points_per_game.csv"))
    if not pg:
        sys.exit(f"Tiedostoa expected_points_per_game.csv ei löytynyt kansiosta {a.dir}. Aja ensin run_dfs.bat.")
    gm = read_csv(os.path.join(a.dir, "expected_games.csv")) or []
    ds = build_dataset(pg, gm)
    try:                                                     # illan budjetti ja joukkueraja sivun oletukseksi
        rp = os.environ.get("DFS_RULES", "").strip()        # run_dfs.bat ... 6p
        rp = (rp if os.path.isabs(rp) else os.path.join(HERE, rp)) if rp else ""
        if not rp or not os.path.exists(rp):
            rp = os.path.join(HERE, "rules_daily.json")
            rp = rp if os.path.exists(rp) else os.path.join(HERE, "rules.json")
        rr = json.load(open(rp, encoding="utf-8"))
    except (OSError, ValueError):
        rr = {}
    ds["budget"] = a.budget if a.budget is not None else rr.get("budget")
    ds["max_per_team"] = a.max_per_team if a.max_per_team is not None else rr.get("max_per_team")
    if rr.get("slots"):                                      # pelipaikat sivun optimoijalle (9 tai 6 pelaajaa)
        ds["slots"], ds["size"] = rr["slots"], rr.get("size")
    wp = os.path.join(a.dir, "voitto.json")                 # voittokokoonpano (win.py), jos saman illan
    if os.path.exists(wp):
        try:
            w = json.load(open(wp, encoding="utf-8"))
            if w.get("date") == ds["date"] and os.path.getmtime(wp) >= os.path.getmtime(os.path.join(a.dir, "expected_points_per_game.csv")) - 5:
                ds["win"] = w
        except (OSError, ValueError):
            pass
    op = os.path.join(a.dir, "omistusennuste.json")          # omistusennuste (ownpred.py), jos saman illan
    if os.path.exists(op):
        try:
            o = json.load(open(op, encoding="utf-8"))
            if o.get("date") == ds["date"] and os.path.getmtime(op) >= os.path.getmtime(os.path.join(a.dir, "expected_points_per_game.csv")) - 5:
                ds["own"] = o
        except (OSError, ValueError):
            pass
    data = json.dumps(ds, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if a.dry_run:
        out = os.path.join(a.dir, "latest.json")
        open(out, "wb").write(data)
        print(f"Kirjoitettu {out}: {len(ds['players'])} pelaajaa, {len(ds['games'])} ottelua, päivä {ds['date']}.")
        return

    try:
        res = []
        if os.path.exists(a.page):
            res.append(("sivu", gh.put("index.html", open(a.page, "rb").read(), "Sivun päivitys")))
            gh.put(".nojekyll", b"", "GitHub Pages: ei Jekyll-käsittelyä")
        res.append(("data", gh.put("data/latest.json", data, f"Luvut {ds['date']} ({ds['updated']})")))
        tp = os.path.join(HERE, "tracking", "summary.json")
        if os.path.isdir(os.path.join(HERE, "tracking")):
            try:                                             # seuranta aina ajan tasalle ennen lähetystä
                import track
                track.write_summary()
            except Exception as e:                           # noqa: BLE001
                print(f"  (seurannan yhteenvetoa ei päivitetty: {e})")
        if os.path.exists(tp):
            res.append(("seuranta", gh.put("data/tracking.json", open(tp, "rb").read(), "Seuranta")))
    except Exception as e:                                   # verkkovirhe ei saa kaataa muuta ajoa
        sys.exit(f"Sivun päivitys epäonnistui: {e}")
    print("Pistekone-sivu: " + ", ".join(f"{k} {v}" for k, v in res)
          + f". {len(ds['players'])} pelaajaa, {len(ds['games'])} ottelua ({ds['date']}).")
    print(f"  {pages_url(repo)}  (näkyy noin minuutin kuluttua)")


if __name__ == "__main__":
    main()
