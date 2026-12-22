"""
Tulostaa mallin tulokset selkeänä taulukkona: pelaaja, joukkue, xPTS (suurimmasta pienimpään).

Esimerkkejä:
  python show.py                         # 30 parasta terminaaliin
  python show.py --top 50 --html         # 50 parasta selaimessa avautuvalle sivulle (output/top.html)
  python show.py --top 50 --txt          # 50 parasta tekstitiedostoon (output/top.txt)
  python show.py --pos D                 # vain puolustajat (C, W, F = C+W, D, G)
  python show.py --max-price 7           # vain enintään 7.0 hintaiset
  python show.py --club EDM --top 20
  python show.py --round 2
  python show.py --save parhaat.csv      # Excel-yhteensopiva CSV (suomalainen muoto)
"""
import argparse
import datetime as dt
import html
import sys
import webbrowser
from pathlib import Path

import pandas as pd

POS_SHORT = {"center": "C", "winger": "W", "defender": "D", "goalkeeper": "G"}
POS_GROUPS = {"C": ["center"], "W": ["winger"], "F": ["center", "winger"], "D": ["defender"], "G": ["goalkeeper"]}


def render_text(out, rnd, subtitle):
    w = max(len("Pelaaja"), out["Pelaaja"].str.len().max())
    lines = [f"Kierros {rnd}  -  xPTS = odotetut pisteet kierroksella" + (f"  ({subtitle})" if subtitle else ""), "",
             f"{'#':>3}  {'Pelaaja':<{w}}  {'Joukkue':<7} {'Pos':<3} {'Hinta':>5} {'Ott.':>4} {'xPTS':>7} {'xPTS/ott':>9} {'xPTS/hinta':>11}",
             "-" * (w + 59)]
    for r in out.itertuples(index=False):
        lines.append(f"{r[0]:>3}  {r[1]:<{w}}  {r[2]:<7} {r[3]:<3} {r[4]:>5.1f} {r[5]:>4} {r[6]:>7.1f} {r[7]:>9.1f} {r[8]:>11.2f}")
    return "\n".join(lines)


HTML = """<!doctype html>
<html lang="fi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>xPTS - kierros {rnd}</title>
<style>
:root {{ --bg:#ffffff; --fg:#1b1f24; --mut:#6b7280; --line:#e5e7eb; --zebra:#f6f7f9; --bar:#bfdbfe; --head:#f0f2f5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171c; --fg:#e6e8eb; --mut:#9aa3ad; --line:#2a2f37; --zebra:#1a1e24; --bar:#1e3a5f; --head:#1f242b; }} }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:15px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif; }}
h1 {{ margin:0 0 4px; font-size:22px; }} .sub {{ color:var(--mut); margin-bottom:16px; }}
input {{ padding:7px 10px; margin-bottom:12px; width:260px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); }}
.wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; max-width:960px; }}
th, td {{ padding:7px 12px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ background:var(--head); position:sticky; top:0; cursor:pointer; user-select:none; }}
th:hover {{ text-decoration:underline; }}
td.l, th.l {{ text-align:left; }} tbody tr:nth-child(even) {{ background:var(--zebra); }}
td.x {{ font-weight:600; background:linear-gradient(90deg, var(--bar) var(--w), transparent var(--w)); }}
.foot {{ color:var(--mut); margin-top:14px; font-size:13px; }}
</style></head><body>
<h1>xPTS - kierros {rnd}</h1>
<div class="sub">{subtitle}Odotetut pisteet kierroksella, suurimmasta pienimpään. Klikkaa otsikkoa järjestääksesi.</div>
<input id="q" placeholder="Hae pelaajaa tai joukkuetta…" autocomplete="off">
<div class="wrap"><table id="t"><thead><tr>
<th class="l">#</th><th class="l">Pelaaja</th><th class="l">Joukkue</th><th class="l">Pos</th>
<th>Hinta</th><th>Ott.</th><th>xPTS</th><th>xPTS/ott</th><th>xPTS/hinta</th></tr></thead><tbody>
{rows}</tbody></table></div>
<div class="foot">Luotu {stamp}. Lähteet: MoneyPuck.com, NHL, Daily Faceoff.</div>
<script>
const t=document.getElementById('t'), tb=t.tBodies[0];
document.getElementById('q').addEventListener('input',e=>{{const s=e.target.value.toLowerCase();
  for(const r of tb.rows) r.style.display=r.textContent.toLowerCase().includes(s)?'':'none';}});
t.tHead.querySelectorAll('th').forEach((th,i)=>th.addEventListener('click',()=>{{
  const dir=th.dataset.dir==='asc'?'desc':'asc'; t.tHead.querySelectorAll('th').forEach(x=>delete x.dataset.dir); th.dataset.dir=dir;
  const rows=[...tb.rows], num=!th.classList.contains('l')||i===0;
  rows.sort((a,b)=>{{const x=a.cells[i].dataset.v, y=b.cells[i].dataset.v;
    const c=num?(parseFloat(x)-parseFloat(y)):x.localeCompare(y,'fi'); return dir==='asc'?c:-c;}});
  rows.forEach(r=>tb.appendChild(r));}}));
</script></body></html>
"""


def render_html(out, rnd, subtitle):
    mx = max(float(out["xPTS"].max()), 1e-9)
    rows = []
    for r in out.itertuples(index=False):
        cells = [(r[0], f"{r[0]}", "l", ""), (r[1], html.escape(r[1]), "l", ""), (r[2], html.escape(str(r[2])), "l", ""),
                 (r[3], html.escape(str(r[3])), "l", ""), (r[4], f"{r[4]:.1f}", "", ""), (r[5], f"{r[5]}", "", ""),
                 (r[6], f"{r[6]:.1f}", "x", f' style="--w:{100 * r[6] / mx:.0f}%"'), (r[7], f"{r[7]:.1f}", "", ""),
                 (r[8], f"{r[8]:.2f}", "", "")]
        rows.append("<tr>" + "".join(
            f'<td class="{c}"{s} data-v="{html.escape(str(v))}">{txt}</td>' for v, txt, c, s in cells) + "</tr>")
    return HTML.format(rnd=rnd, subtitle=(html.escape(subtitle) + ". ") if subtitle else "", rows="\n".join(rows),
                       stamp=dt.datetime.now().strftime("%d.%m.%Y klo %H.%M"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # Windowsin konsolille ääkköset
    ap = argparse.ArgumentParser(description="Näytä xPTS-tulokset järjestyksessä")
    ap.add_argument("--file", default="output/expected_points_rounds.csv")
    ap.add_argument("--round", type=int, help="Kierros (oletus: ensimmäinen)")
    ap.add_argument("--top", type=int, default=30, help="Rivien määrä (oletus 30)")
    ap.add_argument("--pos", choices=sorted(POS_GROUPS), type=str.upper, help="C, W, F (=C+W), D tai G")
    ap.add_argument("--club", help="Joukkue, esim. EDM")
    ap.add_argument("--max-price", type=float, help="Hinnan yläraja")
    ap.add_argument("--min-games", type=int, default=1, help="Vähintään näin monta ottelua kierroksella")
    ap.add_argument("--save", help="Tallenna lista CSV-tiedostoon (suomalainen Excel-muoto)")
    ap.add_argument("--html", nargs="?", const="output/top.html", metavar="TIEDOSTO",
                    help="Kirjoita HTML-sivu ja avaa se selaimessa (oletus output/top.html)")
    ap.add_argument("--txt", nargs="?", const="output/top.txt", metavar="TIEDOSTO",
                    help="Kirjoita tekstitiedosto (oletus output/top.txt)")
    ap.add_argument("--no-open", action="store_true", help="Älä avaa HTML-sivua automaattisesti")
    ap.add_argument("--quiet", action="store_true", help="Älä tulosta taulukkoa terminaaliin")
    a = ap.parse_args()

    df = pd.read_csv(a.file, encoding="utf-8-sig")
    rnd = a.round if a.round is not None else df["round"].min()
    df = df[(df["round"] == rnd) & (df["games"] >= a.min_games)]
    filt = []
    if a.pos:
        df = df[df["Position"].isin(POS_GROUPS[a.pos])]
        filt.append(f"pelipaikka {a.pos}")
    if a.club:
        df = df[df["Club"].str.upper() == a.club.upper()]
        filt.append(f"joukkue {a.club.upper()}")
    if a.max_price is not None:
        df = df[df["Price"] <= a.max_price]
        filt.append(f"hinta ≤ {a.max_price:g}")
    if df.empty:
        sys.exit("Ei tuloksia näillä rajauksilla.")
    subtitle = ", ".join(filt)

    out = pd.DataFrame({
        "Pelaaja": (df["FName"].fillna("") + " " + df["Name"]).str.strip(),
        "Joukkue": df["Club"], "Pos": df["Position"].map(POS_SHORT), "Hinta": df["Price"],
        "Ottelut": df["games"], "xPTS": df["e_pts"], "xPTS/ott": df["e_pts_per_game"],
        "xPTS/hinta": df["e_pts_per_price"]}).sort_values("xPTS", ascending=False).head(a.top)
    out.insert(0, "#", range(1, len(out) + 1))

    text = render_text(out, rnd, subtitle)
    if not a.quiet:
        print("\n" + text + "\n")
    if a.txt:
        p = Path(a.txt)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"Tekstitiedosto: {p.resolve()}")
    if a.html:
        p = Path(a.html)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_html(out, rnd, subtitle), encoding="utf-8")
        print(f"HTML-sivu: {p.resolve()}")
        if not a.no_open:
            webbrowser.open(p.resolve().as_uri())
    if a.save:
        out.round(2).to_csv(a.save, index=False, sep=";", decimal=",", encoding="utf-8-sig")
        print(f"Tallennettu: {a.save}")


if __name__ == "__main__":
    main()
