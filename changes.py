"""
Näyttää suurimmat muutokset edelliseen ajoon (output/history/) ja todennäköisen syyn.
Vertailu tehdään xPTS / ottelu -luvulla, joten eri pituiset kierrokset eivät häiritse.

  python changes.py                 # kaksi viimeisintä ajoa
  python changes.py --top 30 --min-change 0.5
  python changes.py --old output/history/expected_points_2026-10-22_0800.csv --new output/history/expected_points_2026-10-22_1800.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def reasons(r):
    out = []
    lab = {1: "1.", 2: "2.", 3: "1.+2.", 0: "ei"}
    if pd.notna(r.get("line_o")) and pd.notna(r.get("line_n")) and r["line_o"] != r["line_n"]:
        out.append(f"ketju {int(r['line_o'])}. -> {int(r['line_n'])}.")
    if pd.notna(r.get("pair_o")) and pd.notna(r.get("pair_n")) and r["pair_o"] != r["pair_n"]:
        out.append(f"pari {int(r['pair_o'])}. -> {int(r['pair_n'])}.")
    if pd.notna(r.get("pp_o")) and pd.notna(r.get("pp_n")) and r["pp_o"] != r["pp_n"]:
        out.append(f"ylivoima {lab.get(int(r['pp_o']), r['pp_o'])} -> {lab.get(int(r['pp_n']), r['pp_n'])}")
    if abs(r.get("avail_n", 1) - r.get("avail_o", 1)) >= 0.2:
        out.append(f"pelaamistod. {r['avail_o']:.0%} -> {r['avail_n']:.0%}")
    if pd.notna(r.get("p_start_n")) and pd.notna(r.get("p_start_o")) and abs(r["p_start_n"] - r["p_start_o"]) >= 0.15:
        out.append(f"aloitustod. {r['p_start_o']:.0%} -> {r['p_start_n']:.0%}")
    if pd.notna(r.get("toi_ES_n")) and pd.notna(r.get("toi_ES_o")) and abs(r["toi_ES_n"] - r["toi_ES_o"]) >= 0.8:
        out.append(f"tasakenttäaika {r['toi_ES_o']:.1f} -> {r['toi_ES_n']:.1f}")
    if pd.notna(r.get("toi_PP_n")) and pd.notna(r.get("toi_PP_o")) and abs(r["toi_PP_n"] - r["toi_PP_o"]) >= 0.4:
        out.append(f"ylivoima-aika {r['toi_PP_o']:.1f} -> {r['toi_PP_n']:.1f}")
    return "; ".join(out) or "vastustaja/kertoimet/data"


def compare(old, new, top=20, min_change=0.3):
    keep = ["PlayerID", "FName", "Name", "Club", "Position", "Price", "e_pts_per_game", "avail",
            "line", "pair", "pp", "toi_ES", "toi_PP", "p_start"]
    o = old[old["round"] == old["round"].min()][[c for c in keep if c in old]]
    n = new[new["round"] == new["round"].min()][[c for c in keep if c in new]]
    m = n.merge(o.drop(columns=[c for c in ("FName", "Name", "Club", "Position", "Price") if c in o]),
                on="PlayerID", suffixes=("_n", "_o"))
    m["delta"] = m["e_pts_per_game_n"] - m["e_pts_per_game_o"]
    m = m[m["delta"].abs() >= min_change]
    m["syy"] = [reasons(r) for _, r in m.iterrows()]
    up = m.sort_values("delta", ascending=False).head(top)
    down = m.sort_values("delta").head(top)
    return up[up["delta"] > 0], down[down["delta"] < 0]


def fmt(df, title):
    lines = [title, f"{'Pelaaja':<26}{'Jouk.':<6}{'Hinta':>6}{'ennen':>7}{'nyt':>7}{'muutos':>8}  syy", "-" * 90]
    for r in df.itertuples(index=False):
        d = r._asdict()
        lines.append(f"{(d['FName'] + ' ' + d['Name'])[:25]:<26}{d['Club']:<6}{d['Price']:>6.1f}{d['e_pts_per_game_o']:>7.1f}"
                     f"{d['e_pts_per_game_n']:>7.1f}{d['delta']:>+8.1f}  {d['syy']}")
    return "\n".join(lines)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Suurimmat xPTS-muutokset edelliseen ajoon")
    ap.add_argument("--dir", default="output/history")
    ap.add_argument("--old")
    ap.add_argument("--new")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-change", type=float, default=0.3, help="xPTS/ottelu-muutoksen alaraja")
    a = ap.parse_args(argv)
    if a.old and a.new:
        f_old, f_new = Path(a.old), Path(a.new)
    else:
        files = sorted(Path(a.dir).glob("expected_points_*.csv"), key=lambda p: p.stat().st_mtime)
        if len(files) < 2:
            sys.exit("Tarvitaan vähintään kaksi ajoa kansiossa " + a.dir)
        f_old, f_new = files[-2], files[-1]
    old, new = pd.read_csv(f_old, encoding="utf-8-sig"), pd.read_csv(f_new, encoding="utf-8-sig")
    if "e_pts_per_game" not in old or "e_pts_per_game" not in new:
        sys.exit("Tiedostoista puuttuu e_pts_per_game.")
    up, down = compare(old, new, a.top, a.min_change)
    print(f"\nVertailu: {f_old.name}  ->  {f_new.name}\n")
    print(fmt(up, "NOUSSEET") + "\n")
    print(fmt(down, "LASKENEET") + "\n")
    if "line" not in old:
        print("(Vanhassa tiedostossa ei ole roolisarakkeita: syyt näkyvät seuraavasta ajosta alkaen.)")


if __name__ == "__main__":
    main()
