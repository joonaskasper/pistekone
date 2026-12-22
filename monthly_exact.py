"""
Kuukausikone: tarkka vaihtosuunnitelma kokonaislukuoptimoinnilla (scipy / HiGHS).

Ratkaisee koko jäljellä olevan jakson kerralla: joukkue jokaiselle kierrokselle, vaihdot ja säästetyt vaihdot.
Selaimen haku (Kuukausikone-sivu) on nopea mutta likimääräinen; tämä löytää yleensä hieman paremman suunnitelman
ja kertoo ylärajan (parempaa suunnitelmaa ei voi olla olemassa näillä pelaajilla).

Rajaus: pelaajajoukko rajataan parhaisiin (jokaisen pelipaikan kärki + jokaisen kierroksen parhaat), muuten
ongelma olisi liian iso.

Villi kortti (rules["wildcards"], oletus 1): optimoija valitsee kierroksen itse. Kortin kierroksella vaihdot ovat
rajattomat eivätkä kuluta kokonaiskiintiötä; säästetyt vaihdot nollautuvat, ja seuraavalla kierroksella saa taas
yhden uuden vaihdon normaalisti.
"""
import time

import numpy as np


def _players(ds):
    F, D = ds["pfields"], len(ds["days"])
    gi = {k: i for i, k in enumerate(ds["gfields"])}
    out = []
    for row in ds["players"]:
        o = dict(zip(F, row))
        x = np.zeros(D)
        for g in o["g"]:
            x[g[gi["d"]]] += g[gi["x"]] or 0.0
        out.append({"id": o["id"], "pos": o["pos"], "club": o["club"], "price": int(round(o["price"] * 10)), "x": x})
    return out


def solve(ds, from_idx=0, state=None, time_limit=120.0, pool=(12, 35, 35, 45), per_day=4, gap=1e-3, log=print,
          alternatives=0, alt_time=40.0):
    """state: None (aloitusjoukkue vapaasti) tai {"squad": [id], "bank": int, "left": int, "wc_used": bool}.
    Palauttaa {"total", "bound", "squads": [[id] / kierros alkaen from_idx], "wc": villin kortin kierros
    (indeksi alkaen from_idx) tai None, "status", "secs"} tai None.

    Villi kortti: ks. _wc_search."""
    R = ds["rules"]
    wc_ok = not (state or {}).get("wc_used") and int(R.get("wildcards", 1) or 0) > 0
    kw = dict(pool=pool, per_day=per_day, gap=gap, log=log)
    if not wc_ok:
        return _formations(ds, from_idx, state, time_limit, alternatives=alternatives, alt_time=alt_time, **kw)
    return _wc_search(ds, from_idx, state, time_limit, alternatives, alt_time, kw)


def _used(squads, state):
    """Kiintiöön laskettavat vaihdot suunnitelmassa (ensimmäinen kierros verrataan nykyiseen joukkueeseen)."""
    prev = set(state["squad"]) if state else None
    n = 0
    for sq in squads:
        if prev is not None:
            n += len(set(sq) - prev)
        prev = set(sq)
    return n


def _wc_search(ds, from_idx, state, time_limit, alternatives, alt_time, kw):
    """1) Koko jakso yhtenä ongelmana, jossa villin kortin kierros on päätösmuuttuja (tavallinen muodostelma,
    noin 60 % ajasta). 2) Löydetyllä kortin kierroksella k jakso jaetaan kahteen riippumattomaan osaan (ennen k:ta
    ja k:sta loppuun; kortti = vapaa joukkueen valinta ja vaihdot alusta), jotka ovat pienempiä ja ratkeavat
    tarkemmin myös joustavalla muodostelmalla. Parempi suunnitelma palautetaan."""
    import copy
    import time as _t
    log = kw["log"]
    R = ds["rules"]
    D = len(ds["days"])
    T0 = int((state or {}).get("left", R.get("transfers_total", 32)))
    t_start = _t.time()
    base = ds
    Dsl = R["slots"].get("D")
    if isinstance(Dsl, (list, tuple)) and Dsl[0] != Dsl[1]:
        base = copy.deepcopy(ds)
        size = int(base["rules"].get("size") or 9)
        base["rules"]["slots"]["D"] = Dsl[0]
        base["rules"]["slots"]["F"] = size - 1 - Dsl[0]
    log("  Villi kortti mukana: koko jakso, kortin kierros päätösmuuttujana")
    r = _solve(base, from_idx, state, time_limit * 0.6, kw["pool"], kw["per_day"], kw["gap"], log, 0, alt_time,
               wildcard=True)
    if r is None:
        return _formations(ds, from_idx, state, max(10.0, time_limit - (_t.time() - t_start)),
                           alternatives=alternatives, alt_time=alt_time, **kw)
    r["bound"] = None if base is not ds else r.get("bound")      # 2 P -ongelman yläraja ei koske joustavaa
    k = r.get("wc")
    if k is None:
        return r
    k += from_idx
    left = max(10.0, time_limit - (_t.time() - t_start))
    quiet = dict(kw, log=lambda *a: None)
    H = D - from_idx
    pre = None
    if k > from_idx:
        pre = _formations(ds, from_idx, state, max(5.0, left * (k - from_idx) / H), to_idx=k, **quiet)
    if k == from_idx or pre is not None:
        used = _used(pre["squads"], state) if pre else 0
        suf = _formations(ds, k, None, max(5.0, left * (D - k) / H), T_override=T0 - used, **quiet)
        if suf is not None:
            tot = (pre["total"] if pre else 0.0) + suf["total"]
            if tot > r["total"] + 1e-6:
                log(f"  Tarkennus kortin kierroksella: {r['total']:.1f} -> {tot:.1f} xPTS")
                r = {"total": round(tot, 2), "bound": None, "squads": (pre["squads"] if pre else []) + suf["squads"],
                     "wc": k - from_idx, "status": 0, "pool": suf.get("pool")}
    r["secs"] = round(_t.time() - t_start, 1)
    log(f"  Villi kortti kierroksella {ds['days'][k][0]}: {r['total']:.1f} xPTS")
    return r


def _formations(ds, from_idx, state, time_limit, pool=(12, 35, 35, 45), per_day=4, gap=1e-3, log=print,
                alternatives=0, alt_time=40.0, to_idx=None, T_override=None):
    """Kun puolustajien määrä on väli (2-3 P / 5-6 H), haku on isompi eikä aikarajassa aina ehdi yhtä pitkälle.
    Siksi ensin ratkaistaan tavallisella muodostelmalla (2 P) ja sitten joustavalla; parempi palautetaan
    (2 P -suunnitelma on sallittu myös joustavissa säännöissä)."""
    ex = dict(to_idx=to_idx, T_override=T_override)
    Dsl = ds["rules"]["slots"].get("D")
    if isinstance(Dsl, (list, tuple)) and Dsl[0] != Dsl[1]:
        import copy
        base = copy.deepcopy(ds)
        size = int(base["rules"].get("size") or 9)
        base["rules"]["slots"]["D"] = Dsl[0]
        base["rules"]["slots"]["F"] = size - 1 - Dsl[0]
        log(f"  Tavallinen muodostelma ({Dsl[0]} P):")
        r1 = _solve(base, from_idx, state, time_limit * 0.6, pool, per_day, gap, log, 0, alt_time, **ex)
        log(f"  Joustava muodostelma ({Dsl[0]}-{Dsl[1]} P):")
        r2 = _solve(ds, from_idx, state, time_limit * 0.4, pool, per_day, gap, log, alternatives, alt_time, **ex)
        if r1 is None or (r2 is not None and r2["total"] >= r1["total"]):
            return r2
        if r2 is not None:
            if r2.get("alts") is not None:              # vaihtoehdot joustavasta hausta, paitsi sama kuin valittu
                r1["alts"] = [a for a in r2["alts"] if sorted(a["squad0"]) != sorted(r1["squads"][0])]
            if r2.get("bound") is not None:
                r1["bound"] = max(r1["bound"] or 0, r2["bound"])
        return r1
    return _solve(ds, from_idx, state, time_limit, pool, per_day, gap, log, alternatives, alt_time, **ex)


def _solve(ds, from_idx, state, time_limit, pool, per_day, gap, log, alternatives, alt_time, to_idx=None,
           T_override=None, wildcard=False):
    """Yksi kokonaislukuongelma kierroksille [from_idx, to_idx). wildcard=True: villi kortti mukana suoraan
    ongelmassa (hitaampi; solve() käyttää jakoa kahteen osaan)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    R = ds["rules"]
    P = _players(ds)
    D = to_idx if to_idx is not None else len(ds["days"])
    H = D - from_idx
    if H <= 0:
        return None
    byid = {p["id"]: i for i, p in enumerate(P)}
    sq0 = [byid[i] for i in (state or {}).get("squad", []) if i in byid]
    fresh = state is None or len(sq0) != 9
    bank0 = 0 if fresh else int(state.get("bank", 1))
    T = int((state or {}).get("left", R.get("transfers_total", 32))) if T_override is None else int(T_override)

    # pelaajajoukko
    sel = set(sq0)
    xs = np.array([p["x"][from_idx:D] for p in P])
    for pos, n in zip(("G", "D", "C", "W"), pool):
        idx = [i for i, p in enumerate(P) if p["pos"] == pos]
        tot = xs[idx].sum(axis=1)
        sel |= {idx[j] for j in np.argsort(-tot)[:n]}
        for d in range(H):
            sel |= {idx[j] for j in np.argsort(-xs[idx, d])[:per_day] if xs[idx[j], d] > 0}
    keep = {byid[i] for i in (R.get("keep") or []) if i in byid}     # pidä koko jakson (esim. maalivahti)
    sel |= keep
    pool_idx = sorted(sel)
    n = len(pool_idx)
    NX = n * H
    X = lambda k, d: k * H + d                       # noqa: E731
    IN = lambda k, d: NX + k * H + d                 # noqa: E731
    OUT = lambda k, d: 2 * NX + k * H + d            # noqa: E731
    W = lambda d: 3 * NX + d                         # noqa: E731  villi kortti kierroksella d (0/1)
    TT = lambda d: 3 * NX + H + d                    # noqa: E731  kiintiöön laskettavat vaihdot kierroksella d
    B = lambda d: 3 * NX + 2 * H + d                 # noqa: E731  käytettävissä olevat vaihdot kierroksen d alussa
    nv = 3 * NX + 3 * H
    wc_left = 0 if (not wildcard or (state or {}).get("wc_used")) else int(R.get("wildcards", 1) or 0)
    bank_max = int(R.get("bank_max", 32))
    c = np.zeros(nv)
    for k, i in enumerate(pool_idx):
        c[k * H:(k + 1) * H] = -xs[i]

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(cs, vs, l, h):
        nonlocal r
        rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs); lo.append(l); hi.append(h); r += 1

    in_sq0 = set(sq0)
    for k, i in enumerate(pool_idx):
        if not fresh:                                # x[k,0] - s0 = in - out
            add([X(k, 0), IN(k, 0), OUT(k, 0)], [1, -1, 1], 1.0 if i in in_sq0 else 0.0, 1.0 if i in in_sq0 else 0.0)
        for d in range(1, H):
            add([X(k, d), X(k, d - 1), IN(k, d), OUT(k, d)], [1, -1, -1, 1], 0, 0)
    S = R["slots"]
    rg = lambda v: (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)      # noqa: E731  määrä tai väli [min, max]
    size = int(R.get("size") or 9)
    clubs = sorted({P[i]["club"] for i in pool_idx})
    for d in range(H):
        for pos in ("G", "D", "C", "W"):
            ks = [X(k, d) for k, i in enumerate(pool_idx) if P[i]["pos"] == pos]
            add(ks, [1] * len(ks), *rg(S[pos]))
        ks = [X(k, d) for k, i in enumerate(pool_idx) if P[i]["pos"] in ("C", "W")]
        add(ks, [1] * len(ks), *rg(S["F"]))
        add([X(k, d) for k in range(n)], [1] * n, size, size)
        add([X(k, d) for k in range(n)], [P[i]["price"] for i in pool_idx], 0, int(round(R["budget"] * 10)))
        for cl in clubs:
            ks = [X(k, d) for k, i in enumerate(pool_idx) if P[i]["club"] == cl]
            add(ks, [1] * len(ks), 0, R.get("max_per_team") or 99)
    d0 = 0 if not fresh else 1
    free = R.get("free_per_round", 1)
    # vaihdot: b_d = käytettävissä kierroksen d alussa; t_d = kiintiöön laskettavat (villin kortin kierroksella 0)
    for d in range(d0, H):
        ks = [IN(k, d) for k in range(n)]
        add(ks + [TT(d), W(d)], [1] * len(ks) + [-1, -size], -np.inf, 0)       # sisään <= t_d + 9 w_d
        add([TT(d), B(d)], [1, -1], -np.inf, 0)                                 # t_d <= b_d
        if d + 1 < H:
            add([B(d + 1), B(d), TT(d)], [1, -1, 1], -np.inf, free)             # b_{d+1} <= b_d - t_d + 1
            add([B(d + 1), W(d)], [1, bank_max], -np.inf, bank_max + free)       # kortti: b_{d+1} <= 1
    if d0 < H:
        add([B(d0)], [1], -np.inf, free if fresh else bank0)
        add([TT(d) for d in range(d0, H)], [1] * (H - d0), 0, T)
    add([W(d) for d in range(H)], [1] * H, 0, wc_left)
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    integ = np.zeros(nv)
    integ[:NX] = 1
    integ[3 * NX:3 * NX + H] = 1
    lb, ub = np.zeros(nv), np.ones(nv)
    for k, i in enumerate(pool_idx):
        if i in keep:
            lb[k * H:(k + 1) * H] = 1
    ub[3 * NX + H:3 * NX + 2 * H] = size                    # t_d
    ub[3 * NX + 2 * H:] = bank_max                          # b_d (säästettyjä enintään bank_max)
    wc_from = R.get("wildcard_from")                   # aikaisin sallittu villin kortin kierros (päivämäärä), valinnainen
    for d in range(H):
        if d < d0 or not wc_left or (wc_from and ds["days"][from_idx + d][0] < wc_from):
            ub[W(d)] = 0
    if fresh:
        for k in range(n):
            ub[IN(k, 0)] = ub[OUT(k, 0)] = 0
    t0 = time.time()
    log(f"  Tarkka optimointi: {n} pelaajaa x {H} kierrosta, aikaraja {time_limit:.0f} s ...")
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options={"time_limit": float(time_limit), "disp": False, "mip_rel_gap": gap})
    secs = time.time() - t0
    if res.x is None:
        log(f"  ! Tarkka optimointi ei löytänyt ratkaisua ({res.message})")
        return None
    xv = res.x[:NX].reshape(n, H) > 0.5
    squads = [[P[pool_idx[k]]["id"] for k in range(n) if xv[k, d]] for d in range(H)]
    wv = res.x[3 * NX:3 * NX + H] > 0.5
    wc = int(np.argmax(wv)) if wv.any() else None
    total = float(-res.fun)
    bound = getattr(res, "mip_dual_bound", None)
    bound = float(-bound) if bound is not None and np.isfinite(bound) else None
    log(f"  Tarkka optimointi: {total:.1f} xPTS" + (f" (yläraja {bound:.1f})" if bound else "") + f", {secs:.0f} s"
        + (f", villi kortti kierroksella {from_idx + wc + 1}" if wc is not None else ""))
    out = {"total": round(total, 2), "bound": round(bound, 2) if bound else None, "squads": squads, "wc": wc,
           "status": int(res.status), "secs": round(secs, 1), "pool": n}
    # vaihtoehdot tälle kierrokselle: paras suunnitelma, jonka tämän kierroksen joukkue on eri kuin aiemmissa
    if alternatives and not fresh:
        alts, cuts = [], [[k for k in range(n) if xv[k, 0]]]
        for _ in range(alternatives):
            rr, cc, vv = list(rows), list(cols), list(vals)
            l2, h2 = list(lo), list(hi)
            r2 = r
            for cut in cuts:
                rr.extend([r2] * len(cut)); cc.extend(X(k, 0) for k in cut); vv.extend([1] * len(cut)); l2.append(0); h2.append(8); r2 += 1
            A2 = coo_matrix((vv, (rr, cc)), shape=(r2, nv)).tocsr()
            ra = milp(c, constraints=LinearConstraint(A2, l2, h2), integrality=integ, bounds=Bounds(lb, ub),
                      options={"time_limit": float(alt_time), "disp": False, "mip_rel_gap": gap})
            if ra.x is None:
                break
            xa = ra.x[:NX].reshape(n, H) > 0.5
            cuts.append([k for k in range(n) if xa[k, 0]])
            wa = ra.x[3 * NX:3 * NX + H] > 0.5
            alts.append({"squad0": [P[pool_idx[k]]["id"] for k in cuts[-1]], "total": round(float(-ra.fun), 2),
                         "squads": [[P[pool_idx[k]]["id"] for k in range(n) if xa[k, d]] for d in range(H)],
                         "wc": int(np.argmax(wa)) if wa.any() else None})
        log(f"  Vaihtoehdot: " + ", ".join(f"{a['total']:.1f}" for a in alts))
        out["alts"] = alts
    return out


def follow(ds_rounds, prev, cur_date, free=1, bank_max=32):
    """Edellisen ajon suunnitelma: tila (joukkue, vaihdot) nykyisen kierroksen alussa, jos suunnitelmaa on seurattu."""
    if not prev or not prev.get("squads"):
        return None
    dates = prev["dates"]
    if cur_date not in dates:
        return None
    j = dates.index(cur_date)
    if j == 0:
        return prev.get("state")
    st = prev.get("state")
    bank = 0 if st is None else st["bank"]
    left = (st or {}).get("left", 32)
    wc_used = bool((st or {}).get("wc_used"))
    prev_sq = None if st is None else set(st["squad"])
    for d in range(j):
        sq = set(prev["squads"][d])
        if prev.get("wc") == d and prev_sq is not None:     # villi kortti: vaihdot eivät kulu, säästetyt nollautuvat
            bank, wc_used = 0, True
        elif prev_sq is not None:
            t = len(sq - prev_sq)
            bank -= t
            left -= t
        bank = min(bank + free, bank_max)
        prev_sq = sq
    return {"squad": sorted(prev_sq), "bank": bank, "left": left, "wc_used": wc_used}
