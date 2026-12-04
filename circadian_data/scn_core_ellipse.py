r"""
Anatomically constrained core/shell split: a mirrored elliptical core in the ventral SCN (step 1: family + preview)
===================================================================================================================

2026-12-03 (user decision): anatomy is the PRIMARY constraint on the core/shell split, frequency the secondary one.
Literature: the core is ventral (above the optic chiasm) with no shell on its ventral side; whether it sits more
medially or laterally and how round it is varies. Model: per nucleus an elliptical core that
  (i)   has its centre in the VENTRAL HALF of the tissue outline (below the height that halves the outline area),
  (ii)  crosses the VENTRAL BORDER of the outline (the boundary whose outward normal points within 45° of straight
        down), and leaves the tissue only in the ventral half and never across the midline (no shell ventral to the
        core, no core in the other nucleus),
  (iii) covers at most HALF of the tissue area (|ellipse ∩ outline| ≤ ½ |outline|),
  (iii') lies mostly inside the tissue: |ellipse ∩ outline| ≥ FRAC_IN |ellipse| (default 0.7, --frac-in),
  (iv)  contains CELL_FRAC = 20–50 % of the nucleus' cells (literature: VIP ≈ 10 % of SCN cells, plus GRP and
        calretinin neurons in the core; neuron density only ~25 % higher in the shell, Calligaro et al. 2023).
Parameters per nucleus, in its mirrored frame (x_m = distance from the midline, y = dorsal) relative to its outline:
centre (u, v) = fractions of the outline's bounding box (u: medial → lateral, v: ventral edge → up), size
ρ = √(ab) / √area, aspect a/b ≥ 1, tilt θ of the major axis (0: mediolateral, 90°: dorsoventral). The two nuclei get
INDEPENDENT ellipses (2026-12-03: the outlines are often asymmetric); the mirrored family (same parameters in both
nuclei) is the subset admissible in both. Cells inside the ellipse are core.
2026-12-03 (user): PARTLY MIRRORED — the centre (u, v) is shared (mirror-symmetric relative position), size, aspect
and tilt are free per nucleus; (v) ≥ VENTRAL_FRAC = 2/3 of the core's tissue area lies below half-height; (vi) the
ellipse does not reach the outline anywhere in the dorsal half (incl. the midline edge): the shell wraps it dorsally.

NUCLEI are labelled by their side in the dorsal-up display frame (0 = left, 1 = right, the same in every slice; the
anatomical hemisphere is not identifiable from a coronal slice). The lobe labels A/B of scn_common.lobes are cluster
indices in RAW image coordinates (the slices are stored at different rotations), so A is the left nucleus in SCN1 but
the right one in SCN2/3; cells are assigned to a nucleus by their side of the midline here.

outlines: the grey "SCN tissue shape" of Abel et al. 2016 Fig. S6B (row B: no network lines over it), registered to
          our display frame (scn_orientation.display: dorsal up) by an isotropic scale + shift fit of the panel's dot
          pixels to the ttx_wash cells (symmetric chamfer distance). MIDLINE: vertical line (dorsal up) through the
          narrowest part of the silhouette between the two nuclei (centre of the gap if they do not touch). Outline of
          each nucleus = CONVEX HULL of its side of the silhouette, clipped at the midline (no notches, no crossing).
family:   grid over (u, v, ρ, aspect, θ); admissible ellipses per nucleus; per ellipse: core cell fraction and the
          within-nucleus core vs shell TTX-frequency contrast (shell − core median; Mann–Whitney z); pooled contrast
          over random independent pairs and over the mirrored family.
figure:   per slice: outline, cells (TTX frequency), the current planar split (dashed), a sample of admissible
          ellipses and the one with the largest frequency contrast; contrast over the family vs the planar split.
          Candidates are weighted so that every aspect ratio counts equally (a circle has one tilt on the grid).
pilot:    step 2: K_PILOT = 30 distinct partitions per slice (k-medoids, Jaccard distance of the core cell sets, over
          the aspect-weighted sample of the partly mirrored family) + the planar split relabelled by side ('pl'),
          saved as pilot/scn<i>_<name>.npz (ens = 2·nucleus + shell, nucleus 0 = left) for
          scn_coreshell4.py --split <name>; pilot_partitions.png.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_core_ellipse.py [outlines] [family] [figure]
Output: data_paths.MPMF/circadian_data/core_ellipse/{outlines.json, family_scn<i>.npz, core_ellipse_preview.png,
        outline_check.png}
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import data_paths as dp
import scn_common as S
import scn_orientation as OR

OUT = dp.ensure(os.path.join(S.OUT, "core_ellipse"))
JSON = os.path.join(OUT, "outlines.json")
SLICES = (1, 2, 3)
PANELS_B = [(1, 144), (151, 294), (301, 444), (451, 580), (587, 706)]      # frame x of the Fig. S6B panels
ROWS_B = (183, 321)                                                          # frame y of row B (all panels)
CELL_FRAC = (0.2, 0.5)
GRID = dict(u=np.linspace(0.1, 0.9, 9), v=np.linspace(0.0, 0.5, 11), rho=np.linspace(0.25, 0.75, 6),
            asp=(1.0, 1.25, 1.5, 2.0, 3.0), th=np.deg2rad(np.arange(0, 180, 30)))
# shape weights: every aspect ratio counts equally (a circle has 1 tilt on the grid, an ellipse len(th) tilts)
shape_weight = lambda C: np.where(C[:, 3] == 1.0, 1.0, 1.0 / GRID["th"].size)
NR = 110                                                                     # raster per nucleus (area tests)
VENTRAL_DEG = 45                                                             # ventral border: normal within ±45° of down
FRAC_IN = float(sys.argv[sys.argv.index("--frac-in") + 1]) if "--frac-in" in sys.argv else 0.7
VENTRAL_FRAC = 2 / 3                                                         # share of the core's tissue below half-height
C_NUC = ("#1b7837", "#762a83")                                               # left, right nucleus


# ─── outlines ────────────────────────────────────────────────────────────────────────────────────
def silhouette(im, p):
    """Tissue mask and dot pixels of Fig. S6B panel p; pixel → figure coordinates (x right, y UP) via the offset."""
    from scipy import ndimage as ndi
    x0, x1 = PANELS_B[p]; y0, y1 = ROWS_B
    sub = np.asarray(im).astype(int)[y0 + 2:y1 - 1, x0 + 2:x1 - 1]
    sat = sub.max(2) - sub.min(2); mean = sub.mean(2)
    grey = (sat < 20) & (mean > 140) & (mean < 225)
    dots = (sat > OR.SAT_MIN) | (sub.max(2) < 90)
    m = ndi.binary_fill_holes(ndi.binary_closing(grey | dots, iterations=2))
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m); sz = ndi.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, 1 + np.where(sz > 0.05 * sz.max())[0])
    dr, dc = np.nonzero(dots)
    return m, np.c_[dc + x0 + 2, -(dr + y0 + 2)].astype(float), (x0 + 2, y0 + 2)


def register(fig_dots, P):
    """Isotropic scale + shift mapping figure pixels onto display coordinates P (symmetric chamfer distance)."""
    from scipy.spatial import cKDTree
    from scipy.optimize import minimize
    lo_f, hi_f = np.percentile(fig_dots, [2, 98], axis=0); lo_p, hi_p = np.percentile(P, [2, 98], axis=0)
    s0 = float(np.mean((hi_p - lo_p) / (hi_f - lo_f))); t0 = 0.5 * (lo_p + hi_p) - s0 * 0.5 * (lo_f + hi_f)
    tf = cKDTree(fig_dots); tp = cKDTree(P); sub = fig_dots[::max(1, fig_dots.shape[0] // 3000)]
    def cost(x):
        s, t = np.exp(x[0]), x[1:]
        return float(np.mean(tf.query((P - t) / s)[0]) + np.mean(tp.query(s * sub + t)[0]) / s)
    r = minimize(cost, np.r_[np.log(s0), t0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, maxiter=4000))
    return float(np.exp(r.x[0])), r.x[1:], float(r.fun)


def clip_halfplane(poly, x_mid, side):
    """Sutherland–Hodgman clip of a polygon to x ≤ x_mid (side 0) or x ≥ x_mid (side 1)."""
    keep = (lambda p: p[0] <= x_mid) if side == 0 else (lambda p: p[0] >= x_mid)
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        if keep(p):
            out.append(p)
        if keep(p) != keep(q):
            t = (x_mid - p[0]) / (q[0] - p[0]); out.append(p + t * (q - p))
    return np.array(out)


def outlines():
    from scipy import ndimage as ndi
    from scipy.spatial import ConvexHull
    from matplotlib.path import Path
    import scn_coreshell_frequency as CF
    im = OR.figure_image(); res = {}
    for i in SLICES:
        A, c0 = OR.display(i); wl, _ = OR.wash_cells(i); P = (wl - c0) @ A.T
        m, dxy, (ox, oy) = silhouette(im, i - 1)
        s, t, err = register(dxy, P)
        d = CF.slice_data(i); Pc = (d["xy"] - c0) @ A.T
        rr, cc = np.nonzero(m); Q = s * np.c_[cc + ox, -(rr + oy)] + t                # mask pixels, display frame
        # midline: narrowest part of the silhouette between the two nuclei (S.lobes cluster centroids)
        xc = sorted(Pc[d["lobe"] == L, 0].mean() for L in (0, 1))
        to_col = lambda x: (x - t[0]) / s - ox                                         # display x → panel column
        cols = np.arange(int(np.ceil(to_col(xc[0] + 0.25 * (xc[1] - xc[0])))),
                         int(np.floor(to_col(xc[1] - 0.25 * (xc[1] - xc[0])))) + 1)
        cnt = np.array([(cc == c_).sum() for c_ in cols])                              # tissue height per column
        x_mid = float(s * (cols[cnt == cnt.min()].mean() + ox) + t[0])                 # neck (or centre of the gap)
        nuc, n_in = {}, np.zeros(Pc.shape[0], bool)
        for L in (0, 1):
            side = (Q[:, 0] < x_mid) if L == 0 else (Q[:, 0] > x_mid)
            mL = np.zeros_like(m); mL[rr[side], cc[side]] = True
            lab, n = ndi.label(mL); sz = ndi.sum(mL, lab, range(1, n + 1))
            r_, c_ = np.nonzero(lab == 1 + int(np.argmax(sz)))
            corners = np.vstack([np.c_[c_ + dx, r_ + dy] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)])
            Qc = s * np.c_[corners[:, 0] + ox, -(corners[:, 1] + oy)] + t
            hull = Qc[ConvexHull(Qc).vertices]
            poly = clip_halfplane(hull, x_mid, L)
            nuc[str(L)] = poly.tolist(); n_in |= Path(poly).contains_points(Pc)
        side_c = (Pc[:, 0] > x_mid).astype(int)
        swap = int(np.sum([np.mean(side_c[d["lobe"] == L]) not in (0.0, 1.0) for L in (0, 1)]))
        n_cross = int(min(np.sum(side_c != d["lobe"]), np.sum(side_c == d["lobe"])))
        res[str(i)] = dict(scale=s, shift=t.tolist(), chamfer_px=err, x_mid=x_mid, nuclei=nuc,
                           frac_cells_inside=float(n_in.mean()), n_cells_across_lobe_label=n_cross,
                           lobeA_side=int(round(np.mean(side_c[d["lobe"] == 0]))))
        print(f"SCN{i}: scale {s:.2f} display px / figure px, chamfer {err:.2f} fig px, midline x = {x_mid:+.0f}; "
              f"{n_in.mean():.1%} of fit cells inside the hulls; lobe A = {'left' if res[str(i)]['lobeA_side'] == 0 else 'right'}"
              f" nucleus; {n_cross} fit cells on the other side of the midline than their lobe label", flush=True)
    json.dump(res, open(JSON, "w"), indent=1)
    outline_check(res)


def outline_check(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scn_coreshell_frequency as CF
    fig, axs = plt.subplots(1, len(SLICES), figsize=(9, 3.2))
    im = OR.figure_image()
    for a, i in zip(axs, SLICES):
        r = res[str(i)]; A, c0 = OR.display(i); wl, _ = OR.wash_cells(i); P = (wl - c0) @ A.T
        d = CF.slice_data(i); Pc = (d["xy"] - c0) @ A.T
        m, _, (ox, oy) = silhouette(im, i - 1); rr, cc = np.nonzero(m)
        Q = r["scale"] * np.c_[cc + ox, -(rr + oy)] + np.array(r["shift"])
        a.plot(Q[:, 0], Q[:, 1], ",", color="0.8", zorder=0)
        for L in ("0", "1"):
            q = np.array(r["nuclei"][L]); a.plot(np.r_[q[:, 0], q[0, 0]], np.r_[q[:, 1], q[0, 1]], color=C_NUC[int(L)], lw=1)
        a.axvline(r["x_mid"], color="k", ls=":", lw=0.8)
        a.plot(P[:, 0], P[:, 1], ".", ms=1.5, color="0.55", label="ttx_wash cells")
        a.plot(Pc[:, 0], Pc[:, 1], ".", ms=1.5, color="k", label="fit cells")
        a.set_aspect("equal"); a.set_title(f"SCN{i}: {r['frac_cells_inside']:.0%} inside", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    axs[0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "outline_check.png"), dpi=200); plt.close(fig)


# ─── ellipse family ──────────────────────────────────────────────────────────────────────────────
def load_outlines():
    return json.load(open(JSON))


def nucleus_frame(poly, L, x_mid):
    """Mirrored frame of nucleus L (x_m = distance from the midline, y): bbox, √area, height halving the area."""
    from matplotlib.path import Path
    sgn = -1.0 if L == 0 else 1.0
    q = np.c_[sgn * (poly[:, 0] - x_mid), poly[:, 1]]
    if 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]                                                            # counter-clockwise
    vb, bd = [], []                                                            # ventral border / whole outline, sampled
    for p0, p1 in zip(q, np.roll(q, -1, axis=0)):
        e_ = p1 - p0; L_ = np.hypot(*e_)
        if L_ == 0:
            continue
        n_ = np.array([e_[1], -e_[0]]) / L_                                    # outward normal (CCW polygon)
        pts = p0 + np.linspace(0, 1, max(2, int(L_ / 2)))[:, None] * e_
        bd.append(pts)
        if n_[1] < -np.cos(np.deg2rad(VENTRAL_DEG)):
            vb.append(pts)
    vb, bd = np.vstack(vb), np.vstack(bd)
    lo, hi = q.min(0), q.max(0); W, H = hi - lo
    xs = np.linspace(lo[0] - 0.6 * W, hi[0] + 0.6 * W, NR); ys = np.linspace(lo[1] - 0.6 * H, hi[1] + 0.6 * H, NR)
    X, Y = np.meshgrid(xs, ys); G = np.c_[X.ravel(), Y.ravel()]
    dA = (xs[1] - xs[0]) * (ys[1] - ys[0]); inside = Path(q).contains_points(G); area = inside.sum() * dA
    yv = np.sort(G[inside, 1]); y_half = yv[yv.size // 2]
    return dict(q=q, lo=lo, W=W, H=H, G=G, inside=inside, area=area, s=np.sqrt(area), y_half=y_half,
                sgn=sgn, x_mid=x_mid, vb=vb, db=bd[bd[:, 1] >= y_half], dA=dA)


def in_ellipse(Pm, c, a, b, th):
    dx = Pm - c; ct, st = np.cos(th), np.sin(th)
    return ((dx[..., 0] * ct + dx[..., 1] * st) / a) ** 2 + ((-dx[..., 0] * st + dx[..., 1] * ct) / b) ** 2 <= 1


def ellipse_geom(fr, u, v, rho, asp, th):
    c = fr["lo"] + np.array([u * fr["W"], v * fr["H"]])
    return c, rho * fr["s"] * np.sqrt(asp), rho * fr["s"] / np.sqrt(asp), th


def candidates():
    out = []
    for u in GRID["u"]:
        for v in GRID["v"]:
            for rho in GRID["rho"]:
                for asp in GRID["asp"]:
                    for th in (GRID["th"] if asp > 1 else (0.0,)):
                        out.append((u, v, rho, asp, th))
    return np.array(out)


def slice_cells(i, O):
    """Fit cells of slice i in the display frame, their TTX frequencies, nucleus (side of the midline), frames."""
    import scn_coreshell_frequency as CF
    A, c0 = OR.display(i); d = CF.slice_data(i); Pc = (d["xy"] - c0) @ A.T
    x_mid = O[str(i)]["x_mid"]; nuc = (Pc[:, 0] > x_mid).astype(int)
    fr = {L: nucleus_frame(np.array(O[str(i)]["nuclei"][str(L)]), L, x_mid) for L in (0, 1)}
    Pm = {L: np.c_[fr[L]["sgn"] * (Pc[:, 0] - x_mid), Pc[:, 1]] for L in (0, 1)}
    return d, Pc, nuc, fr, Pm


def centre_id(C):
    """Index of the shared centre (u, v) of each candidate."""
    _, cid = np.unique(np.round(C[:, :2], 6), axis=0, return_inverse=True)
    return cid.ravel()


def mw_z(a_, b_):
    from scipy.stats import mannwhitneyu
    return (mannwhitneyu(a_, b_).statistic - a_.size * b_.size / 2) / \
        np.sqrt(a_.size * b_.size * (a_.size + b_.size + 1) / 12)


def family(i, O=None):
    """Admissible ellipses PER NUCLEUS (independent; the mirrored family = candidates admissible in both nuclei)."""
    O = O or load_outlines()
    d, Pc, nuc, fr, Pm = slice_cells(i, O)
    C = candidates(); n = C.shape[0]; f = d["f"]; N = Pc.shape[0]
    ok = np.ones((n, 2), bool); fA = np.zeros((n, 2)); fin = np.zeros((n, 2)); cfrac = np.zeros((n, 2))
    vfrac = np.zeros((n, 2))
    core = np.zeros((2, n, N), bool); dmed = np.full((n, 2), np.nan); z = np.full((n, 2), np.nan)
    for k, (u, v, rho, asp, th) in enumerate(C):
        for L in (0, 1):
            f_ = fr[L]; c, a, b, t_ = ellipse_geom(f_, u, v, rho, asp, th)
            e = in_ellipse(f_["G"], c, a, b, t_)
            fA[k, L] = (e & f_["inside"]).sum() / f_["inside"].sum()
            fin[k, L] = (e & f_["inside"]).sum() * f_["dA"] / (np.pi * a * b)          # share of the ellipse in tissue
            touch = np.any(in_ellipse(f_["vb"], c, a, b, t_))                          # crosses the ventral border
            dorsal_contact = np.any(in_ellipse(f_["db"], c, a, b, t_))                 # reaches the dorsal-half outline
            out = e & ~f_["inside"]; Gx, Gy = f_["G"][:, 0], f_["G"][:, 1]
            stray = np.any(out & (Gy >= f_["y_half"])) or np.any(out & (Gx < 0) & (Gy >= f_["lo"][1]))
            et = e & f_["inside"]; vfrac[k, L] = (et & (Gy < f_["y_half"])).sum() / max(et.sum(), 1)
            mL = nuc == L; cL = mL & in_ellipse(Pm[L], c, a, b, t_)
            core[L, k] = cL; cfrac[k, L] = cL.sum() / mL.sum()
            ok[k, L] = (c[1] < f_["y_half"] and touch and not dorsal_contact and not stray and fA[k, L] <= 0.5
                        and fin[k, L] >= FRAC_IN and vfrac[k, L] >= VENTRAL_FRAC
                        and CELL_FRAC[0] <= cfrac[k, L] <= CELL_FRAC[1])
            if ok[k, L]:
                fs, fc = f[mL & ~cL], f[cL]
                dmed[k, L] = np.median(fs) - np.median(fc); z[k, L] = mw_z(fs, fc)
    import scn_coreshell4 as C4                                   # current planar split, for reference
    _, ens, _, _, _ = C4.ensembles(i); pc = np.isin(ens, (0, 2))
    pl_dmed = [np.median(f[(nuc == L) & ~pc]) - np.median(f[(nuc == L) & pc]) for L in (0, 1)]
    pl_pool = np.median(f[~pc]) - np.median(f[pc])
    # PARTLY MIRRORED family: shared centre (u, v), per-nucleus size / aspect / tilt; uniform sample of its pairs
    rng = np.random.default_rng(7); cid = centre_id(C); sw = shape_weight(C)
    n0 = np.bincount(cid[ok[:, 0]], minlength=cid.max() + 1); n1 = np.bincount(cid[ok[:, 1]], minlength=cid.max() + 1)
    W0 = np.bincount(cid, weights=sw * ok[:, 0], minlength=cid.max() + 1)
    W1 = np.bincount(cid, weights=sw * ok[:, 1], minlength=cid.max() + 1)
    w = W0 * W1; n_pm = int((n0 * n1).sum())                                  # weighted pair mass per shared centre
    part = ok & (w[cid] > 0)[:, None]                                         # ellipses that occur in some pair
    pool = lambda a_, b_: np.median(f[~(core[0, a_] | core[1, b_])]) - np.median(f[core[0, a_] | core[1, b_]])
    pm_pairs = np.zeros((0, 2), int)
    if n_pm:                                                                  # sample pairs ∝ shape weights
        cs = rng.choice(w.size, 4000, p=w / w.sum())
        pick = lambda L, c_: (lambda kk_: rng.choice(kk_, p=sw[kk_] / sw[kk_].sum()))(np.where(ok[:, L] & (cid == c_))[0])
        pm_pairs = np.array([(pick(0, c_), pick(1, c_)) for c_ in cs])
    pm_pool = np.array([pool(a_, b_) for a_, b_ in pm_pairs])
    k0, k1 = np.where(ok[:, 0])[0], np.where(ok[:, 1])[0]                      # fully independent (reference)
    pairs = np.c_[rng.choice(k0, 4000, p=sw[k0] / sw[k0].sum()), rng.choice(k1, 4000, p=sw[k1] / sw[k1].sum())] \
        if k0.size and k1.size else np.zeros((0, 2), int)
    ind_pool = np.array([pool(a_, b_) for a_, b_ in pairs])
    np.savez_compressed(os.path.join(OUT, f"family_scn{i}.npz"), C=C, cid=cid, ok=ok, part=part, fA=fA, fin=fin,
                        vfrac=vfrac, cfrac=cfrac, core=core, dmed=dmed, z=z, nuc=nuc, planar_dmed=np.array(pl_dmed),
                        planar_pool=pl_pool, planar_cfrac=np.array([pc[nuc == L].mean() for L in (0, 1)]),
                        pm_pairs=pm_pairs, pm_pool=pm_pool, n_pm=n_pm, pairs=pairs, ind_pool=ind_pool)
    print(f"SCN{i} (≥ {FRAC_IN:.0%} inside, ≥ {VENTRAL_FRAC:.0%} below half-height, no dorsal-half contact, core "
          f"{CELL_FRAC[0]:.0%}–{CELL_FRAC[1]:.0%} of cells): {n_pm} partly mirrored configurations "
          f"({int((w > 0).sum())} shared centres)", flush=True)
    for L in (0, 1):
        kL = np.where(part[:, L])[0]; dd = dmed[kL, L]; ww = sw[kL] / sw[kL].sum()     # aspect-weighted statistics
        if kL.size == 0:
            print(f"   {'left ' if L == 0 else 'right'} nucleus: none", flush=True); continue
        o_ = np.argsort(dd); wmed = dd[o_][np.searchsorted(np.cumsum(ww[o_]), 0.5)]
        print(f"   {'left ' if L == 0 else 'right'} nucleus: {kL.size} ellipses ({np.sum(C[kL, 3] == 1)} circles, weight "
              f"{ww[C[kL, 3] == 1].sum():.0%}); core {cfrac[kL, L].min():.2f}–{cfrac[kL, L].max():.2f} of cells; shell − "
              f"core median f {wmed:+.3f} ({dd.min():+.3f} … {dd.max():+.3f}) c/d, shell faster in {ww[dd > 0].sum():.0%}, "
              f"z > 2 in {ww[z[kL, L] > 2].sum():.0%} | planar split {pl_dmed[L]:+.3f}", flush=True)
    if n_pm:
        circ = np.mean([(C[a_, 3] <= 1.25) or (C[b_, 3] <= 1.25) for a_, b_ in pm_pairs])
        print(f"   sampled configurations with a near-circular core (aspect ≤ 1.25) in at least one nucleus: {circ:.0%}")
        print(f"   pooled over the partly mirrored family: median {np.median(pm_pool):+.3f} ({np.percentile(pm_pool, 5):+.3f}"
              f" … {np.percentile(pm_pool, 95):+.3f}, 5–95 %), shell faster in {np.mean(pm_pool > 0):.0%} | independent "
              f"{np.median(ind_pool):+.3f} | planar {pl_pool:+.3f}", flush=True)


# ─── preview ─────────────────────────────────────────────────────────────────────────────────────
def draw_ellipse(a, fr, prm, **kw):
    from matplotlib.patches import Ellipse
    u, v, rho, asp, th = prm; c, ea, eb, t_ = ellipse_geom(fr, u, v, rho, asp, th); sgn = fr["sgn"]
    ang = np.degrees(t_) if sgn > 0 else 180 - np.degrees(t_)
    a.add_patch(Ellipse((fr["x_mid"] + sgn * c[0], c[1]), 2 * ea, 2 * eb, angle=ang, fill=False, **kw))


def figure():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scn_coreshell_geometry as GE
    from prl_style import set_prl_style, PNAS_DOUBLE, pnas_panel_label
    import scn_paper_figures as PF
    set_prl_style("pnas")
    O = load_outlines(); geo = json.load(open(os.path.join(S.OUT, "writeup", "scn_core_shell_geometry.json")))["slices"]
    fig, axs = plt.subplots(3, len(SLICES), figsize=(PNAS_DOUBLE, 6.2),
                            gridspec_kw=dict(height_ratios=(1.5, 1, 1), hspace=0.5, wspace=0.3))
    rng = np.random.default_rng(3)
    for kk, i in enumerate(SLICES):
        F = np.load(os.path.join(OUT, f"family_scn{i}.npz")); ok = F["ok"]
        d, Pc, nuc, fr, Pm = slice_cells(i, O); A, c0 = OR.display(i)
        a = axs[0, kk]
        for L in (0, 1):
            poly = np.array(O[str(i)]["nuclei"][str(L)])
            a.fill(poly[:, 0], poly[:, 1], color="0.9", lw=0, zorder=0)
            a.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]], color=C_NUC[L], lw=0.7)
        a.axvline(O[str(i)]["x_mid"], color="0.5", ls=":", lw=0.6)
        sc = a.scatter(Pc[:, 0], Pc[:, 1], c=d["f"] - np.median(d["f"]), cmap="RdBu_r", vmin=-0.08, vmax=0.08, s=2,
                       lw=0, zorder=2)
        n0 = len(a.collections); PF.core_boundary(a, d, geo[str(i)], GE, A=A, c0=c0)
        for coll in a.collections[n0:]:
            coll.set_linestyle("--"); coll.set_linewidth(0.7)
        PP = F["pm_pairs"]
        if PP.size:
            best = PP[int(np.argmax(F["pm_pool"]))]
            for pr in list(PP[rng.choice(PP.shape[0], min(8, PP.shape[0]), replace=False)]):
                for L in (0, 1):
                    draw_ellipse(a, fr[L], F["C"][pr[L]], lw=0.4, color=C_NUC[L], alpha=0.35, zorder=3)
            for L in (0, 1):
                draw_ellipse(a, fr[L], F["C"][best[L]], lw=1.3, color=C_NUC[L], zorder=4)
                a.plot(fr[L]["x_mid"] + fr[L]["sgn"] * (fr[L]["lo"][0] + F["C"][best[L], 0] * fr[L]["W"]),
                       fr[L]["lo"][1] + F["C"][best[L], 1] * fr[L]["H"], "+", color=C_NUC[L], ms=4, zorder=4)
            a.axhline(np.mean([fr[L]["y_half"] for L in (0, 1)]), color="0.6", lw=0.4, ls="-.")
        allp = np.vstack([np.array(O[str(i)]["nuclei"][L]) for L in ("0", "1")])
        lo, hi = allp.min(0), allp.max(0); pad = 0.06 * (hi - lo)
        a.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); a.set_ylim(lo[1] - 2.5 * pad[1], hi[1] + pad[1])
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"SCN{i}: {int(F['n_pm'])} configurations", fontsize=6)
        a.set_xlabel(r"lateral $\leftarrow$ midline $\rightarrow$ lateral", fontsize=5)
        a.set_ylabel(r"ventral $\rightarrow$ dorsal", fontsize=5)
        if kk == 0:
            pnas_panel_label(a, "A", dx=-10)
        b = axs[1, kk]; bins = np.linspace(-0.04, 0.08, 31)
        for L in (0, 1):
            kL = np.where(F["part"][:, L])[0]
            b.hist(F["dmed"][kL, L], bins=bins, histtype="step", color=C_NUC[L], lw=1.0, weights=shape_weight(F["C"][kL]),
                   label=f"{'left' if L == 0 else 'right'} nucleus")
            b.axvline(float(F["planar_dmed"][L]), color=C_NUC[L], ls="--", lw=0.8)
        b.axvline(0, color="0.5", lw=0.5)
        b.set_xlabel("shell − core median TTX f (c/d)"); b.set_yticks([])
        if kk == 0:
            b.set_ylabel("ellipses per nucleus"); b.legend(frameon=False, fontsize=4.8, loc="upper left")
            pnas_panel_label(b, "B", dx=-10)
        c_ = axs[2, kk]
        if F["pm_pool"].size:
            c_.hist(F["pm_pool"], bins=bins, color="#9ecae1", lw=0, density=True, label="mirrored centres")
        c_.hist(F["ind_pool"], bins=bins, histtype="step", color="#08519c", lw=0.9, density=True,
                label="independent ellipses")
        c_.axvline(float(F["planar_pool"]), color="k", ls="--", lw=0.9, label="planar split")
        c_.axvline(0, color="0.5", lw=0.5)
        c_.set_xlabel("pooled shell − core median TTX f (c/d)"); c_.set_yticks([])
        if kk == 0:
            c_.set_ylabel("density"); c_.legend(frameon=False, fontsize=4.8, loc="upper left")
            pnas_panel_label(c_, "C", dx=-10)
        if kk == len(SLICES) - 1:
            cb2 = fig.colorbar(sc, ax=a, fraction=0.045, pad=0.02, ticks=[-0.08, 0, 0.08])
            cb2.set_label("TTX f − median (c/d)", fontsize=5)
    fig.savefig(os.path.join(OUT, "core_ellipse_preview.png"), dpi=250); plt.close(fig)


# ─── pilot partitions (step 2) ───────────────────────────────────────────────────────────────────
PILOT = dp.ensure(os.path.join(OUT, "pilot"))
K_PILOT = 30


def kmedoids(D, K, rng, n_iter=100):
    """k-medoids (k-means++ seeding, alternating assignment / medoid update) on a distance matrix D."""
    n = D.shape[0]; med = [int(rng.integers(n))]
    while len(med) < K:
        d2 = D[:, med].min(1) ** 2
        med.append(int(rng.choice(n, p=d2 / d2.sum())) if d2.sum() > 0 else int(rng.integers(n)))
    med = np.array(med)
    for _ in range(n_iter):
        lab = np.argmin(D[:, med], axis=1)
        new = np.array([np.where(lab == k)[0][np.argmin(D[np.ix_(lab == k, lab == k)].sum(1))] if np.any(lab == k)
                        else med[k] for k in range(K)])
        if np.array_equal(np.sort(new), np.sort(med)):
            break
        med = new
    return med, np.argmin(D[:, med], axis=1)


def pilot(i, O=None):
    """K_PILOT distinct core/shell partitions of slice i from the (aspect-weighted) partly mirrored family, chosen as
    k-medoids of the sampled configurations under the Jaccard distance of their core cell sets; plus the planar split
    ('pl', relabelled by nucleus side). Saved as pilot/scn<i>_<name>.npz with ens = 2·nucleus + shell (0 = left)."""
    O = O or load_outlines()
    F = np.load(os.path.join(OUT, f"family_scn{i}.npz")); core, nuc, C = F["core"], F["nuc"], F["C"]
    PP = F["pm_pairs"]; X = np.array([core[0, a_] | core[1, b_] for a_, b_ in PP])
    key, first, cnt = np.unique(np.packbits(X, axis=1), axis=0, return_index=True, return_counts=True)
    Xu, Pu, wu = X[first], PP[first], cnt / cnt.sum()                         # distinct partitions, sample weights
    inter = Xu.astype(float) @ Xu.T.astype(float); sz = Xu.sum(1)
    D = 1 - inter / (sz[:, None] + sz[None] - inter)                          # Jaccard distance of the core sets
    med, lab = kmedoids(D, min(K_PILOT, Xu.shape[0]), np.random.default_rng(11))
    f = F["dmed"]; out = []
    for k, m in enumerate(med):
        cmask = Xu[m]; ens = 2 * nuc + (~cmask).astype(int)
        name = f"e{k:02d}"
        np.savez(os.path.join(PILOT, f"scn{i}_{name}.npz"), ens=ens, core=cmask, nuc=nuc, params=C[Pu[m]],
                 weight=float(wu[lab == k].sum()), n_members=int((lab == k).sum()))
        out.append((name, cmask, ens))
    import scn_coreshell4 as C4
    _, ens_pl, _, _, _ = C4.ensembles(i); pc = np.isin(ens_pl, (0, 2))
    np.savez(os.path.join(PILOT, f"scn{i}_pl.npz"), ens=2 * nuc + (~pc).astype(int), core=pc, nuc=nuc,
             params=np.full((2, 5), np.nan), weight=0.0, n_members=0)
    d_med = D[np.ix_(med, med)][np.triu_indices(med.size, 1)]
    print(f"SCN{i}: {Xu.shape[0]} distinct partitions in {PP.shape[0]} sampled configurations → {med.size} medoids; "
          f"Jaccard distance between medoids {d_med.min():.2f}–{d_med.max():.2f} (median {np.median(d_med):.2f}); "
          f"within-cluster median {np.median(D[np.arange(D.shape[0]), med[lab]]):.2f}; medoid core share "
          f"{min(o[1].mean() for o in out):.2f}–{max(o[1].mean() for o in out):.2f}", flush=True)


def pilot_figure():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scn_coreshell_geometry as GE
    from prl_style import set_prl_style, PNAS_DOUBLE, pnas_panel_label
    import scn_paper_figures as PF
    set_prl_style("pnas")
    O = load_outlines(); geo = json.load(open(os.path.join(S.OUT, "writeup", "scn_core_shell_geometry.json")))["slices"]
    fig, axs = plt.subplots(1, len(SLICES), figsize=(PNAS_DOUBLE, 2.6), gridspec_kw=dict(wspace=0.25))
    for kk, i in enumerate(SLICES):
        d, Pc, nuc, fr, Pm = slice_cells(i, O); A, c0 = OR.display(i); a = axs[kk]
        P = [np.load(os.path.join(PILOT, f"scn{i}_e{k:02d}.npz")) for k in range(K_PILOT)
             if os.path.exists(os.path.join(PILOT, f"scn{i}_e{k:02d}.npz"))]
        share = np.mean([p_["core"] for p_ in P], axis=0)
        for L in (0, 1):
            poly = np.array(O[str(i)]["nuclei"][str(L)])
            a.fill(poly[:, 0], poly[:, 1], color="0.93", lw=0, zorder=0)
            a.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]], color=C_NUC[L], lw=0.7)
            for p_ in P:
                draw_ellipse(a, fr[L], p_["params"][L], lw=0.35, color=C_NUC[L], alpha=0.4, zorder=3)
        sc = a.scatter(Pc[:, 0], Pc[:, 1], c=share, cmap="Blues", vmin=0, vmax=1, s=3, lw=0.2, edgecolors="0.5",
                       zorder=2)
        n0 = len(a.collections); PF.core_boundary(a, d, geo[str(i)], GE, A=A, c0=c0)
        for coll in a.collections[n0:]:
            coll.set_linestyle("--"); coll.set_linewidth(0.7)
        allp = np.vstack([np.array(O[str(i)]["nuclei"][L]) for L in ("0", "1")])
        lo, hi = allp.min(0), allp.max(0); pad = 0.06 * (hi - lo)
        a.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); a.set_ylim(lo[1] - 2.5 * pad[1], hi[1] + pad[1])
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"SCN{i}: {len(P)} pilot partitions", fontsize=6.5)
        a.set_xlabel(r"lateral $\leftarrow$ midline $\rightarrow$ lateral", fontsize=5)
        a.set_ylabel(r"ventral $\rightarrow$ dorsal", fontsize=5)
    cb = fig.colorbar(sc, ax=axs[-1], fraction=0.045, pad=0.02); cb.set_label("share of partitions with cell in core",
                                                                             fontsize=5)
    fig.savefig(os.path.join(OUT, "pilot_partitions.png"), dpi=250); plt.close(fig)


if __name__ == "__main__":
    st = [s_ for s_ in ("outlines", "family", "figure", "pilot") if s_ in sys.argv] or ["outlines", "family", "figure"]
    if "outlines" in st:
        outlines()
    if "family" in st:
        O = load_outlines()
        for i in SLICES:
            family(i, O)
    if "figure" in st:
        figure()
    if "pilot" in st:
        O = load_outlines()
        for i in SLICES:
            pilot(i, O)
        pilot_figure()
