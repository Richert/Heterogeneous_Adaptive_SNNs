r"""
Dorsoventral orientation of the SCN slices, recovered from Abel et al. 2016 (PNAS 113:4512), Fig. S6
====================================================================================================

The data set (scn-resynchronization-data-2016) has no orientation metadata, and the slices are stored at different
rotations (the lobes lie side by side in SCN1/2, stacked in SCN3, diagonal in SCN4/5). Abel et al. Fig. S6B shows the
MIC node-degree map of every slice with "the third ventricle oriented at the top of each network", i.e. DORSAL UP.

match:  per slice, the ttx_wash cells (the cell set of the MIC matrices) are coloured by node degree (MIC above the
        README threshold), rotated in ROT_STEP steps, with and without mirroring, and compared with the digitised
        Fig. S6B panel on a G×G grid spanning the 2–98 % extent of each point set: score = r(cell density) + r(mean
        degree). The best transform A (rotation, or rotation∘mirror) maps raw coordinates into Abel's display frame:
        P = (xy − c) @ A.T has dorsal = +y and Abel's left/right. D = A.T @ (0, 1) is the dorsal unit vector in raw
        coordinates. (2026-12-02: rotation only wins in all five slices, r = 0.79–0.94 density / 0.93–0.95 degree.)
dv:     where the frequency-defined core/shell split of scn_coreshell_geometry lies on the anatomical axes (dorsal
        coordinate along D, medial coordinate −x' of GE.frame; lobe-centred, in units of the lobe's RMS radius), and the
        TTX frequency and MIC degree along the dorsal coordinate (axis fixed in advance, so no search penalty).
        Result (SCN_REVIEW §36): the fast group is the DORSOMEDIAL shell in SCN1–3, but the VENTRAL edge in SCN4/5.
figure: Abel's panel | our degree map in the matched frame | the mirrored alternative | core/shell in the matched frame.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_orientation.py [match] [dv] [figure]
Output: data_paths.MPMF/circadian_data/orientation/{abel2016_figS6.jpg, scn_orientation.json, scn_orientation.png}
API: display(i) -> (A, c) with P = (xy − c) @ A.T (dorsal up); dorsal(i) -> D (raw coordinates)
"""
import os, sys, json, urllib.request
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import data_paths as dp
import scn_common as S

OUT = dp.ensure(os.path.join(S.OUT, "orientation"))
FIG_URL = "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/91b1/4843423/951384e458a8/pnas.1521178113sfig06.jpg"
FIG_FILE = os.path.join(OUT, "abel2016_figS6.jpg")
FIG_SIZE = (759, 338)
PANELS = [(4, 143), (154, 294), (304, 443), (454, 578), (589, 711)]    # x ranges of the five panels of Fig. S6B
Y0, Y1 = 186, 318                                                      # y range of row B
THR = (0.949, 0.935, 0.9895, 0.968, 0.969)                             # MIC network thresholds (data README)
SLICES = (1, 2, 3, 4, 5)
G = 8
ROT_STEP = 2
SAT_MIN = 70                                                           # colour saturation of a dot pixel (0–255)
JSON = os.path.join(OUT, "scn_orientation.json")


# ─── inputs ──────────────────────────────────────────────────────────────────────────────────────
def figure_image():
    if not os.path.exists(FIG_FILE):
        req = urllib.request.Request(FIG_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(FIG_FILE, "wb") as f:
            f.write(r.read())
    from PIL import Image
    im = Image.open(FIG_FILE).convert("RGB")
    assert im.size == FIG_SIZE, f"unexpected Fig. S6 size {im.size} (panel coordinates assume {FIG_SIZE})"
    return im


def wash_cells(i):
    """ttx_wash cell positions (raw pixels) and MIC node degree."""
    wl = np.loadtxt(os.path.join(S.RAW, "ttx_wash_trajectories", f"scn{i}_TTXwash_locs.csv"), delimiter=",")
    M = np.loadtxt(os.path.join(S.RAW, "raw_mic_scores", f"mic_indiv_scn{i}.csv"), delimiter=",")
    np.fill_diagonal(M, 0)
    return wl, (M > THR[i - 1]).sum(1)


def panel_dots(im, p):
    """Dot pixels of Fig. S6B panel p: positions (x, y up) and the jet value (0–1) of their colour."""
    import matplotlib.pyplot as plt
    x0, x1 = PANELS[p]
    sub = np.asarray(im).astype(float)[Y0:Y1, x0:x1]
    yy, xx = np.nonzero(sub.max(2) - sub.min(2) > SAT_MIN)
    jet = plt.get_cmap("jet")(np.linspace(0, 1, 256))[:, :3] * 255
    rgb = sub[yy, xx]
    v = np.argmin(((rgb[:, None, :] - jet[None]) ** 2).sum(2), axis=1) / 255.0
    return np.c_[xx, -yy].astype(float), v


def degree_value(k):
    """Abel's colour scale: log(k) on [0, 4] (k = 0 at the bottom)."""
    return np.clip(np.log(np.maximum(k, 1)) / 4, 0, 1) * (k > 0)


def grid_maps(P, v):
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    ij = (np.clip((P - lo) / (hi - lo), 0, 0.999) * G).astype(int)
    occ = np.zeros((G, G)); val = np.zeros((G, G))
    np.add.at(occ, (ij[:, 0], ij[:, 1]), 1); np.add.at(val, (ij[:, 0], ij[:, 1]), v)
    return occ / occ.sum(), np.where(occ > 0, val / np.maximum(occ, 1), np.nan)


def _r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def transform(theta_deg, mirror):
    """A with P = (xy − c) @ A.T: optional mirror (y → −y) followed by a rotation by theta."""
    t = np.deg2rad(theta_deg)
    Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return Rm @ (np.diag([1.0, -1.0]) if mirror else np.eye(2))


# ─── stages ──────────────────────────────────────────────────────────────────────────────────────
def match():
    im = figure_image(); out = {}
    for p, i in enumerate(SLICES):
        of, mf = grid_maps(*panel_dots(im, p))
        wl, k = wash_cells(i); c = wl.mean(0); v = degree_value(k)
        best = {}
        for mirror in (False, True):
            for th in np.arange(0, 360, ROT_STEP):
                oo, mo = grid_maps((wl - c) @ transform(th, mirror).T, v)
                r_o, r_d = _r(of, oo), _r(mf, mo)
                if mirror not in best or r_o + r_d > best[mirror][0]:
                    best[mirror] = (r_o + r_d, r_o, r_d, float(th))
        s, r_o, r_d, th = best[False] if best[False][0] >= best[True][0] else best[True]
        mirror = best[True][0] > best[False][0]
        A = transform(th, mirror)
        out[str(i)] = dict(theta_deg=th, mirror=bool(mirror), A=A.tolist(), centre=c.tolist(),
                           dorsal=(A.T @ np.array([0.0, 1.0])).tolist(), r_density=r_o, r_degree=r_d,
                           alt_score=float(best[not mirror][0]), score=float(s))
        print(f"SCN{i}: {'mirror + ' if mirror else ''}rotation {th:.0f}° | r density {r_o:.2f}, degree {r_d:.2f} "
              f"(score {s:.2f}; best {'rotation-only' if mirror else 'mirrored'} {best[not mirror][0]:.2f})", flush=True)
    json.dump(dict(match=out), open(JSON, "w"), indent=1)
    return out


def load():
    if not os.path.exists(JSON):
        match()
    return json.load(open(JSON))


def display(i):
    """(A, c): P = (xy − c) @ A.T puts raw coordinates of slice i into Abel's display frame (dorsal = +y)."""
    m = load()["match"][str(i)]
    return np.array(m["A"]), np.array(m["centre"])


def dorsal(i):
    return np.array(load()["match"][str(i)]["dorsal"])


def split(i, d):
    """Frequency-defined core/shell split of scn_coreshell_geometry (as scn_coreshell4.ensembles) for slice_data d."""
    import scn_coreshell_geometry as GE
    geo = json.load(open(os.path.join(S.OUT, "writeup", "scn_core_shell_geometry.json")))["slices"][str(i)]
    xl, yl, ex, ey = GE.frame(d)
    best = geo["best"]; pr = geo[best]["params"]; sgn = geo[best]["sign"]
    coord = (np.cos(pr["phi"]) * xl + np.sin(pr["phi"]) * yl) if best == "Pm" else np.hypot(xl - pr["a"], yl - pr["b"])
    k = int(np.argmin(np.abs(GE.Q_GRID - pr["q"])))
    low = GE.split_by_quantile(coord, d["lobe"])[k]
    core = low if sgn == 1 else ~low
    return core, xl, yl, ex, ey


def lobe_coords(xy, lobe, cen, D):
    """Dorsal coordinate along D, lobe-centred, in units of the lobe's RMS radius."""
    yD = np.zeros(len(xy))
    for L in (0, 1):
        m = lobe == L; w = xy[m] - cen[L]
        yD[m] = (w @ D) / np.sqrt(np.mean(np.sum(w ** 2, 1)))
    return yD


def dv():
    from scipy.stats import spearmanr
    import scn_coreshell_frequency as CF
    js = load(); res = {}
    for i in SLICES:
        D = dorsal(i); d = CF.slice_data(i)
        core, xl, yl, ex, ey = split(i, d); shell = ~core
        yD = lobe_coords(d["xy"], d["lobe"], d["cen"], D); med = -xl
        sdir = np.array([med[shell].mean() - med[core].mean(), yD[shell].mean() - yD[core].mean()])
        ang = float(np.degrees(np.arctan2(sdir[0], sdir[1])))             # 0 = dorsal, +90 = medial, ±180 = ventral
        rho, p = spearmanr(d["fc"], yD); t1, t2 = np.quantile(yD, [1 / 3, 2 / 3])
        wl, k = wash_cells(i)
        lob = np.argmin([np.linalg.norm(wl - d["cen"][L], axis=1) for L in (0, 1)], axis=0)
        yW = lobe_coords(wl, lob, {L: wl[lob == L].mean(0) for L in (0, 1)}, D); w1, w2 = np.quantile(yW, [1 / 3, 2 / 3])
        rk, pk = spearmanr(k, yW)
        res[str(i)] = dict(dorsal_vs_ey_deg=float(np.degrees(np.arccos(min(abs(D @ ey), 1.0)))),
                           dorsal_is_plus_ey=bool(D @ ey > 0), shell_dir_deg=ang,
                           shell_frac_dorsal_half=float(np.mean(yD[shell] > 0)),
                           core_frac_dorsal_half=float(np.mean(yD[core] > 0)),
                           rho_freq_dorsal=float(rho), p_freq_dorsal=float(p),
                           df_dorsal_minus_ventral_third=float(np.median(d["fc"][yD > t2]) - np.median(d["fc"][yD < t1])),
                           rho_degree_dorsal=float(rk), p_degree_dorsal=float(pk),
                           degree_by_third_dvm=[float(k[yW > w2].mean()), float(k[yW < w1].mean()),
                                                float(k[(yW >= w1) & (yW <= w2)].mean())], n=int(d["f"].size))
        r = res[str(i)]
        print(f"SCN{i}: dorsal = {'+' if r['dorsal_is_plus_ey'] else '−'}e_y ({r['dorsal_vs_ey_deg']:.0f}° off) | shell "
              f"{ang:+.0f}° (0 dorsal, +90 medial), {100 * r['shell_frac_dorsal_half']:.0f} % in the dorsal half | TTX f "
              f"vs dorsal ρ {rho:+.2f} (p {p:.1e}), dorsal − ventral third {r['df_dorsal_minus_ventral_third']:+.3f} c/d | "
              f"MIC degree vs dorsal ρ {rk:+.2f}; dorsal/ventral/middle third "
              + "/".join(f"{x:.1f}" for x in r["degree_by_third_dvm"]), flush=True)
    js["dv"] = res
    json.dump(js, open(JSON, "w"), indent=1)
    return res


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scn_coreshell_frequency as CF
    im = figure_image(); js = load()
    fig, ax = plt.subplots(4, len(SLICES), figsize=(2.6 * len(SLICES), 9.6))
    for p, i in enumerate(SLICES):
        m = js["match"][str(i)]
        ax[0, p].imshow(np.asarray(im.crop((PANELS[p][0], Y0 - 2, PANELS[p][1], Y1 + 2))))
        ax[0, p].set_title(f"Abel 2016 Fig. S6B, SCN{i}\n(third ventricle at the top)", fontsize=7); ax[0, p].axis("off")
        wl, k = wash_cells(i); c = np.array(m["centre"]); col = np.where(k > 0, np.log(np.maximum(k, 1)), -0.3)
        for row, A, lab in ((1, np.array(m["A"]), f"matched: r {m['r_density']:.2f} / {m['r_degree']:.2f}"),
                            (2, transform(m["theta_deg"], not m["mirror"]), f"mirrored instead (score {m['alt_score']:.2f})")):
            P = (wl - c) @ A.T
            ax[row, p].scatter(P[:, 0], P[:, 1], c=col, cmap="jet", vmin=-0.3, vmax=4, s=5, lw=0)
            ax[row, p].set_title(lab, fontsize=7)
        d = CF.slice_data(i); core, *_ = split(i, d); P = (d["xy"] - c) @ np.array(m["A"]).T
        ax[3, p].scatter(P[core, 0], P[core, 1], s=4, lw=0, color="#08519c", label="core")
        ax[3, p].scatter(P[~core, 0], P[~core, 1], s=4, lw=0, color="#e6550d", label="shell (faster)")
        if "dv" in js:
            r = js["dv"][str(i)]
            ax[3, p].set_title(f"shell {r['shell_dir_deg']:+.0f}° from dorsal (+ = medial)\nTTX f vs dorsal ρ "
                               f"{r['rho_freq_dorsal']:+.2f}", fontsize=7)
        for row in (1, 2, 3):
            a = ax[row, p]; a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
            a.set_ylabel("ventral → dorsal" if p == 0 and row != 2 else "", fontsize=7)
        if p == 0:
            ax[3, p].legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "scn_orientation.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    stages = [s for s in sys.argv[1:] if not s.startswith("-")] or ["match", "dv", "figure"]
    for st in stages:
        dict(match=match, dv=dv, figure=figure)[st]()
