r"""
SCN paper figures (two-column PNAS; SCN1–3, example slice SCN1), one version per coherence-fit model (default wrwt)
==================================================================================================================

2026-12-03 (SCN_REVIEW §36–43): SCN1–3 only (SCN4/5: the fast group is ventral, §36); default model wrwt on the v3
targets (--v3 is added automatically for v3 models): model curves are the fitted finite-N observable; panel G = the
per-ensemble TTX dephasing factors; dynamics C adds the data-based κ/Δω of the post-washout shell drift (§34) and the
held-out wrwth ratios (§43); SNIC scaling from snic_scaling_<model>.json.

Figure "fits" (scn_fits_<model>): what we extract from the data and that it explains the measured coherence
  A  example cell of SCN1: provided trace, epoch-wise baseline and peaks; slice coherence R(t) with the measurement
     ceiling c(t)  (scn_processing_slides, scn_targets)
  B  core/shell geometry: SCN1 cell map (TTX frequency) with the core/shell boundary of each lobe (level set of the
     fitted split coordinate) and the core direction, drawn in Abel et al.'s display frame (scn_orientation: dorsal up,
     midline at the centre); cross-validated R² of the centred radial vs mirror-symmetric
     planar / offset-radial models, all slices  (scn_core_shell_geometry.json)
  C  core vs shell TTX-frequency distributions per slice (noise-floor fits)  (scn_coreshell4 targets, geometry json)
  D  SCN1 coherence fit (four-ensemble model): core / shell R of both lobes and the shell − core phase difference,
     data vs c|Z|  (coreshell4/scn1_<model>_v2_fit.npy)
  E  fit quality per slice: RMSE of slice, core and shell R
  F  fitted couplings per slice before TTX and after washout (K_cc, K_cs, K_ss), near-optimum ranges, TTX block
  G  (models with factors) per-ensemble TTX dephasing factors s_e
  (the former panel B, whole-slice TTX distributions with bootstrap bands, is dropped: C shows them split by region)
Figure "dynamics" (scn_dynamics_<model>): dynamical consequences of the measured core/shell distributions
  A  four-ensemble network schematic (arrow widths ∝ log fitted post-washout couplings of SCN1; light → cores)
  B  SCN1: R of cores and shells vs the coupling scale x = κ/κ_c (sweep; PyCoBi locked branch, SNIC fold; fitted x)
  C  fitted coupling relative to the shell-locking fold, all slices; data κ/Δω from the post-washout shell drift
     (washout_reset/summary.json) and, for wrwt, the held-out fit without the post-washout phase (wrwth)
  D  SNIC scaling of the shell–core beat period below the fold, all slices
  E  SCN1 entrainment classes at the fitted coupling (light to the cores only) and class areas per slice
  F  SCN1 daily phase error after an 8-h eastward shift; re-entrainment times of cores and shells per shift and slice

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_paper_figures.py [--models wrwt]   (v2 models: tr,base)
Output: ~/OneDrive/manuscripts/PRL_2026/LMMF/figures/scn_{fits,dynamics}_<model>.{png,svg,pdf}
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
V3_MODELS = {"wr", "wrr", "wrn", "wrw", "wrwt", "wrl", "wrwth"}
MODELS_ARG = (sys.argv[sys.argv.index("--models") + 1] if "--models" in sys.argv else "wrwt").split(",")
if any(m in V3_MODELS for m in MODELS_ARG) and "--v3" not in sys.argv:
    sys.argv.append("--v3")                    # scn_coreshell4 reads the target/fit version at import (no v2/v3 mixing)
HELD_OUT = dict(wrwt="wrwth")                  # held-out refit (no post-washout phase term) shown in dynamics C
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, Patch
from matplotlib.colors import ListedColormap
import data_paths as dp
from prl_style import set_prl_style, PNAS_DOUBLE, pnas_panel_label

OUTF = os.path.expanduser("~/OneDrive/manuscripts/PRL_2026/LMMF/figures")
SL = (1, 2, 3)
EX = 1
CPD = 24 / (2 * np.pi)
C_CORE, C_SHELL = "#08519c", "#e6550d"
C_CORE2, C_SHELL2 = "#6baed6", "#fdae6b"
C_SL = plt.get_cmap("viridis")(np.linspace(0, 0.85, len(SL)))
GX = np.linspace(0.75, 1.25, 600)
MP = lambda *p: dp.mpmf("circadian_data", *p)


def lor(f, gx=GX):
    return sum(w * g / np.pi / ((gx - m) ** 2 + g ** 2) for w, m, g in zip(f["w"], f["mu"], f["gamma"]))


def save(fig, name):
    os.makedirs(OUTF, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(OUTF, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def core_boundary(a, d, gr, GE, n=300, A=None, c0=None):
    """Draw each lobe's core/shell boundary: the level set of the fitted split coordinate (planar: a line; offset
    radial: a circle arc) at the lobe's split quantile, restricted to the convex hull of that lobe's cells. With A, c0
    the map is drawn in the display frame P = (xy − c0) @ A.T (scn_orientation.display: dorsal up)."""
    A = np.eye(2) if A is None else A; c0 = np.zeros(2) if c0 is None else c0
    best = gr["best"]; pr = gr[best]["params"]
    xl, yl, ex, ey = GE.frame(d)
    coord_of = (lambda u, v: np.cos(pr["phi"]) * u + np.sin(pr["phi"]) * v) if best == "Pm" else \
        (lambda u, v: np.hypot(u - pr["a"], v - pr["b"]))
    coord = coord_of(xl, yl)
    Pd = (d["xy"] - c0) @ A.T
    lo, hi = Pd.min(0), Pd.max(0); pad = 0.05 * (hi - lo)
    X, Y = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], n), np.linspace(lo[1] - pad[1], hi[1] + pad[1], n))
    P = np.column_stack([X.ravel(), Y.ravel()])
    Praw = P @ A + c0                                                           # grid back in raw coordinates
    for L, s in ((0, -1.0), (1, 1.0)):
        m = d["lobe"] == L; v = d["xy"][m] - d["cen"][L]; rms = np.sqrt(np.mean(np.sum(v ** 2, 1)))
        w = Praw - d["cen"][L]
        C = coord_of(s * (w @ ex) / rms, (w @ ey) / rms)
        q = np.quantile(coord[m], pr["q"])
        from scipy.spatial import ConvexHull
        from matplotlib.path import Path as _P
        hull = Pd[m][ConvexHull(Pd[m]).vertices]
        valid = _P(hull).contains_points(P)                                     # inside the lobe's convex hull
        a.contour(X, Y, np.ma.masked_where(~valid, C).reshape(X.shape), levels=[q], colors="k", linewidths=0.9, linestyles="solid",
                  zorder=4)


# ─── figure: fits ────────────────────────────────────────────────────────────────────────────────
def fig_fits(model):
    import scn_targets as TG, scn_common as S, scn_epoch_processing as EP
    import scn_processing_slides as SP, scn_coreshell4 as C4
    import scn_coreshell_frequency as CF, scn_coreshell_geometry as GE
    set_prl_style("pnas")                                 # after the imports (scn_processing_slides sets rcParams)
    geo = json.load(open(MP("writeup", "scn_core_shell_geometry.json")))["slices"]
    fig = plt.figure(figsize=(PNAS_DOUBLE, 6.4))
    gs = GridSpec(3, 1, figure=fig, height_ratios=(0.9, 0.95, 1.0), hspace=0.62, left=0.07, right=0.965,
                  top=0.97, bottom=0.065)
    r1 = gs[0].subgridspec(1, 3, wspace=0.32, width_ratios=(1.3, 1.0, 1.15))
    r3 = gs[1].subgridspec(1, len(SL), wspace=0.25)
    r4 = gs[2].subgridspec(1, 4, wspace=0.45, width_ratios=(1.3, 0.7, 0.9, 1.1))
    # A: example cell and coherence
    g = TG.load(EX); X, _ = S.load(EX); T = int(g["T"]); td = np.arange(T) / 24
    k = SP.example_cell(g, X); x = X[:, g["cells"][k]]
    base = np.empty(T); pk = []
    for a, b in EP.bounds(T, int(g["ttx"]), int(g["wash"])):
        seg = x[a:b, None]; bl = EP.baseline(seg, TG.PIPE["baseline_kind"]); base[a:b] = bl[:, 0]
        pk.append(a + EP.segment_peaks(EP.normalise(seg - bl, TG.PIPE["norm"])[:, 0]))
    pk = np.concatenate(pk)
    a = fig.add_subplot(r1[0])
    a.axvspan(g["ttx"] / 24, g["wash"] / 24, color="0.92", lw=0)
    a.plot(td, x / x.max(), color="0.2", lw=0.6, label="PER2::LUC (one cell)")
    a.plot(td, base / x.max(), color="#e08a00", lw=1.0, label="epoch-wise baseline")
    a.plot(pk / 24, np.interp(pk, np.arange(T), x / x.max()), "v", color="#b2182b", ms=2.5, label="peaks")
    a.set_xlabel("time (days)"); a.set_ylabel("bioluminescence (a.u.)"); a.set_yticks([])
    a.legend(frameon=False, fontsize=5, loc="upper right"); pnas_panel_label(a, "A", dx=-12)
    a.text(0.5 * (g["ttx"] + g["wash"]) / 24, 0.02, "TTX", ha="center", fontsize=6, transform=a.get_xaxis_transform())
    a = fig.add_subplot(r1[1]); gv = C4.tgload(EX)                       # fit targets of the model's version
    a.axvspan(g["ttx"] / 24, g["wash"] / 24, color="0.92", lw=0)
    a.plot(td, gv["c"], color="0.5", ls=":", lw=0.9, label="ceiling c(t)")
    a.plot(td, gv["R"], color="k", lw=1.0, label=f"SCN{EX} coherence R(t)")
    a.set_ylim(0, 1.02); a.set_xlabel("time (days)"); a.set_ylabel("R"); a.legend(frameon=False, fontsize=5)
    # B (map) in row 1, col 3: Abel et al.'s display frame (scn_orientation; third ventricle at the top = dorsal up)
    import scn_orientation as OR
    d = CF.slice_data(EX); xl, yl, ex, ey = GE.frame(d); gr = geo[str(EX)]
    A, c0 = OR.display(EX); Pd = (d["xy"] - c0) @ A.T
    a = fig.add_subplot(r1[2])
    sc = a.scatter(Pd[:, 0], Pd[:, 1], c=d["f"] - np.median(d["f"]), cmap="RdBu_r", vmin=-0.08, vmax=0.08,
                   s=2.5, lw=0)
    core_boundary(a, d, gr, GE, A=A, c0=c0)
    u = np.array(gr["core_dir"]); half = 0.55 * np.ptp(Pd, axis=0).max()
    for L, s_ in ((0, -1.0), (1, 1.0)):
        v = A @ (s_ * u[0] * ex + u[1] * ey); cL = A @ (d["cen"][L] - c0)
        a.annotate("", xy=cL + 0.35 * half * v, xytext=cL, arrowprops=dict(arrowstyle="->", lw=0.8, color="k"))
    mid = 0.5 * (Pd.max(0) + Pd.min(0))
    a.set_xlim(mid[0] - half, mid[0] + half); a.set_ylim(mid[1] - half * 0.75, mid[1] + half * 0.75)   # +y = dorsal
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    a.set_xlabel(r"lateral $\leftarrow$ midline $\rightarrow$ lateral", fontsize=5.5, labelpad=1.5)
    a.set_ylabel(r"ventral $\rightarrow$ dorsal", fontsize=5.5, labelpad=1.5)
    a.set_title(f"SCN{EX}: core/shell boundary, arrows → core", fontsize=6)
    cb = fig.colorbar(sc, ax=a, fraction=0.045, pad=0.02, ticks=[-0.08, 0, 0.08])
    cb.ax.set_yticklabels(["−.08", "0", "+.08"]); cb.set_label("TTX f − median (c/d)", fontsize=5.5)
    pnas_panel_label(a, "B", dx=-6)
    # C: core vs shell distributions
    for kk, i in enumerate(SL):
        a = fig.add_subplot(r3[kk]); tg = C4.load_targets(i); gi = geo[str(i)]
        for gname, col, m in (("core", C_CORE, np.isin(tg["ens"], (0, 2))), ("shell", C_SHELL, np.isin(tg["ens"], (1, 3)))):
            a.hist(tg["f"][m], bins=np.linspace(0.75, 1.25, 36), density=True, histtype="step", color=col, lw=0.5,
                   alpha=0.7)
            fg = gi[f"fit_{gname}"]
            a.plot(GX, lor(fg), color=col, lw=1.1, label=f"{gname} (M*={fg['M']})")
        a.set_xlim(0.75, 1.25); a.set_yticks([]); a.set_xlabel("TTX frequency (c/d)")
        a.set_title(f"SCN{i}", fontsize=6.5, fontweight="bold")
        a.legend(frameon=False, fontsize=5, loc="upper right", handlelength=1)
        if kk == 0:
            a.set_ylabel("density"); pnas_panel_label(a, "C", dx=-12)
    # D: SCN1 coherence fit
    fitf = lambda i, m=model: MP("coreshell4", f"scn{i}_{m}{C4.TAG}_fit.npy")
    r = np.load(fitf(EX), allow_pickle=True).item()
    tg = C4.load_targets(EX); tt = r["ti"] / 24
    Rmod, _ = C4.observables(r["params"], EX, r["Ze"], r["Z"])                   # the fitted observable (finite N)
    e_ = r4[0].subgridspec(2, 1, hspace=0.12)
    a = fig.add_subplot(e_[0]); b = fig.add_subplot(e_[1], sharex=a)
    for ax_ in (a, b):
        ax_.axvspan(g["ttx"] / 24, g["wash"] / 24, color="0.92", lw=0)
    for e, col in ((0, C_CORE), (1, C_SHELL), (2, C_CORE2), (3, C_SHELL2)):
        a.plot(td, tg["R"][e], color=col, lw=0.5, alpha=0.7)
        a.plot(tt, Rmod[:, e], color=col, lw=1.1)
    for L, col in ((0, "#1b7837"), (1, "#762a83")):
        b.plot(td, np.angle(tg["Z"][2 * L + 1] * np.conj(tg["Z"][2 * L])) * CPD, color=col, lw=0.5, alpha=0.7)
        b.plot(tt, np.angle(r["Ze"][:, 2 * L + 1] * np.conj(r["Ze"][:, 2 * L])) * CPD, color=col, lw=1.1,
               label=f"lobe {'AB'[L]}")
    a.set_ylim(0, 1.02); a.set_ylabel("R"); plt.setp(a.get_xticklabels(), visible=False)
    b.set_ylim(-6, 6); b.axhline(0, color="0.6", lw=0.5); b.set_ylabel("shell − core (h)"); b.set_xlabel("time (days)")
    b.legend(frameon=False, fontsize=5, loc="lower left", ncol=2)
    a.legend(handles=[plt.Line2D([], [], color=C_CORE, label="core A"), plt.Line2D([], [], color=C_SHELL, label="shell A"),
                      plt.Line2D([], [], color=C_CORE2, label="core B"), plt.Line2D([], [], color=C_SHELL2, label="shell B"),
                      plt.Line2D([], [], color="0.4", lw=0.5, label="data"),
                      plt.Line2D([], [], color="0.4", lw=1.1, label="model")], frameon=False, fontsize=4.4,
             loc="lower right", ncol=2, handlelength=0.9, columnspacing=0.5, handletextpad=0.3)
    pnas_panel_label(a, "D", dx=-22)
    # E: fit quality
    a = fig.add_subplot(r4[1]); xs = np.arange(len(SL))
    R = {i: np.load(fitf(i), allow_pickle=True).item() for i in SL}
    for dx, lab, col, val in ((-0.25, "slice", "k", lambda q: q["rmse_g"]),
                              (0.0, "cores", C_CORE, lambda q: np.mean([q["rmse_e"][0], q["rmse_e"][2]])),
                              (0.25, "shells", C_SHELL, lambda q: np.mean([q["rmse_e"][1], q["rmse_e"][3]]))):
        a.bar(xs + dx, [val(R[i]) for i in SL], width=0.24, color=col, label=lab)
    a.set_xticks(xs); a.set_xticklabels([f"SCN{i}" for i in SL], fontsize=5.5); a.set_ylabel("RMSE of R")
    a.set_ylim(0, 1.3 * max(max(q["rmse_g"], *q["rmse_e"]) for q in R.values()))
    a.legend(frameon=False, fontsize=4.8, loc="upper left", ncol=2, handlelength=0.8, columnspacing=0.6,
             handletextpad=0.3); pnas_panel_label(a, "E", dx=-22)
    # B bars: CV R² of geometry models
    a = fig.add_subplot(r4[2])
    for j, (m_, col, lab) in enumerate((("R0", "0.6", "centred radial"), ("Pm", "#2166ac", "mirror planar"),
                                        ("Rm", "#b2182b", "offset radial"))):
        a.bar(xs + (j - 1) * 0.26, [geo[str(i)][m_]["cv_r2"] for i in SL], width=0.25, color=col, label=lab)
    a.axhline(0, color="0.5", lw=0.5); a.set_xticks(xs); a.set_xticklabels([f"SCN{i}" for i in SL], fontsize=5.5)
    a.set_ylabel("cross-validated R²"); a.legend(frameon=False, fontsize=5, loc="upper left")
    a.set_title("core/shell geometry (B)", fontsize=6)
    # F: couplings (+ G: TTX dephasing factors, models with s_e)
    has_s = "s_cA" in R[SL[0]]["params"]
    fg_ = r4[3].subgridspec(2, 1, hspace=0.55, height_ratios=(1.5, 1)) if has_s else None
    a = fig.add_subplot(fg_[0] if has_s else r4[3])
    ident = [i for i in SL if i != 4]                     # SCN4: homogeneous, couplings not identifiable
    for j, (kk_, col, lab) in enumerate((("K_cc", C_CORE, "core→core"), ("K_cs", "#7f2704", "core→shell"),
                                         ("K_ss", C_SHELL, "shell→shell"))):
        for ph, mk, off in (("pre", "o", -0.1), ("post", "s", 0.1)):
            for kx, i in enumerate(SL):
                v = R[i]["coupling"][ph][kk_]; lo, hi = R[i]["coupling_near"][ph][kk_]
                c_ = col if i in ident else "0.7"
                a.errorbar(kx + (j - 1) * 0.25 + off, v, yerr=[[v - lo], [hi - v]], fmt=mk, color=c_, ms=3,
                           mfc=c_ if ph == "pre" else "w", lw=0.7, capsize=1,
                           label=lab if (ph == "pre" and kx == 0) else None)
    a.set_yscale("log"); a.set_ylim(1e-3, 10); a.set_xticks(xs)
    a.set_xticklabels([f"SCN{i}" + ("\n(n.i.)" if i not in ident else "") for i in SL], fontsize=5.5)
    a.set_ylabel("coupling (rad/h)")
    h_, l_ = a.get_legend_handles_labels()
    h_ += [plt.Line2D([], [], marker="o", color="0.4", ls="", ms=3), plt.Line2D([], [], marker="s", color="0.4", mfc="w", ls="", ms=3)]
    l_ += ["before TTX", "after washout"]
    a.legend(h_, l_, frameon=False, fontsize=4.4, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
             handletextpad=0.1, columnspacing=0.5)
    pnas_panel_label(a, "F", dx=-22)
    if has_s:
        import scn_coreshell4 as C4_
        a = fig.add_subplot(fg_[1])
        for e, (k_, col, lab) in enumerate(zip(C4_.WS, (C_CORE, C_SHELL, C_CORE2, C_SHELL2),
                                               ("core A", "shell A", "core B", "shell B"))):
            a.plot(xs + (e - 1.5) * 0.15, [R[i]["params"][k_] for i in SL], "o", color=col, ms=3, label=lab)
        a.axhline(1, color="0.5", lw=0.6, ls="--")
        a.set_xticks(xs); a.set_xticklabels([f"SCN{i}" for i in SL], fontsize=5.5); a.set_ylim(0, 3.3)
        a.set_ylabel("TTX dephasing\nfactor", fontsize=5.5)
        pnas_panel_label(a, "G", dx=-22)
    save(fig, f"scn_fits_{model}")


# ─── figure: dynamics ────────────────────────────────────────────────────────────────────────────
def schematic(a, G):
    pos = {0: (0.27, 0.30), 2: (0.73, 0.30), 1: (0.27, 0.72), 3: (0.73, 0.72)}
    lab = {0: "core A", 1: "shell A", 2: "core B", 3: "shell B"}
    for e, (x, y) in pos.items():
        a.add_patch(Circle((x, y), 0.105, color=C_CORE if e in (0, 2) else C_SHELL, alpha=0.85, zorder=3))
        a.text(x, y, lab[e], ha="center", va="center", color="w", fontsize=5.5, zorder=4, fontweight="bold")
    gmax = G.max(); vals = G[G > 1e-3 * gmax]; lo, hi = np.log10(vals.min()), np.log10(vals.max())
    lw = lambda v: 0.5 + 2.5 * (np.log10(v) - lo) / max(hi - lo, 1e-9)

    def arrow(s, t, v, rad, tx, ty):
        if v < 1e-3 * gmax:
            return
        (x0, y0), (x1, y1) = pos[s], pos[t]
        a.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                    mutation_scale=7, lw=lw(v), color="0.25", shrinkA=11, shrinkB=11, zorder=2))
        a.text(tx, ty, f"{v:.2g}", fontsize=4.8, ha="center", va="center", color="0.15")
    arrow(0, 2, 2 * G[2, 0], 0.25, 0.5, 0.22)                              # core ↔ core (K_cc, both directions)
    arrow(2, 0, 2 * G[0, 2], 0.25, 0.5, 0.43)
    for L in (0, 1):
        c, s = 2 * L, 2 * L + 1; xc = pos[c][0]
        arrow(c, s, G[s, c], 0.0, xc + (0.07 if L == 0 else -0.07), 0.55)
        arrow(s, c, G[c, s], 0.35, xc + (-0.21 if L == 0 else 0.21), 0.51)
        a.text(pos[s][0] + (-0.15 if L == 0 else 0.15), pos[s][1] - 0.1, f"self\n{G[s, s]:.2g}", fontsize=4.5,
               ha="center", va="center", color="0.15")
        a.text(pos[c][0] + (-0.15 if L == 0 else 0.15), pos[c][1] - 0.1, f"self\n{G[c, c]:.2g}", fontsize=4.5,
               ha="center", va="center", color="0.15")
    for x, y in (pos[0], pos[2]):
        a.annotate("", xy=(x, y - 0.11), xytext=(x, y - 0.27),
                   arrowprops=dict(arrowstyle="-|>", color="#e6ab02", lw=1.6))
    a.text(0.5, 0.03, "light (core only)", ha="center", fontsize=5.5, color="#b8860b")
    a.text(0.5, 1.0, "SCN1 post-washout couplings (rad/h)\nall synaptic, TTX-sensitive",
           ha="center", va="top", fontsize=4.8)
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")


def fig_dynamics(model):
    import scn_coreshell4_dynamics as D
    set_prl_style("pnas")
    dyn = np.load(MP("coreshell4", f"dynamics_{model}", "results.npy"), allow_pickle=True).item()
    summ = json.load(open(MP("coreshell4", f"dynamics_{model}", "summary.json")))
    snic = json.load(open(MP("coreshell4", "pycobi", "snic_scaling" + ("" if model in ("tr", "base") else f"_{model}")
                             + ".json")))
    pyc = {i: np.load(MP("coreshell4", "pycobi", f"scn{i}_{model}.npy"), allow_pickle=True).item() for i in SL}
    drift = json.load(open(MP("washout_reset", "summary.json")))                 # data-based κ/Δω (§34)
    ho = HELD_OUT.get(model)
    pyc_ho = {i: np.load(MP("coreshell4", "pycobi", f"scn{i}_{ho}.npy"), allow_pickle=True).item() for i in SL
              if ho and os.path.exists(MP("coreshell4", "pycobi", f"scn{i}_{ho}.npy"))}

    def fold_ratio(d):
        lp = d["eq"]["x"][d["eq"]["bif"] == "LP"]
        return d["net"]["x_post"] / (lp.min() if model == "base" else lp[0]) if lp.size else np.nan
    fig = plt.figure(figsize=(PNAS_DOUBLE, 6.6))
    gs = GridSpec(3, 1, figure=fig, height_ratios=(1, 1, 1), hspace=0.55, left=0.07, right=0.985, top=0.97,
                  bottom=0.065)
    r1 = gs[0].subgridspec(1, 3, wspace=0.35, width_ratios=(0.9, 1.4, 1.0))
    r2 = gs[1].subgridspec(1, 3, wspace=0.35, width_ratios=(1.0, 1.0, 1.0))
    r3 = gs[2].subgridspec(1, 3, wspace=0.35, width_ratios=(1.1, 1.0, 1.0))
    # A schematic
    a = fig.add_subplot(r1[0]); schematic(a, np.asarray(summ[str(EX)]["G_post"])); pnas_panel_label(a, "A", dx=-4)
    # B SCN1 sweep + PyCoBi
    a = fig.add_subplot(r1[1]); sw = dyn[EX]["sweep"]; eq = pyc[EX]["eq"]
    lx = np.log(sw["x"]); hw = 0.5 * np.mean(np.diff(lx))
    for xv in lx[sw["cls"] == 2]:
        a.axvspan(np.exp(xv - hw), np.exp(xv + hw), color="#fdd0a2", lw=0)
    for e, col in ((0, C_CORE), (1, C_SHELL), (2, C_CORE2), (3, C_SHELL2)):
        a.plot(sw["x"], sw["R_ens"][:, e], color=col, lw=0.9)
    a.plot(sw["x"], sw["R"], color="k", lw=1.2)
    a.plot(np.where(eq["stable"], eq["x"], np.nan), eq["Re"][1], color=C_SHELL, lw=2.2, alpha=0.4)
    m = eq["bif"] == "LP"
    a.plot(eq["x"][m], eq["Re"][1][m], "v", color="k", mfc="w", ms=4, label="SNIC (shell locking)")
    xp = summ[str(EX)]["x_post"]; a.axvline(xp, color="#c0392b", ls="--", lw=0.9, label="fitted (post-washout)")
    a.axvline(1, color="0.5", ls=":", lw=0.7, label="core synchrony (x = 1)")
    a.set_xscale("log"); a.set_ylim(0, 1.02); a.set_xlabel("coupling scale x = κ/κ$_c$"); a.set_ylabel("R")
    a.legend(handles=[plt.Line2D([], [], color="k", label="slice"), plt.Line2D([], [], color=C_CORE, label="cores"),
                      plt.Line2D([], [], color=C_SHELL, label="shells"), Patch(color="#fdd0a2", label="shell beating"),
                      plt.Line2D([], [], color="k", marker="v", mfc="w", ls="", label="SNIC fold"),
                      plt.Line2D([], [], color="#c0392b", ls="--", label="fitted x")], frameon=False, fontsize=5,
             loc="lower right", ncol=2)
    a.set_title(f"SCN{EX}", fontsize=6.5, fontweight="bold"); pnas_panel_label(a, "B", dx=-22)
    # C fitted coupling / fold
    a = fig.add_subplot(r1[2]); xs = np.arange(len(SL))
    ratio = [fold_ratio(pyc[i]) for i in SL]
    a.bar(xs, ratio, color=[C_SL[k] for k in range(len(SL))], width=0.6, label="model fit")
    for k, v in enumerate(ratio):
        if not np.isfinite(v):
            a.text(k, 0.05, "no fold\n(gradual\nlocking)", ha="center", va="bottom", fontsize=4.8)
    rd = [drift[str(i)]["drift"]["r_kappa_over_dw"] for i in SL]
    a.plot(xs, rd, "D", color="k", ms=3.5, label="data (shell drift)")
    if pyc_ho:
        rh = [fold_ratio(pyc_ho[i]) if i in pyc_ho else np.nan for i in SL]
        a.plot(xs + 0.17, rh, "o", color="k", mfc="w", ms=3.5, label="held-out fit")
        for k, v in enumerate(rh):
            if not np.isfinite(v):
                a.text(k + 0.17, rd[k] - 0.1, "n.i.", ha="center", va="top", fontsize=4.8, color="w")
    a.axhline(1, color="k", lw=0.8, ls="--")
    a.set_xticks(xs); a.set_xticklabels([f"SCN{i}" for i in SL], fontsize=5.5)
    a.set_ylabel("coupling / shell-locking fold"); a.set_ylim(0, max(2.0, np.nanmax(ratio + rd) * 1.3))
    a.text(0.5, 1.03, "locked", fontsize=4.8, ha="center", va="bottom")       # between the SCN1 and SCN2 bars
    a.text(0.5, 0.97, "beating", fontsize=4.8, ha="center", va="top")
    a.legend(frameon=False, fontsize=4.8, loc="upper left", handletextpad=0.3)
    pnas_panel_label(a, "C", dx=-22)
    # D SNIC scaling
    a = fig.add_subplot(r2[0])
    for k, i in enumerate(SL):
        c = snic.get(f"{i}:{model}")
        if c and np.isfinite(c["slope"]):                  # SCN2 wrwt: no beating from the synchronised start (§42)
            a.loglog(c["d"], c["T"], "o-", ms=2.5, lw=0.8, color=C_SL[k], label=f"SCN{i} ({c['slope']:.2f})")
    dd = np.geomspace(3e-3, 0.2, 10); a.loglog(dd, 500 * (dd / 0.2) ** -0.5, "k--", lw=0.7, label="$\\propto d^{-1/2}$")
    a.set_xlabel("distance below fold d"); a.set_ylabel("shell–core beat period (h)")
    a.legend(frameon=False, fontsize=5); pnas_panel_label(a, "D", dx=-22)
    # E entrainment
    cmap = ListedColormap(["#f0f0f0", "#9ecae1", "#08519c"])
    x, plv, cls = dyn[EX]["entrain"][-1]
    a = fig.add_subplot(r2[1])
    a.imshow(cls, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5,
             extent=(D.FD_GRID[0], D.FD_GRID[-1], D.F_GRID[0], D.F_GRID[-1]))
    a.set_xlabel("light-cycle frequency (c/d)"); a.set_ylabel("light amplitude F (rad/h)")
    a.legend(handles=[Patch(color="#08519c", label="all locked"), Patch(color="#9ecae1", label="cores only"),
                      Patch(color="#f0f0f0", label="none")], frameon=False, fontsize=5, loc="upper left")
    a.set_title(f"SCN{EX} at the fitted coupling", fontsize=6); pnas_panel_label(a, "E", dx=-22)
    a = fig.add_subplot(r2[2])
    for k, i in enumerate(SL):
        e_ = summ[str(i)]["entrain"][-1]
        a.bar(k - 0.18, e_["frac_all"], width=0.34, color="#08519c")
        a.bar(k + 0.18, e_["frac_core_only"], width=0.34, color="#9ecae1")
    a.set_xticks(xs); a.set_xticklabels([f"SCN{i}" for i in SL], fontsize=5.5); a.set_ylabel("fraction of (f, F) grid")
    a.legend(handles=[Patch(color="#08519c", label="all locked"), Patch(color="#9ecae1", label="cores only")],
             frameon=False, fontsize=5)
    # F jet lag
    a = fig.add_subplot(r3[0]); j = dyn[EX]["jetlag"]; b = D.SHIFTS.index(8)
    a.axhspan(-1, 1, color="0.92", lw=0)
    for e, col in ((0, C_CORE), (1, C_SHELL), (2, C_CORE2), (3, C_SHELL2)):
        a.plot(j["t"] / 24, j["dpsi"][:, b, e], color=col, lw=0.9)
    a.axhline(0, color="0.5", lw=0.5); a.set_ylim(-12, 12); a.set_xlim(0, 40)
    a.set_xlabel(f"days after an 8-h eastward shift (SCN{EX})"); a.set_ylabel("daily phase error (h)")
    pnas_panel_label(a, "F", dx=-22)
    for col_, idx, lab in ((1, D.CORE, "cores"), (2, ~D.CORE, "shells")):
        a = fig.add_subplot(r3[col_])
        for k, i in enumerate(SL):
            jj = dyn[i]["jetlag"]; v = np.nanmax(jj["re_days"][:, idx], axis=1)
            a.plot(D.SHIFTS, v, "o-" if lab == "cores" else "o--", color=C_SL[k], ms=2.5, lw=0.9, label=f"SCN{i}")
        a.axvline(0, color="0.6", lw=0.5); a.set_ylim(0, None); a.set_xlabel("shift (h; > 0 east)")
        a.set_ylabel(f"re-entrainment of {lab} (days)")
        if lab == "cores":
            a.legend(frameon=False, fontsize=5, ncol=2)
    save(fig, f"scn_dynamics_{model}")


if __name__ == "__main__":
    arg = lambda k, d_: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d_
    set_prl_style("pnas")
    for model in MODELS_ARG:
        fig_fits(model); fig_dynamics(model)
        print(f"[figures] {model} done", flush=True)
