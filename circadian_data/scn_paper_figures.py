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

SI figure "processing" (scn_si_processing): how phases and frequencies are obtained (SCN1 example cell)
  A  raw trace and epoch-wise baseline;  B  detrended + normalised, smoothed, peaks (hatched: first 24 h after a
     treatment change, not used for frequencies);  C  phase, linear between peaks, not across treatment changes (v3)
  D  TTX period from peak time vs cycle number, cycles counted against the slice reference period (missed peak)
  E  slice and lobe coherence with the measurement ceiling c(t); hatched: masked hours (v3 targets)
  F  synthetic-trace validation, estimated vs true TTX frequency (SCN1–3; cached scn_si_frequency_validation.npy)
  G  SE calibration (robust error SD vs predicted SE);  H  SCN1 frequencies before / under / after TTX
  I  TTX frequency SEs vs the TTX spread (dashed: half IQR)
SI figure "slices" (scn_si_slices_<model>): SCN1–3 in columns
  A  TTX-frequency map (dorsal up), core/shell boundary, arrows → core, lobes A/B
  B  phases relative to the slice mean phase, cells sorted by ensemble and TTX frequency
  C, D  core vs shell coherence of lobe A / B: data, fitted finite-N observable, ceiling
  E  shell − core phase difference per lobe, data vs model

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_paper_figures.py [--models wrwt] [--figs fits,dynamics,si]
        (v2 models: tr,base)
Output: ~/OneDrive/manuscripts/PRL_2026/LMMF/figures/scn_{fits,dynamics,si_slices}_<model>.{png,svg,pdf},
        scn_si_processing.{png,svg,pdf}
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
    msk = (gv["mask"] > 0) & np.all([np.isfinite(tg["R"][e] * tg["c"][e]) for e in range(4)], axis=0)
    M_ = lambda v: np.where(msk, v, np.nan)                                        # data on the fitted hours only
    brk = lambda v: np.where(np.r_[False, np.abs(np.diff(v)) > 12], np.nan, v)      # no lines across ±12 h wraps
    for e, col in ((0, C_CORE), (1, C_SHELL), (2, C_CORE2), (3, C_SHELL2)):
        a.plot(td, M_(tg["R"][e]), color=col, lw=0.5, alpha=0.7)
        a.plot(tt, Rmod[:, e], color=col, lw=1.1)
    for L, col in ((0, "#1b7837"), (1, "#762a83")):
        b.plot(td, brk(M_(np.angle(tg["Z"][2 * L + 1] * np.conj(tg["Z"][2 * L])) * CPD)), color=col, lw=0.5, alpha=0.7)
        b.plot(tt, brk(np.angle(r["Ze"][:, 2 * L + 1] * np.conj(r["Ze"][:, 2 * L])) * CPD), color=col, lw=1.1,
               label=f"lobe {'AB'[L]}")
    a.set_ylim(0, 1.02); a.set_ylabel("R"); plt.setp(a.get_xticklabels(), visible=False)
    b.set_ylim(-12, 12); b.set_yticks([-12, -6, 0, 6, 12]); b.axhline(0, color="0.6", lw=0.5)
    b.set_ylabel("shell − core (h)"); b.set_xlabel("time (days)"); b.set_xlim(0, T / 24)
    b.legend(frameon=False, fontsize=5, loc="lower left", ncol=1)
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


# ─── SI figure: processing and frequency estimation ──────────────────────────────────────────────
def hatch_spans(a, t, bad, **kw):
    """Hatched spans over the runs of `bad` (bool over the time grid t, days)."""
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    for s_, e_ in zip(edges[::2], edges[1::2]):
        a.axvspan(t[s_], t[min(e_, t.size - 1)], facecolor="none", edgecolor="0.55", hatch="/////", lw=0, zorder=1.5)


def validation(slices):
    """Synthetic-trace validation of the TTX/pre/post frequencies (scn_frequency_figure.validate), cached."""
    import scn_frequency_figure as FF
    f = MP("writeup", "scn_si_frequency_validation.npy")
    if os.path.exists(f):
        V = np.load(f, allow_pickle=True).item()
        if all(i in V for i in slices):
            return V
    V = {i: FF.validate(i, "epoch") for i in slices}
    np.save(f, V)
    return V


def fig_si_processing():
    import scn_targets as TG, scn_common as S, scn_epoch_processing as EP
    import scn_processing_slides as SP, scn_coreshell4 as C4, scn_frequency_figure as FF
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import spearmanr
    set_prl_style("pnas")
    fig = plt.figure(figsize=(PNAS_DOUBLE, 5.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=(2.0, 1.0), hspace=0.3, left=0.075, right=0.975, top=0.965,
                  bottom=0.075)
    top = gs[0].subgridspec(1, 2, wspace=0.27, width_ratios=(1.55, 1.0))
    lft = top[0].subgridspec(3, 1, hspace=0.24); rgt = top[1].subgridspec(2, 1, hspace=0.5)
    bot = gs[1].subgridspec(1, 4, wspace=0.5)
    g = TG.load(EX); gv = C4.tgload(EX); X, _ = S.load(EX); T = int(g["T"]); td = np.arange(T) / 24
    ttx, wash = int(g["ttx"]), int(g["wash"]); W = FF.windows(g)
    k = SP.example_cell(g, X); x = X[:, g["cells"][k]]
    base = np.empty(T); y = np.empty(T); ys = np.empty(T); pk = []
    for a_, b_ in EP.bounds(T, ttx, wash):
        seg = x[a_:b_, None]; bl = EP.baseline(seg, TG.PIPE["baseline_kind"]); base[a_:b_] = bl[:, 0]
        yy = EP.normalise(seg - bl, TG.PIPE["norm"])[:, 0]; y[a_:b_] = yy
        ys[a_:b_] = gaussian_filter1d(yy, EP.SMOOTH_H); pk.append(a_ + EP.segment_peaks(yy))
    pk = np.concatenate(pk)
    sc = x.max()
    # A: raw trace and epoch-wise baseline
    aA = fig.add_subplot(lft[0]); aB = fig.add_subplot(lft[1], sharex=aA); aC = fig.add_subplot(lft[2], sharex=aA)
    for a in (aA, aB, aC):
        a.axvspan(ttx / 24, wash / 24, color="0.92", lw=0)
    aA.plot(td, x / sc, color="0.2", lw=0.6, label="PER2::LUC (one cell of SCN1)")
    for j, (a_, b_) in enumerate(EP.bounds(T, ttx, wash)):
        aA.plot(td[a_:b_], base[a_:b_] / sc, color="#e08a00", lw=1.0, label="epoch-wise baseline" if j == 0 else None)
    aA.set_ylabel("raw (a.u.)"); aA.set_yticks([]); aA.legend(frameon=False, fontsize=5, ncol=2, loc="upper right")
    aA.set_ylim(top=aA.get_ylim()[1] * 1.15)
    aA.text(0.5 * (ttx + wash) / 24, 0.3, "TTX", ha="center", fontsize=6, transform=aA.get_xaxis_transform())
    pnas_panel_label(aA, "A", dx=-14)
    # B: detrended + normalised, smoothed, peaks; hatched: first 24 h after a treatment change (not used for f)
    aB.plot(td, y, color="0.7", lw=0.5, label="detrended, normalised")
    aB.plot(td, ys, color="k", lw=0.8, label="smoothed")
    aB.plot(pk / 24, np.interp(pk, np.arange(T), ys), "v", color="#b2182b", ms=2.5, label="peaks")
    bad = np.zeros(T, bool); bad[ttx:ttx + S.TRANSIENT_H] = True; bad[wash:wash + S.TRANSIENT_H] = True
    hatch_spans(aB, td, bad)
    aB.set_ylabel("normalised"); aB.set_ylim(-1.6, 2.3)
    aB.legend(frameon=False, fontsize=5, ncol=3, loc="upper right", handlelength=1.2, columnspacing=0.8)
    pnas_panel_label(aB, "B", dx=-14)
    # C: phase, linear between peaks, never across a treatment change (≤ 1 period extrapolation)
    ph = np.mod(gv["PH"][:, k], 2 * np.pi); ph[np.r_[False, np.diff(ph) < -np.pi]] = np.nan
    aC.plot(td, ph, color="k", lw=0.7)
    aC.plot(pk / 24, np.zeros(pk.size), "v", color="#b2182b", ms=2.5, clip_on=False)
    aC.set_yticks([0, np.pi, 2 * np.pi]); aC.set_yticklabels(["0", "π", "2π"]); aC.set_ylim(-0.3, 2 * np.pi + 0.3)
    aC.set_ylabel("phase θ"); aC.set_xlabel("time (days)"); aC.set_xlim(0, T / 24)
    plt.setp(aA.get_xticklabels(), visible=False); plt.setp(aB.get_xticklabels(), visible=False)
    pnas_panel_label(aC, "C", dx=-14)
    # D: period from peak times vs cycle number (TTX window), cycle slips counted against the slice reference period
    tps = FF.peaks_epoch(X[:, g["cells"]], ttx, wash); a_, b_ = W["ttx"]
    p_ref = FF.reference_period(tps, a_, b_); f, se, _ = FF.frequencies(tps, a_, b_)
    info = {}
    for c, tp in enumerate(tps):
        tt = FF.clean_peaks(tp[(tp >= a_) & (tp < b_)], p_ref)
        if tt.size < 4 or not np.isfinite(f[c]):
            continue
        n = np.r_[0.0, np.cumsum(np.maximum(1.0, np.round(np.diff(tt) / p_ref)))]
        cf = np.polyfit(n, tt, 1); info[c] = (tt, n, cf, np.std(tt - np.polyval(cf, n)))
    med_res = np.median([v[3] for v in info.values()])
    clean = [c for c, v in info.items() if np.all(np.diff(v[1]) == 1) and v[0].size >= 5 and v[3] < med_res]
    slip = sorted([c for c, v in info.items() if np.sum(np.diff(v[1]) == 2) == 1 and np.all(np.diff(v[1]) <= 2)
                   and v[3] < med_res], key=lambda c: abs(f[c] - np.nanmedian(f)))
    fq = np.array([f[c] for c in clean])
    pick = [clean[int(np.argmin(np.abs(fq - np.quantile(fq, q))))] for q in (0.08, 0.92)] + slip[:1]
    a = fig.add_subplot(rgt[0])
    cols = ("#1b9e77", "#d95f02", "#e7298a"); labs = []
    for c, col in zip(pick, cols):
        tt, n, cf, _ = info[c]; y0 = tt[0]
        a.plot(n, tt - y0 - n * p_ref, "o", color=col, ms=2.5)
        nn = np.linspace(0, n[-1], 50); a.plot(nn, np.polyval(cf, nn) - y0 - nn * p_ref, color=col, lw=0.8)
        labs.append([np.polyval(cf, n[-1]) - y0 - n[-1] * p_ref, n[-1] + 0.25, f"{f[c]:.3f} ± {se[c]:.3f}", col])
        for j in np.flatnonzero(np.diff(n) == 2):
            nm = n[j] + 1; a.plot(nm, np.polyval(cf, nm) - y0 - nm * p_ref, "o", mfc="w", mec=col, ms=2.5)
            a.annotate("missed peak", xy=(nm, np.polyval(cf, nm) - y0 - nm * p_ref), xytext=(0, 5),
                       textcoords="offset points", fontsize=4.8, color=col, ha="center", va="bottom")
    labs.sort(key=lambda q: q[0]); gap = 0.07 * np.ptp(a.get_ylim())         # labels: no overlap
    for j in range(1, len(labs)):
        labs[j][0] = max(labs[j][0], labs[j - 1][0] + gap)
    for yl_, xl_, s_, col in labs:
        a.text(xl_, yl_, s_, color=col, fontsize=4.8, va="center")
    a.axhline(0, color="0.6", lw=0.5, ls=":")
    a.set_xlim(-0.3, max(info[c][1][-1] for c in pick) + 2.6)
    a.set_xlabel("cycle number n (TTX)"); a.set_ylabel(r"peak time $-\,n P_\mathrm{ref}$ (h)")
    a.set_title(f"SCN{EX}, $P_\\mathrm{{ref}}$ = {p_ref:.1f} h; f ± SE (c/d)", fontsize=5.5)
    pnas_panel_label(a, "D", dx=-22)
    # E: coherence of the slice and the lobes with the measurement ceiling; hatched: masked hours
    a = fig.add_subplot(rgt[1])
    a.axvspan(ttx / 24, wash / 24, color="0.92", lw=0)
    hatch_spans(a, td, gv["mask"] <= 0)
    a.plot(td, gv["c"], color="0.4", ls=":", lw=0.9, label="ceiling c(t)")
    a.plot(td, gv["RA"], color="#1b7837", lw=0.8, label="lobe A"); a.plot(td, gv["RB"], color="#762a83", lw=0.8,
                                                                         label="lobe B")
    a.plot(td, gv["R"], color="k", lw=1.1, label="slice")
    a.set_ylim(0, 1.03); a.set_xlim(0, T / 24); a.set_xlabel("time (days)"); a.set_ylabel("coherence R")
    a.legend(frameon=False, fontsize=4.8, ncol=2, loc="lower right", handlelength=1.2, columnspacing=0.8)
    a.set_xticks(np.arange(0, T / 24, 4))
    pnas_panel_label(a, "E", dx=-22)
    # F–I: validation with synthetic traces (SCN1–3) and the TTX frequencies and their errors
    V = validation(SL); FR = {i: FF.analyse(i, "epoch") for i in SL}
    a = fig.add_subplot(bot[0]); lim = (0.75, 1.25)
    for kk, i in enumerate(SL):
        e_, t_ = V[i]["ttx"]["est"], V[i]["ttx"]["true"]; m = np.isfinite(e_) & np.isfinite(t_)
        a.plot(t_[m], e_[m], ".", ms=1.2, color=C_SL[kk], alpha=0.5, label=f"SCN{i}", rasterized=True)
    est = np.concatenate([V[i]["ttx"]["est"] for i in SL]); tru = np.concatenate([V[i]["ttx"]["true"] for i in SL])
    m = np.isfinite(est) & np.isfinite(tru)
    a.plot(lim, lim, color="k", lw=0.6); a.set_xlim(lim); a.set_ylim(lim)
    a.text(0.04, 0.97, f"ρ = {spearmanr(tru[m], est[m])[0]:.2f}\nmedian |err| {np.median(np.abs(est[m] - tru[m])):.3f} c/d",
           transform=a.transAxes, va="top", fontsize=5)
    a.set_xlabel("true TTX freq. (c/d)"); a.set_ylabel("estimated (c/d)")
    a.set_title("synthetic traces", fontsize=5.5)
    a.legend(frameon=False, fontsize=4.8, loc="lower right", markerscale=3, handletextpad=0.1)
    pnas_panel_label(a, "F", dx=-22)
    a = fig.add_subplot(bot[1]); lo_, hi_ = 3e-3, 0.3
    for kk, i in enumerate(SL):
        e_ = V[i]["ttx"]["est"] - V[i]["ttx"]["true"]; s_ = V[i]["ttx"]["se"]; m = np.isfinite(e_) & np.isfinite(s_)
        e_, s_ = e_[m], s_[m]; qb = np.quantile(s_, np.linspace(0, 1, 6)); xc, yc = [], []
        for lo, hi in zip(qb[:-1], qb[1:]):
            q = (s_ >= lo) & (s_ <= hi)
            if q.sum() > 10:
                xc.append(np.median(s_[q])); yc.append(1.4826 * np.median(np.abs(e_[q])))
        a.plot(xc, yc, "o-", color=C_SL[kk], ms=2.5, lw=0.8, label=f"SCN{i}")
    a.plot([lo_, hi_], [lo_, hi_], color="k", lw=0.6); a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(lo_, hi_); a.set_ylim(lo_, hi_)
    a.set_xlabel("predicted SE (c/d)"); a.set_ylabel("robust error SD (c/d)")
    a.set_title("synthetic traces, TTX", fontsize=5.5)
    a.legend(frameon=False, fontsize=4.8, loc="upper left"); pnas_panel_label(a, "G", dx=-24)
    a = fig.add_subplot(bot[2]); bins = np.linspace(0.75, 1.25, 41)
    for c_, lab, col in (("pre", "before TTX", "#4d4d4d"), ("ttx", "TTX", "#b2182b"), ("post", "after washout", "#2166ac")):
        v = FR[EX]["f"][c_]; v = v[np.isfinite(v)]
        a.hist(v, bins=bins, density=True, histtype="step", color=col, lw=0.9, label=lab)
    a.set_xlim(0.75, 1.25); a.set_yticks([]); a.set_xlabel(f"SCN{EX} frequency (c/d)"); a.set_ylabel("density")
    a.legend(frameon=False, fontsize=4.8, loc="upper right", handlelength=1.0); pnas_panel_label(a, "H", dx=-12)
    a = fig.add_subplot(bot[3]); bse = np.geomspace(2e-3, 0.3, 26)
    for kk, i in enumerate(SL):
        s_ = FR[i]["se"]["ttx"]; s_ = s_[np.isfinite(s_)]; ft = FR[i]["f"]["ttx"]; ft = ft[np.isfinite(ft)]
        a.hist(s_, bins=bse, histtype="step", color=C_SL[kk], lw=0.9, label=f"SCN{i}")
        a.axvline(0.5 * np.subtract(*np.percentile(ft, [75, 25])), color=C_SL[kk], ls="--", lw=0.8)
    a.set_xscale("log"); a.set_yticks([]); a.set_xlabel("TTX frequency SE (c/d)"); a.set_ylabel("cells")
    a.legend(frameon=False, fontsize=4.8, loc="upper left", handlelength=1.0); pnas_panel_label(a, "I", dx=-12)
    save(fig, "scn_si_processing")


# ─── SI figure: per-slice core/shell maps, phase rasters and coherence fits ─────────────────────
def fig_si_slices(model):
    import scn_targets as TG, scn_coreshell4 as C4
    import scn_coreshell_frequency as CF, scn_coreshell_geometry as GE, scn_orientation as OR
    set_prl_style("pnas")
    geo = json.load(open(MP("writeup", "scn_core_shell_geometry.json")))["slices"]
    fig = plt.figure(figsize=(PNAS_DOUBLE, 7.0))
    gs = GridSpec(3, len(SL), figure=fig, height_ratios=(1.3, 1.1, 2.5), hspace=0.2, wspace=0.3, left=0.085,
                  right=0.915, top=0.965, bottom=0.065)
    ECOL = (C_CORE, C_SHELL, C_CORE2, C_SHELL2); ELAB = ("cA", "sA", "cB", "sB"); LCOL = ("#1b7837", "#762a83")
    def map_frame(i):                       # display-frame coordinates, half width, y range incl. lobe labels
        d = CF.slice_data(i); A, c0 = OR.display(i); Pd = (d["xy"] - c0) @ A.T; half = 0.55 * np.ptp(Pd, axis=0).max()
        return half, Pd[:, 1].min() - 0.06 * half, Pd[:, 1].max() + 0.28 * half
    ratio = max(max(1.6, (hi - lo) / h) for h, lo, hi in map(map_frame, SL))       # common box aspect
    for kk, i in enumerate(SL):
        g = C4.tgload(i); tg = C4.load_targets(i); T = int(g["T"]); td = np.arange(T) / 24
        ttx, wash = g["ttx"] / 24, g["wash"] / 24
        # A: map (display frame: dorsal up), core/shell boundary, arrows → core, lobe labels
        d = CF.slice_data(i); xl, yl, ex, ey = GE.frame(d); gr = geo[str(i)]
        A, c0 = OR.display(i); Pd = (d["xy"] - c0) @ A.T
        a = fig.add_subplot(gs[0, kk])
        sc = a.scatter(Pd[:, 0], Pd[:, 1], c=d["f"] - np.median(d["f"]), cmap="RdBu_r", vmin=-0.08, vmax=0.08,
                       s=2.5, lw=0)
        core_boundary(a, d, gr, GE, A=A, c0=c0)
        u = np.array(gr["core_dir"]); half = 0.55 * np.ptp(Pd, axis=0).max()
        for L, s_ in ((0, -1.0), (1, 1.0)):
            v = A @ (s_ * u[0] * ex + u[1] * ey); cL = A @ (d["cen"][L] - c0)
            a.annotate("", xy=cL + 0.35 * half * v, xytext=cL, arrowprops=dict(arrowstyle="->", lw=0.8, color="k"))
            top_ = Pd[d["lobe"] == L, 1].max()
            a.text(cL[0], top_ + 0.06 * half, "AB"[L], ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                   color=LCOL[L])
        mid = 0.5 * (Pd.max(0) + Pd.min(0)); ylo, yhi = Pd[:, 1].min() - 0.06 * half, Pd[:, 1].max() + 0.28 * half
        span = ratio * half; ym = 0.5 * (ylo + yhi)
        a.set_xlim(mid[0] - half, mid[0] + half); a.set_ylim(ym - span / 2, ym + span / 2)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_xlabel(r"lateral $\leftarrow$ midline $\rightarrow$ lateral", fontsize=5, labelpad=1.5)
        a.set_ylabel(r"ventral $\rightarrow$ dorsal", fontsize=5, labelpad=1.5)
        a.set_title(f"SCN{i}", fontsize=7, fontweight="bold")
        if kk == 0:
            pnas_panel_label(a, "A", dx=-14)
        if kk == len(SL) - 1:
            cax = a.inset_axes([1.04, 0.1, 0.045, 0.8])
            cb = fig.colorbar(sc, cax=cax, ticks=[-0.08, 0, 0.08]); cb.ax.set_yticklabels(["−.08", "0", "+.08"])
            cb.set_label("TTX f − median (c/d)", fontsize=5)
        # B: phase raster relative to the slice mean phase, cells sorted by ensemble and TTX frequency (fast on top)
        PH = g["PH"][:, tg["idx"]]; Psi = np.angle(TG.mean_field(PH))
        rel = np.angle(np.exp(1j * (PH - Psi[:, None])))
        order = np.concatenate([np.where(tg["ens"] == e)[0][np.argsort(-tg["f"][tg["ens"] == e])] for e in range(4)])
        a = fig.add_subplot(gs[1, kk])
        im = a.imshow(rel[:, order].T, aspect="auto", cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi,
                      extent=(0, T / 24, order.size, 0), interpolation="nearest", rasterized=True)
        cum = np.r_[0, np.cumsum(tg["n"])]
        for b_ in cum[1:-1]:
            a.axhline(b_, color="k", lw=0.6 if b_ == cum[2] else 0.35)
        for t_ in (ttx, wash):
            a.axvline(t_, color="k", lw=0.5, ls="--")
        a.set_yticks(0.5 * (cum[:-1] + cum[1:])); a.set_yticklabels(ELAB, fontsize=5)
        for tl, col in zip(a.get_yticklabels(), ECOL):
            tl.set_color(col); tl.set_fontweight("bold")
        a.tick_params(axis="y", length=0, pad=1.5); plt.setp(a.get_xticklabels(), visible=False)
        if kk == 0:
            a.set_ylabel("cells", fontsize=5.5); pnas_panel_label(a, "B", dx=-14)
        if kk == len(SL) - 1:
            cax = a.inset_axes([1.04, 0.1, 0.045, 0.8])
            cb = fig.colorbar(im, cax=cax, ticks=[-np.pi, 0, np.pi]); cb.ax.set_yticklabels(["−π", "0", "π"])
            cb.set_label("θ − Ψ (rad)", fontsize=5)
        # C–E: core vs shell coherence of each lobe (data thin, fitted finite-N observable thick, ceiling dotted),
        # shell − core phase difference
        r = np.load(MP("coreshell4", f"scn{i}_{model}{C4.TAG}_fit.npy"), allow_pickle=True).item()
        tt = r["ti"] / 24; Rmod, _ = C4.observables(r["params"], i, r["Ze"], r["Z"])
        msk = (g["mask"] > 0) & np.all([np.isfinite(tg["R"][e] * tg["c"][e]) for e in range(4)], axis=0)
        M_ = lambda v: np.where(msk, v, np.nan)                                    # data on the fitted hours only
        sub = gs[2, kk].subgridspec(3, 1, hspace=0.16)
        axs = [fig.add_subplot(sub[j]) for j in range(3)]
        for a in axs:
            a.axvspan(ttx, wash, color="0.92", lw=0); a.set_xlim(0, T / 24)
        for L in (0, 1):
            a = axs[L]
            for e in (2 * L, 2 * L + 1):
                a.plot(td, M_(tg["c"][e]), color=ECOL[e], lw=0.5, ls=":")
                a.plot(td, M_(tg["R"][e]), color=ECOL[e], lw=0.5, alpha=0.75)
                a.plot(tt, Rmod[:, e], color=ECOL[e], lw=1.1)
            a.set_ylim(0, 1.03); plt.setp(a.get_xticklabels(), visible=False)
            a.text(0.015, 0.05, f"lobe {'AB'[L]}", transform=a.transAxes, fontsize=5.5, color=LCOL[L],
                   fontweight="bold")
            if kk == 0:
                a.set_ylabel("R")
        a = axs[2]
        def unwrap_breaks(v):                                                     # no lines across ±12 h wraps
            v = v.copy(); v[1:][np.abs(np.diff(v)) > 12] = np.nan; return v
        for L in (0, 1):
            a.plot(td, unwrap_breaks(M_(np.angle(tg["Z"][2 * L + 1] * np.conj(tg["Z"][2 * L])) * CPD)), color=LCOL[L],
                   lw=0.5, alpha=0.75)
            a.plot(tt, unwrap_breaks(np.angle(r["Ze"][:, 2 * L + 1] * np.conj(r["Ze"][:, 2 * L])) * CPD),
                   color=LCOL[L], lw=1.1, label=f"lobe {'AB'[L]}")
        a.axhline(0, color="0.6", lw=0.5); a.set_ylim(-12, 12); a.set_yticks([-12, -6, 0, 6, 12])
        a.set_xlabel("time (days)")
        if kk == 0:
            a.set_ylabel("shell − core (h)")
            pnas_panel_label(axs[0], "C", dx=-24); pnas_panel_label(axs[1], "D", dx=-24)
            pnas_panel_label(axs[2], "E", dx=-24)
            axs[0].legend(handles=[plt.Line2D([], [], color=C_CORE, label="core"),
                                   plt.Line2D([], [], color=C_SHELL, label="shell"),
                                   plt.Line2D([], [], color="0.4", lw=0.5, label="data"),
                                   plt.Line2D([], [], color="0.4", lw=1.1, label="model"),
                                   plt.Line2D([], [], color="0.4", lw=0.5, ls=":", label="ceiling")],
                          frameon=False, fontsize=5, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=5,
                          handlelength=1.4, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)
            a.legend(frameon=False, fontsize=4.6, loc="lower left", ncol=2, handlelength=1.0)
    save(fig, f"scn_si_slices_{model}")


if __name__ == "__main__":
    FIGS = (sys.argv[sys.argv.index("--figs") + 1] if "--figs" in sys.argv else "fits,dynamics,si").split(",")
    set_prl_style("pnas")
    if "si" in FIGS:
        fig_si_processing()
    for model in MODELS_ARG:
        if "fits" in FIGS:
            fig_fits(model)
        if "dynamics" in FIGS:
            fig_dynamics(model)
        if "si" in FIGS:
            fig_si_slices(model)
        print(f"[figures] {model} done", flush=True)
