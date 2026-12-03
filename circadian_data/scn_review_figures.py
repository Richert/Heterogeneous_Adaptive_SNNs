r"""
Review figures (2026-12-02): what changed in our view of the SCN data (SCN_REVIEW §34)
=====================================================================================

Three diagnostic figures (columns SCN1–4), built from the analyses of scn_washout_reset, scn_targets (v2 vs v3) and
scn_coupling_inference (run those first: `scn_coupling_inference.py synth data calib degree spatial`):

  review_washout_reset   A  phase-transition test: each cell's first post-washout peak vs its TTX rhythm extrapolated
                            to washout (diagonal = no reset; flat band = every cell reset to one phase)
                         B  shell lead over the first 5 post-washout peaks (data) vs free drift from the measured
                            core–shell frequency difference; κ/Δω = coupling relative to the locking threshold
                         C  peak-time IQR of cores and shells per post-washout peak (collapse, then re-dispersion)
                         D  cycle-resolved single-cell amplitude relative to pre-TTX (last TTX cycles, post-washout
                            cycles 1–6): the reset is not an amplitude effect (SCN3 is above pre-TTX at cycle 1)
  review_targets         A  slice R around washout: v2 targets (phases interpolated across washout), v3 targets (never
                            across), free drift of each cell from its last TTX peak, and the v2 tr fit; old ±24 h mask
                            and v3 masked hours shaded
                         B  the v2 tr fit's coupling multiplier ρ(t): block, recovery ramp, rebound at its cap — the
                            ingredients the interpolation artefact demanded
  review_single_cell     A  residual coupling into the cores under TTX (single-cell regression, IV, Σ of sources):
                            data vs the same estimator on a simulated tr fit (truth marked)
                         B  calibration: estimator output vs coupling scale x (tr fit = 1), data level; x at which the
                            model matches the data's post-washout R and peak IQR
                         C  within-ensemble phase map after washout vs position along the core→shell axis (ρ for
                            position and for TTX frequency, pre / post)
                         D  coupling estimate for unconnected vs connected cells (Abel's MIC network)

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_review_figures.py [--slices 1,2,3,4]
Output: data_paths.MPMF/circadian_data/review/review_*.{png,pdf}
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data_paths as dp
import scn_common as S
import scn_targets as TG
import scn_coreshell4 as C4
import scn_washout_reset as W
import scn_coupling_inference as CI
from prl_style import set_prl_style, PNAS_DOUBLE, pnas_panel_label

OUT = dp.ensure(os.path.join(S.OUT, "review"))
C_CORE, C_SHELL = "#08519c", "#e6550d"
CPD = 24 / (2 * np.pi)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220)
    plt.close(fig)
    print(f"[saved] {os.path.join(OUT, name)}.png", flush=True)


def _grid(rows, n, h):
    fig, ax = plt.subplots(rows, n, figsize=(PNAS_DOUBLE, h), squeeze=False,
                           gridspec_kw=dict(hspace=0.55, wspace=0.38, left=0.08, right=0.985, top=0.95, bottom=0.07))
    return fig, ax


def label_rows(ax, letters):
    for r, L in enumerate(letters):
        pnas_panel_label(ax[r, 0], L, dx=-24)


# ─── 1. washout as a reset ───────────────────────────────────────────────────────────────────────
def fig_washout(slices):
    fig, ax = _grid(4, len(slices), 7.6)
    for k, i in enumerate(slices):
        r, d = W.analyse(i); amp = W.cycle_amplitudes(i); dr = r["drift"]
        a = ax[0, k]
        a.scatter(d["Lp"], d["Lo"][:, 0], s=2.5, c="k", alpha=0.45, lw=0)
        a.plot([0, 30], [0, 30], color="#d62728", ls="--", lw=0.8)
        a.set_xlim(0, 30); a.set_ylim(0, 30); a.set_title(f"SCN{i}", fontweight="bold")
        a.set_xlabel("predicted latency (h)", fontsize=6)
        a.text(0.03, 0.97, f"coherence {r['coh_pred']:.2f} → {r['coh_obs'][0]:.2f}\nslope {r['slope']:.2f}",
               transform=a.transAxes, va="top", fontsize=5.5)
        if k == 0:
            a.set_ylabel("observed latency (h)")
        n = np.arange(1, len(r["coreshell"]) + 1)
        lead = -np.array([q["shell_minus_core"] for q in r["coreshell"]])
        a = ax[1, k]
        a.plot(n, lead, "o-", color=C_SHELL, ms=3, lw=1.0, label="data")
        a.plot(n, lead[0] + dr["free_lead_h_per_day"] * (n - 1), ":", color="0.4", lw=1.0, label="free drift (Δf)")
        a.axhline(0, color="0.7", lw=0.5); a.set_xticks(n)
        rr = dr["r_kappa_over_dw"]
        a.text(0.03, 0.97, f"Δf {dr['df_cpd']:+.3f} c/d\nκ/Δω " + (f"{rr:.2f}" if np.isfinite(rr) else "locked"),
               transform=a.transAxes, va="top", fontsize=5.5)
        a.set_xlabel("post-washout peak", fontsize=6)
        if k == 0:
            a.set_ylabel("shell lead (h)"); a.legend(frameon=False, fontsize=5, loc="lower right")
        a = ax[2, k]
        a.plot(n, [q["iqr_core"] for q in r["coreshell"]], "o-", color=C_CORE, ms=3, lw=1.0, label="cores")
        a.plot(n, [q["iqr_shell"] for q in r["coreshell"]], "s-", color=C_SHELL, ms=3, lw=1.0, label="shells")
        a.set_ylim(0, None); a.set_xticks(n); a.set_xlabel("post-washout peak", fontsize=6)
        if k == 0:
            a.set_ylabel("peak-time IQR (h)"); a.legend(frameon=False, fontsize=5)
        a = ax[3, k]
        for nm, col in (("core", C_CORE), ("shell", C_SHELL)):
            y = np.concatenate([amp[nm]["ttx"], [np.nan], amp[nm]["post"]])
            a.plot(np.arange(y.size), y, "o-", color=col, ms=3, lw=1.0, label=nm + "s")
        nt = amp["core"]["ttx"].size
        a.axvline(nt, color="#1f77b4", lw=0.8); a.axhline(1, color="0.7", lw=0.5, ls="--")
        a.set_xticks(list(range(nt)) + list(range(nt + 1, nt + 1 + amp["core"]["post"].size)))
        a.set_xticklabels([f"T{j - nt}" for j in range(nt)] + [str(j) for j in range(1, amp["core"]["post"].size + 1)],
                          fontsize=5)
        a.set_ylim(0, None); a.set_xlabel("cycle (T: last TTX, 1–6: post)", fontsize=6)
        if k == 0:
            a.set_ylabel("amplitude / pre-TTX")
    label_rows(ax, "ABCD")
    save(fig, "review_washout_reset")


# ─── 2. what the old targets got wrong ───────────────────────────────────────────────────────────
def free_drift_R(g, pk):
    """Slice R if every cell kept drifting at its TTX frequency after its last TTX peak (up to washout)."""
    PH = g["PH"]; om = g["om"]; wash = int(g["wash"]); T = PH.shape[0]; ext = PH.copy()
    for c in range(PH.shape[1]):
        tt = pk[1][c][pk[1][c] < wash]
        if tt.size and np.isfinite(om[c]):
            tL = tt[-1]; t = np.arange(int(np.ceil(tL)), wash + 1)
            ext[t, c] = np.interp(tL, np.arange(T), PH[:, c]) + om[c] * (t - tL)
        ext[wash + 1:, c] = np.nan
    ok = np.isfinite(ext)
    with np.errstate(invalid="ignore"):
        return np.abs(np.where(ok, np.exp(1j * np.nan_to_num(ext)), 0).sum(1)) / np.maximum(ok.sum(1), 1)


def fig_targets(slices):
    fig, ax = _grid(2, len(slices), 4.2)
    for k, i in enumerate(slices):
        g2 = TG.load(i); g3 = TG.load(i, version="_v3"); gg, x, pk = W.epoch_peaks(i)
        ttx, wash = int(g2["ttx"]), int(g2["wash"]); t = np.arange(wash - 96, min(wash + 97, int(g2["T"])))
        h = t - wash; Rf = free_drift_R(g2, pk)
        f = os.path.join(C4.OUT, f"scn{i}_tr_v2_fit.npy")
        a = ax[0, k]
        a.axvspan(-24, 24, color="0.92", lw=0, label="v2 mask (±24 h)")
        m3 = g3["mask"][t] == 0
        a.fill_between(h, 0, 0.04, where=m3, color="#7f7f7f", lw=0, step="mid", label="v3 masked")
        a.plot(h, g2["R"][t], color="0.55", lw=1.0, label="v2 target (interp. across washout)")
        a.plot(h, np.where(g3["mask"][t] > 0, g3["R"][t], np.nan), color="k", lw=1.2, label="v3 target")
        a.plot(h[h <= 0], Rf[t][h <= 0], ":", color="#2ca02c", lw=1.2, label="free drift from last TTX peak")
        if os.path.exists(f):
            r = np.load(f, allow_pickle=True).item(); tm = r["ti"]; sel = (tm >= t[0]) & (tm <= t[-1])
            a.plot(tm[sel] - wash, g2["c"][tm[sel]] * np.abs(r["Z"][sel]), color="#d62728", lw=1.0, label="v2 tr fit")
            p = r["params"]
            b = ax[1, k]; th = np.arange(ttx - 24, min(wash + 97, int(g2["T"])), 0.25)
            b.semilogy((th - wash) / 24, C4.rho_any(p, i, th, float(ttx), float(wash)), color="#d62728", lw=1.0)
            b.axvline(0, color="#1f77b4", lw=0.8); b.axvline((ttx - wash) / 24, color="0.5", lw=0.6, ls="--")
            b.axhline(1, color="0.7", lw=0.5)
            b.text(0.03, 0.04, f"f_ttx {p['f_ttx']:.3f}\nramp from {(C4.t_rec(p, ttx, wash) - wash):.0f} h\n"
                   f"f_wash {p['f_wash']:.1f} (cap 5) → f_post {p['f_post']:.2f}", transform=b.transAxes,
                   fontsize=5, va="bottom")
            b.set_xlabel("days rel. washout", fontsize=6)
            if k == 0:
                b.set_ylabel("v2 tr coupling ρ(t)")
        a.set_ylim(0, 1.02); a.set_xlim(-96, 96); a.set_xticks([-96, -48, 0, 48, 96])
        a.set_xlabel("h rel. washout", fontsize=6); a.set_title(f"SCN{i}", fontweight="bold")
        if k == 0:
            a.set_ylabel("slice R"); a.legend(frameon=False, fontsize=4.6, loc="upper left")
    label_rows(ax, "AB")
    save(fig, "review_targets")


# ─── 3. single-cell view ─────────────────────────────────────────────────────────────────────────
def _crossings(x, y, level):
    lx = np.log(x); out = []
    for j in range(len(x) - 1):
        a, b = y[j] - level, y[j + 1] - level
        if np.isfinite(a) and np.isfinite(b) and a * b <= 0 and a != b:
            out.append(float(np.exp(lx[j] + (lx[j + 1] - lx[j]) * a / (a - b))))
    return out


def fig_single_cell(slices):
    res = np.load(os.path.join(CI.OUT, "results.npy"), allow_pickle=True).item()
    cal = np.load(os.path.join(CI.OUT, "calib.npy"), allow_pickle=True).item()
    spa = json.load(open(os.path.join(CI.OUT, "spatial_check.json")))
    deg = np.load(os.path.join(CI.OUT, "degree_split.npy"), allow_pickle=True).item()
    fig, ax = _grid(4, len(slices), 7.8)
    for k, i in enumerate(slices):
        # A: residual coupling under TTX
        a = ax[0, k]; r = res[i]; bsel = [3, 4]; names = ["TTX d3–4", "TTX d5+"]
        for key, col, off in (("data", "k", -0.1), ("synth", "#1f77b4", 0.1)):
            e = r[key]
            y = e["est"][0, bsel, 1, 2]; lo = e["lo"][0, bsel, 1, 2]; hi = e["hi"][0, bsel, 1, 2]
            a.errorbar(np.arange(2) + off, y, yerr=[y - lo, hi - y], fmt="o", color=col, ms=3, lw=0.8,
                       label=key if key == "data" else "simulated tr fit")
        tru = r["truth"][0, bsel, 2]
        a.plot(np.arange(2) + 0.1, np.minimum(tru, 0.115), "_", color="#1f77b4", ms=10, mew=1.5, label="truth")
        for j, v in enumerate(tru):
            if v > 0.115:                                       # the v2 fit's late-TTX ramp (interpolation artefact)
                a.annotate(f"truth {v:.2f}\n(v2 ramp)", (j + 0.1, 0.115), xytext=(j - 0.35, 0.07), fontsize=4.8,
                           color="#1f77b4", arrowprops=dict(arrowstyle="->", lw=0.5, color="#1f77b4"))
        a.axhline(0, color="0.6", lw=0.5); a.set_xticks(range(2)); a.set_xticklabels(names, fontsize=5.5)
        a.set_ylim(-0.12, 0.12); a.set_title(f"SCN{i}", fontweight="bold")
        if k == 0:
            a.set_ylabel("coupling into cores\nunder TTX (rad/h)", fontsize=6); a.legend(frameon=False, fontsize=4.8)
        # B: calibration
        a = ax[1, k]; c = cal[i]; x = c["scales"]; y = c["sim"][:, :, 1]
        a.fill_between(x, np.nanmin(y, 1), np.nanmax(y, 1), color="#1f77b4", alpha=0.25, lw=0)
        a.plot(x, np.nanmean(y, 1), "o-", color="#1f77b4", ms=2.5, lw=0.9, label="model (estimator)")
        a.axhline(c["data"][1], color="k", ls="--", lw=0.9, label="data")
        for col_, lab, ls_, yy in ((5, "R", "-", 0.97), (4, "IQR", "-.", 0.86)):
            for xc in _crossings(x, np.nanmean(c["sim"][:, :, col_], 1), c["data"][col_]):
                a.axvline(xc, color="#2ca02c", ls=ls_, lw=0.8)
                a.text(xc, yy, lab, transform=a.get_xaxis_transform(), fontsize=5, color="#2ca02c", ha="center",
                       va="top", bbox=dict(fc="w", ec="none", pad=0.3))
        a.axvline(1, color="#d62728", ls=":", lw=0.8); a.set_xscale("log")
        a.set_xlabel("coupling scale x (tr fit = 1)", fontsize=6)
        if k == 0:
            a.set_ylabel("estimated coupling\nafter washout (rad/h)", fontsize=6); a.legend(frameon=False, fontsize=4.8)
        # C: spatial phase map
        a = ax[2, k]; inp = CI.data_inputs(i); ens = inp["ens"]; axc = CI.axis_coordinate(i)
        phi = np.array(spa[str(i)]["post"]["phi"], float)
        for e in range(4):
            m = (ens == e) & np.isfinite(phi)
            a.scatter(axc[m] - np.nanmean(axc[m]), phi[m] - np.nanmean(phi[m]), s=2.5, lw=0, alpha=0.6,
                      color=C_CORE if e % 2 == 0 else C_SHELL)
        q = spa[str(i)]
        a.text(0.03, 0.97, f"ρ position {q['pre']['rho_axis']:+.2f} / {q['post']['rho_axis']:+.2f}\n"
               f"ρ frequency {q['pre']['rho_freq']:+.2f} / {q['post']['rho_freq']:+.2f}\n(pre / post)",
               transform=a.transAxes, va="top", fontsize=5)
        a.set_ylim(-6, 6); a.axhline(0, color="0.7", lw=0.5)
        a.set_xlabel("position along core→shell axis", fontsize=6)
        if k == 0:
            a.set_ylabel("phase within ensemble\nafter washout (h)", fontsize=6)
        # D: connectivity split
        a = ax[3, k]; dd = deg[str(i)]
        for j, (cls, lab) in enumerate(((0, "unconnected"), (1, "connected"))):
            v = dd["est"][cls][1]; lo, hi = dd["ci"][1 + 2 * cls]
            a.errorbar(j, v, yerr=[[v - lo], [hi - v]], fmt="o", color="k", ms=3, lw=0.8)
            a.text(j, 0.03, f"n {dd['n_cells'][cls]}", transform=a.get_xaxis_transform(), ha="center", fontsize=5)
        m1 = np.nanmean(cal[i]["sim"][:, :, 1], 1)
        a.axhline(np.interp(0.0, np.log(cal[i]["scales"]), m1), color="#1f77b4", ls="--", lw=0.8,
                  label="model at fitted coupling")
        a.axhline(0, color="0.6", lw=0.5); a.set_xlim(-0.6, 1.6); a.set_xticks([0, 1])
        a.set_xticklabels(["unconnected", "connected"], fontsize=5.5)
        if k == 0:
            a.set_ylabel("estimated coupling\ninto cores (rad/h)", fontsize=6)
            a.legend(frameon=False, fontsize=4.8, loc="center right")
    label_rows(ax, "ABCD")
    save(fig, "review_single_cell")


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    slices = arg("--slices", [1, 2, 3, 4], lambda s_: [int(v) for v in s_.split(",")])
    set_prl_style("pnas")
    fig_washout(slices); fig_targets(slices); fig_single_cell(slices)
