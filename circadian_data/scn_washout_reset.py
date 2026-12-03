r"""
TTX washout as a natural reset experiment: single-cell phase-transition test, core/shell relaxation, distance to locking
======================================================================================================================

Diagnostics on the raw single-cell traces (epoch-wise peaks of the paper's pipeline, scn_targets.PIPE; cells = the
TTX-rhythmic cells of scn_targets, core/shell labels of scn_coreshell4):

  events    common abrupt events across cells (handling, medium change, temperature): per hour, the fraction of cells
            whose hourly first difference has a robust |z| > 3. In the coupled epochs the synchronised circadian rise
            also scores (confound); under TTX the index is clean. Washout shows the medium/luciferin jump.
  ptc       phase-transition test at washout. Per cell, the predicted latency of the first post-washout peak if the
            cell had kept its TTX rhythm (last TTX peak t_L, TTX period P_i = 2π/ω_i): L_pred = P_i − ((t_wash − t_L)
            mod P_i), against the observed latency L_obs (first peak > SKIP h after washout). No reset: slope 1; type-0
            reset: slope 0. Also the phase coherence of the predicted vs observed 1st-3rd post-washout peaks, and the
            common latency vs the circular mean of the predicted latencies (internal = collapse onto the population's
            own mean phase; external = phase set by the washout time).
  coreshell shell − core latency of the 1st-5th post-washout peaks (per lobe) and their IQR: does the reset include the
            shells, and how does the shell lead develop afterwards?
  drift     distance to the shell-locking transition from the post-washout shell drift: the lead φ(t) of the shells
            grows from peak 1 to peak 5 (4 d); for a shell driven by its core, dφ/dt = Δω (1 − r sin φ) with Δω the
            measured core–shell difference of the median TTX frequencies and r = κ/Δω the coupling relative to the
            locking threshold (r < 1: shells beat; r > 1: locked). r is solved from the observed time to drift from
            φ(peak 1) to φ(peak 5). Crude (ignores within-ensemble spread, R < 1 and the decay of the washout transient),
            but model-light.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_washout_reset.py [--slices 1,2,3,4,5]
Output: data_paths.MPMF/circadian_data/washout_reset/{events.png, washout_ptc.png, summary.json}
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data_paths as dp
import scn_common as S
import scn_targets as TG
import scn_epoch_processing as EP

OUT = dp.ensure(os.path.join(S.OUT, "washout_reset"))
SKIP = 2.0                      # h after washout before a peak counts (medium/luciferin jump)
N_PEAKS = 5                     # post-washout peaks analysed
P_REF = 24.0                    # reference period of the coupled network (h)


def cmean(x, P=P_REF):
    """Circular mean of times x (h) modulo P."""
    return float((np.angle(np.nanmean(np.exp(2j * np.pi * np.asarray(x) / P))) * P / (2 * np.pi)) % P)


def cdiff(x, P=P_REF):
    """Circular mean of time differences x (h), wrapped to (−P/2, P/2]."""
    return float(np.angle(np.nanmean(np.exp(2j * np.pi * np.asarray(x) / P))) * P / (2 * np.pi))


def coh(x, P=P_REF):
    return float(np.abs(np.nanmean(np.exp(2j * np.pi * np.asarray(x) / P))))


def iqr(x):
    return float(np.subtract(*np.nanpercentile(x, [75, 25])))


def epoch_peaks(i):
    """Targets g, raw traces x (T, N) of the target cells, and per epoch a list of per-cell peak times (h)."""
    g = TG.load(i); X, _ = S.load(i); T = X.shape[0]; ttx, wash = int(g["ttx"]), int(g["wash"])
    x = X[:, g["cells"]]; pk = []
    for a, b in EP.bounds(T, ttx, wash):
        seg = x[a:b]; bl = EP.baseline(seg, TG.PIPE["baseline_kind"]); y = EP.normalise(seg - bl, TG.PIPE["norm"])
        pk.append([a + EP.segment_peaks(y[:, c]) for c in range(seg.shape[1])])
    return g, x, pk


def events(i):
    X, _ = S.load(i)
    d = np.diff(X, axis=0); med = np.median(d, axis=0); mad = 1.4826 * np.median(np.abs(d - med), axis=0)
    z = (d - med) / np.where(mad > 0, mad, np.nan)
    return dict(mean=X.mean(1), frac=np.nanmean(np.abs(z) > 3, axis=1))


def latencies(g, pk):
    """Predicted (TTX rhythm continued) and observed latencies of the post-washout peaks, per cell (NaN if missing)."""
    ttx, wash = int(g["ttx"]), int(g["wash"]); P = 2 * np.pi / g["om"]; n = len(pk[1])
    Lp = np.full(n, np.nan); Lo = np.full((n, N_PEAKS), np.nan)
    for c in range(n):
        tt = pk[1][c]; tt = tt[(tt > ttx + 24) & (tt < wash)]
        tw = pk[2][c]; tw = tw[tw > wash + SKIP]
        if tt.size and np.isfinite(P[c]):
            Lp[c] = P[c] - ((wash - tt[-1]) % P[c])
        k = min(tw.size, N_PEAKS)
        Lo[c, :k] = tw[:k] - wash - P_REF * np.arange(k)        # latency of peak n, folded back by n reference cycles
    return Lp, Lo


def drift_ratio(lead0, lead1, dt, dw):
    """r = κ/Δω from the time dt (h) the lead needs to grow from lead0 to lead1 (h) under dφ/dt = Δω (1 − r sin φ).
    NaN if the lead does not grow (locked near zero lead) or no r reproduces dt."""
    p0, p1 = 2 * np.pi * lead0 / P_REF, 2 * np.pi * lead1 / P_REF
    if not (p1 > p0 > -np.pi / 2 and dw > 0 and p1 < np.pi / 2):
        return np.nan
    T = lambda r: quad(lambda p: 1.0 / (dw * (1 - r * np.sin(p))), p0, p1)[0]
    r_max = 1 / np.sin(p1) - 1e-9 if p1 > 0 else 50.0
    lo, hi = -5.0, min(r_max, 50.0)
    if not (T(lo) < dt < T(hi)):
        return np.nan
    return float(brentq(lambda r: T(r) - dt, lo, hi))


def analyse(i):
    import scn_coreshell4 as C4
    g, x, pk = epoch_peaks(i)
    Lp, Lo = latencies(g, pk)
    ok = np.isfinite(Lp) & np.isfinite(Lo[:, 0]); m = ok & (Lo[:, 0] < 30)
    slope = float(np.polyfit(Lp[m], Lo[m, 0], 1)[0]) if m.sum() > 5 else np.nan
    r = dict(n=int(ok.sum()), coh_pred=coh(Lp[ok]), coh_obs=[coh(Lo[:, k]) for k in range(3)],
             latency_obs=float(np.nanmedian(Lo[:, 0])), latency_iqr=iqr(Lo[:, 0]), latency_pred_iqr=iqr(Lp[ok]),
             latency_pred_cmean=cmean(Lp[ok]), slope=slope,
             r_pred_obs=float(np.corrcoef(Lp[m], Lo[m, 0])[0, 1]) if m.sum() > 5 else np.nan,
             wash_clock_h=int(g["wash"]) % 24)
    # core / shell
    tg = C4.load_targets(i); ens = np.full(x.shape[1], -1); ens[tg["idx"]] = tg["ens"]
    core, shell = np.isin(ens, (0, 2)), np.isin(ens, (1, 3))
    rows = []
    for k in range(N_PEAKS):
        lc, ls = Lo[core, k], Lo[shell, k]
        ref = cmean(lc[np.isfinite(lc)])
        rows.append(dict(peak=k + 1, shell_minus_core=cdiff(ls[np.isfinite(ls)] - ref),
                         A=cdiff(Lo[ens == 1, k][np.isfinite(Lo[ens == 1, k])] - cmean(Lo[ens == 0, k][np.isfinite(Lo[ens == 0, k])])),
                         B=cdiff(Lo[ens == 3, k][np.isfinite(Lo[ens == 3, k])] - cmean(Lo[ens == 2, k][np.isfinite(Lo[ens == 2, k])])),
                         iqr_core=iqr(lc), iqr_shell=iqr(ls)))
    r["coreshell"] = rows
    # drift → distance to locking
    f = tg["f"]; e = tg["ens"]
    df = float(np.median(f[np.isin(e, (1, 3))]) - np.median(f[np.isin(e, (0, 2))]))      # c/d, shell − core
    dw = 2 * np.pi * df / 24                                                              # rad/h
    lead0, lead1 = -rows[0]["shell_minus_core"], -rows[-1]["shell_minus_core"]            # lead > 0: shell ahead
    dt = P_REF * (N_PEAKS - 1)
    r["drift"] = dict(df_cpd=df, free_lead_h_per_day=24 * df, lead_first=lead0, lead_last=lead1,
                      observed_lead_h_per_day=(lead1 - lead0) / (N_PEAKS - 1),
                      r_kappa_over_dw=drift_ratio(lead0, lead1, dt, dw))
    return r, dict(g=g, x=x, Lp=Lp, Lo=Lo)


def cycle_amplitudes(i, n_ttx=3, n_post=6):
    """Cycle-resolved relative single-cell amplitude: (peak − mean of the flanking troughs) / mean level over the
    cycle, from the lightly smoothed raw trace (cancels the multiplicative luciferin jump at medium changes), relative
    to the cell's median pre-TTX value. Median over core / shell cells for the last n_ttx TTX cycles and the first
    n_post post-washout cycles (a lagging amplitude would make the washout reset an amplitude effect; it is not one)."""
    from scipy.ndimage import gaussian_filter1d
    import scn_coreshell4 as C4
    g, x, pk = epoch_peaks(i); ttx, wash = int(g["ttx"]), int(g["wash"])
    xs = gaussian_filter1d(x, 2.0, axis=0)
    tg = C4.load_targets(i); ens = np.full(x.shape[1], -1); ens[tg["idx"]] = tg["ens"]

    def amps(c, peaks, lo, hi):
        out = []
        for p in peaks:
            p = int(round(p))
            if p - 12 < lo or p + 12 >= hi:
                out.append(np.nan); continue
            tl = xs[max(lo, p - 18):p, c].min(); tr = xs[p:min(hi, p + 18), c].min()
            out.append((xs[p, c] - 0.5 * (tl + tr)) / xs[max(lo, p - 12):min(hi, p + 12), c].mean())
        return np.array(out)
    pre = np.full(x.shape[1], np.nan); A_t = np.full((x.shape[1], n_ttx), np.nan); A_p = np.full((x.shape[1], n_post), np.nan)
    for c in range(x.shape[1]):
        p0 = pk[0][c][(pk[0][c] > 24) & (pk[0][c] < ttx - 12)]
        if p0.size:
            pre[c] = np.nanmedian(amps(c, p0, 0, ttx))
        p1 = pk[1][c][pk[1][c] < wash]
        if p1.size >= n_ttx:
            A_t[c] = amps(c, p1[-n_ttx:], ttx, wash)
        p2 = pk[2][c][pk[2][c] > wash + SKIP][:n_post]
        a2 = amps(c, p2, wash, x.shape[0]); A_p[c, :a2.size] = a2
    out = {}
    for nm, sel in (("core", np.isin(ens, (0, 2))), ("shell", np.isin(ens, (1, 3)))):
        out[nm] = dict(ttx=np.nanmedian(A_t[sel] / pre[sel, None], 0), post=np.nanmedian(A_p[sel] / pre[sel, None], 0))
    return out


def main(slices):
    summ = {}
    fe, ae = plt.subplots(len(slices), 2, figsize=(11, 2.2 * len(slices)), squeeze=False)
    fp, ap = plt.subplots(2, len(slices), figsize=(3.2 * len(slices), 6.4), squeeze=False)
    for k, i in enumerate(slices):
        ev = events(i); r, d = analyse(i); summ[str(i)] = r
        g = d["g"]; ttx, wash = int(g["ttx"]), int(g["wash"])
        dr = r["drift"]
        print(f"SCN{i}: n={r['n']} | coherence of 1st post-washout peak: predicted {r['coh_pred']:.2f}, observed "
              f"{r['coh_obs'][0]:.2f} (2nd {r['coh_obs'][1]:.2f}, 3rd {r['coh_obs'][2]:.2f}) | slope obs~pred "
              f"{r['slope']:.2f} | common latency {r['latency_obs']:.1f} h (IQR {r['latency_iqr']:.1f}) vs predicted "
              f"population mean {r['latency_pred_cmean']:.1f} h", flush=True)
        print("    shell − core per peak (h): " + "  ".join(f"{q['shell_minus_core']:+.1f}" for q in r["coreshell"]) +
              " | IQR core/shell: " + "  ".join(f"{q['iqr_core']:.1f}/{q['iqr_shell']:.1f}" for q in r["coreshell"]),
              flush=True)
        print(f"    shell lead growth {dr['observed_lead_h_per_day']:+.2f} h/day vs free drift "
              f"{dr['free_lead_h_per_day']:+.2f} h/day (Δf {dr['df_cpd']:+.3f} c/d) → κ/Δω = {dr['r_kappa_over_dw']:.2f}",
              flush=True)
        # events figure
        a = ae[k, 0]; a.plot(ev["mean"], "k", lw=0.8); a.set_ylabel(f"SCN{i}\nslice mean")
        a = ae[k, 1]; a.plot(np.arange(ev["frac"].size) + 0.5, ev["frac"], "k", lw=0.7); a.set_ylabel("frac |z| > 3")
        for a in ae[k]:
            a.axvline(ttx, color="r", lw=0.8); a.axvline(wash, color="b", lw=0.8)
        # PTC figure
        a = ap[0, k]; a.scatter(d["Lp"], d["Lo"][:, 0], s=4, c="k", alpha=0.5); a.plot([0, 30], [0, 30], "r--", lw=0.8)
        a.set_xlim(0, 32); a.set_ylim(0, 32); a.set_title(f"SCN{i}: 1st post-washout peak")
        a.set_xlabel("predicted latency (h)")
        a = ap[1, k]; t = np.arange(d["x"].shape[0]); mx = d["x"].mean(1)
        a.plot(t - wash, mx / mx[wash - 48:wash].mean(), "k", lw=0.8); a.axvline(0, color="b", lw=0.8)
        for v in r["latency_obs"] + P_REF * np.arange(4):
            a.axvline(v, color="0.6", ls=":", lw=0.7)
        a.set_xlim(-72, 96); a.set_xlabel("h after washout")
    ap[0, 0].set_ylabel("observed latency (h)"); ap[1, 0].set_ylabel("slice mean / pre-washout mean")
    for a in ae[-1]:
        a.set_xlabel("time (h)")
    fe.tight_layout(); fe.savefig(os.path.join(OUT, "events.png"), dpi=120)
    fp.tight_layout(); fp.savefig(os.path.join(OUT, "washout_ptc.png"), dpi=120)
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    main(arg("--slices", [1, 2, 3, 4, 5], lambda s_: [int(v) for v in s_.split(",")]))
