r"""
Diagnostic: single-cell PER2::LUC envelope and baseline as a data-driven proxy of the coupling time course
=========================================================================================================

Per slice (SCN1–4) and four-ensemble group (core / shell × lobe; scn_coreshell4 targets), per cell, per epoch
(pre-TTX | TTX | washout, processed separately so medium changes do not leak across epochs; scn_pipeline_validation):
  B_i(t)   baseline: 48-h mirror-padded moving average of the trace
  A_i(t)   envelope: 24-h smoothed |Hilbert| of the 18–32-h band-passed detrended trace
  A_c,i    noise-corrected envelope: A_c² = max(A² − P_n, 0), P_n = in-band power of the cell's noise surrogate (out-of-band
           residual with the in-band level interpolated from the flanks, × the slice's calibrated noise scale; the same
           noise model as the measurement ceilings), per epoch
  P_i(t)   relative envelope A_c / B (cancels multiplicative changes of light output, e.g. fresh luciferin at medium changes)
Proxy of an ensemble: median over cells of P_i(t) / median_pre(P_i); also the raw A/B and B / B_pre.
Comparison with the coupling multiplier ρ(t) of the four-ensemble fits (scn_coreshell4, v2, models tr and base):
correlation of log proxy and log ρ over the TTX and post-washout epochs (±24 h around treatment changes excluded),
best lag (proxy lagging ρ by 0–72 h).

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_coupling_proxy.py [--slices 1,2,3,4]
Output: data_paths.MPMF/circadian_data/coupling_proxy/{proxy.npz, summary.json, scn_coupling_proxy.{png,pdf}}
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import data_paths as dp
import scn_common as S
import scn_targets as TG
import scn_epoch_processing as EP
import scn_coreshell4 as C4

OUT = dp.ensure(os.path.join(S.OUT, "coupling_proxy"))
SLICES = (1, 2, 3, 4)
ENS = C4.ENS
LAGS = np.arange(0, 73, 2)
SEED = 21


def cell_signals(i):
    import scn_pipeline_validation as V
    g = TG.load(i); tg = C4.load_targets(i); d = S.process(i)
    sel = np.zeros(d["N"], bool); sel[g["cells"]] = True
    trend, A, noise, kick, Theta = V.ground_truth_inputs(d, sel, float(g["noise_scale"]),
                                                         np.random.default_rng(SEED + 100 * i))
    T = d["T"]; ttx, wash = int(g["ttx"]), int(g["wash"])
    Pn = np.empty_like(A)
    for a, b in EP.bounds(T, ttx, wash):
        _, Zn = EP.bandpass_hilbert(noise[a:b], S.BAND_H)
        Pn[a:b] = np.mean(np.abs(Zn) ** 2, axis=0)[None]
    idx = tg["idx"]
    A, Pn, trend = A[:, idx], Pn[:, idx], trend[:, idx]
    Ac = np.sqrt(np.maximum(A ** 2 - Pn, 0.0))
    return dict(g=g, tg=tg, T=T, ttx=ttx, wash=wash, A=A, Ac=Ac, B=trend)


def proxies(s):
    pre = slice(S.EDGE_START_H, s["ttx"] - S.TRANSIENT_H)
    rel = lambda X: X / np.maximum(np.median(X[pre], axis=0), 1e-12)[None]
    P = rel(s["Ac"] / np.maximum(s["B"], 1e-12)); Praw = rel(s["A"] / np.maximum(s["B"], 1e-12)); Bn = rel(s["B"])
    ens = s["tg"]["ens"]
    med = lambda X: np.array([np.median(X[:, ens == e], axis=1) for e in range(4)])
    return dict(P=med(P), Praw=med(Praw), B=med(Bn), P_all=np.median(P, axis=1), Praw_all=np.median(Praw, axis=1),
                B_all=np.median(Bn, axis=1))


def rho(i, model, T, ttx, wash):
    r = np.load(os.path.join(C4.OUT, f"scn{i}_{model}{C4.TAG}_fit.npy"), allow_pickle=True).item()
    return C4.rho_t(r["params"], np.arange(T, dtype=float), float(ttx), float(wash))


def compare(prox, rh, ttx, wash, T):
    t = np.arange(T); v1 = T - S.EDGE_END_H
    win = ((t >= ttx + 24) & (t < wash - 24)) | ((t >= wash + 24) & (t < v1))
    lp = np.log(np.maximum(prox, 1e-3)); lr = np.log(np.maximum(rh, 1e-4))
    best = (-2.0, 0)
    for lag in LAGS:                                   # proxy(t) vs ρ(t − lag): proxy lags the coupling
        m = win & (t - lag >= 0)
        c = np.corrcoef(lp[m], lr[t[m] - lag])[0, 1]
        if np.isfinite(c) and c > best[0]:
            best = (float(c), int(lag))
    c0 = float(np.corrcoef(lp[win], lr[win])[0, 1])
    return dict(r_lag0=c0, r_best=best[0], lag_best=best[1])


def main(slices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    t_ = time.time(); summ = {}; store = {}
    set_prl_style("pnas")
    fig, ax = plt.subplots(len(slices), 3, figsize=(PNAS_DOUBLE, 1.65 * len(slices)), squeeze=False, sharex="row",
                           gridspec_kw=dict(hspace=0.45, wspace=0.3, left=0.08, right=0.985, top=0.95, bottom=0.07))
    col = {0: "#08519c", 1: "#e6550d", 2: "#6baed6", 3: "#fdae6b"}
    for k, i in enumerate(slices):
        s = cell_signals(i); pr = proxies(s); T, ttx, wash = s["T"], s["ttx"], s["wash"]
        rh = {m: rho(i, m, T, ttx, wash) for m in ("tr", "base")}
        cmp_ = {m: {"all": compare(pr["P_all"], rh[m], ttx, wash, T),
                    **{ENS[e]: compare(pr["P"][e], rh[m], ttx, wash, T) for e in range(4)}} for m in rh}
        cmp_raw = {m: compare(pr["Praw_all"], rh[m], ttx, wash, T) for m in rh}
        cmp_B = {m: compare(pr["B_all"], rh[m], ttx, wash, T) for m in rh}
        mid_ttx = slice(ttx + 48, wash - 24)
        summ[str(i)] = dict(compare=cmp_, compare_raw=cmp_raw, compare_baseline=cmp_B,
                            P_ttx_median=[float(np.median(pr["P"][e][mid_ttx])) for e in range(4)],
                            P_post_median=[float(np.median(pr["P"][e][wash + 48:T - S.EDGE_END_H])) for e in range(4)])
        store[i] = dict(pr, rho_tr=rh["tr"], rho_base=rh["base"], ttx=ttx, wash=wash, T=T)
        print(f"SCN{i}: relative envelope (noise-corrected) under TTX core/shell A/B "
              + "/".join(f"{v:.2f}" for v in summ[str(i)]["P_ttx_median"]) + " | post "
              + "/".join(f"{v:.2f}" for v in summ[str(i)]["P_post_median"]) + " | corr(log P, log ρ): "
              + " ; ".join(f"{m}: lag0 {cmp_[m]['all']['r_lag0']:.2f}, best {cmp_[m]['all']['r_best']:.2f} at "
                           f"{cmp_[m]['all']['lag_best']} h" for m in rh)
              + f" | raw A/B best r (tr) {cmp_raw['tr']['r_best']:.2f}, baseline best r (tr) {cmp_B['tr']['r_best']:.2f}",
              flush=True)
        td = np.arange(T) / 24
        for c_, (key, lab, logy) in enumerate((("P", "relative envelope A/B (noise-corr.)", True),
                                               ("Praw", "relative envelope A/B (raw)", True),
                                               ("B", "baseline B / B$_{pre}$", True))):
            a = ax[k, c_]; a.axvspan(ttx / 24, wash / 24, color="0.92", lw=0)
            for e in range(4):
                a.plot(td, pr[key][e], color=col[e], lw=0.8, label=ENS[e])
            if c_ < 2:
                a.plot(td, rh["tr"], color="k", lw=1.0, label="fitted ρ(t), tr")
                a.plot(td, rh["base"], color="k", lw=0.8, ls="--", label="fitted ρ(t), base")
            if logy:
                a.set_yscale("log"); a.set_ylim(1e-3 if c_ < 2 else 0.1, 12)
            a.set_xlim(1, (T - S.EDGE_END_H) / 24)
            if k == 0:
                a.set_title(lab, fontsize=6.5)
            if k == len(slices) - 1:
                a.set_xlabel("time (days)")
            if c_ == 0:
                a.set_ylabel(f"SCN{i}", fontweight="bold")
        if k == 0:
            ax[0, 0].legend(frameon=False, fontsize=4.6, ncol=2, loc="lower left")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"scn_coupling_proxy.{ext}"), dpi=250)
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    np.save(os.path.join(OUT, "proxy.npy"), store, allow_pickle=True)
    print(f"[done] {time.time() - t_:.0f} s")


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    main(arg("--slices", list(SLICES), lambda s_: [int(v) for v in s_.split(",")]))
