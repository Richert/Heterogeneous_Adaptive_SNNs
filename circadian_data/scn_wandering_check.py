r"""
Slow frequency wandering under TTX? Curvature of each cell's peak-time trajectory (SCN1–3)
=========================================================================================

§39: the excess TTX dephasing of wrw (s_e > 1) is neither a static frequency spread nor cycle-to-cycle phase diffusion.
Candidate: SLOW frequency wandering (correlation time ≳ 1 day). It averages out of the window-mean frequency and is
invisible to the lag-1/2 interval moments, but BENDS each cell's phase trajectory. Per cell in [t_ttx + 24 h, t_wash):
cycle index k (gaps counted against the cell's median interval, ≥ N_MIN = 4 peaks, --nmin), least-squares fits
t_k = a + T k (+ c k²). Per ensemble / lobe:
  σ_q    noise level from the quadratic-fit residuals, √(Σ ss_quad / Σ (n − 3)) (h) — used for the null below (the
         interval-moment σ_m of §38 over-predicts the residual scatter by 2–15×: the peak-timing errors are not iid)
  q      share of the linear-fit residual sum of squares removed by the quadratic term (curvature; scale-free)
  c̄      mean curvature (h/cycle²): a COMMON drift (all cells slow down together) — does not dephase
  sd_c   across-cell SD of the curvature — HETEROGENEOUS bending, which dephases
NULL: the same statistics on microscopic realisations with STATIC frequencies (scn_coupling_inference.simulate_cells,
model wrn, s_e = 1) and iid timing noise σ_q per ensemble → percentile of the data. Excess heterogeneous curvature
Δvar_c = sd_c² − median null sd_c² → phase variance at the window ends (2π/T)² Δvar_c d_end² (d_end: end deviation of
k² from its linear fit over the median number of cycles) → implied coherence factor exp(−·/2), to compare with the
excess dephasing that wrw needs.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_wandering_check.py [--real 20]
Output: data_paths.MPMF/circadian_data/coreshell4/dephasing_check/wandering_check.json
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
if "--v3" not in sys.argv:
    sys.argv.append("--v3")
import numpy as np
import scn_targets as TG
import scn_coreshell4 as C4
import scn_coupling_inference as CI
import scn_frequency_inference_tests as FI
import scn_dephasing_check as DCK

OUT = DCK.OUT
SLICES = (1, 2, 3)
GROUPS = DCK.GROUPS
GAP = DCK.GAP
N_MIN = int(sys.argv[sys.argv.index("--nmin") + 1]) if "--nmin" in sys.argv else 4   # ≥ 4 peaks (quadratic: ≥ 1 dof)
KEYS = ("q", "cbar", "sdc")


def cell_fit(tp, a, b):
    """(ss_lin, ss_quad, n, c, T) of one cell's peaks in [a, b), or None."""
    t = np.sort(tp[(tp >= a) & (tp < b)])
    if t.size < N_MIN:
        return None
    med = np.median(np.diff(t))
    if not np.isfinite(med) or med <= 0:
        return None
    k = np.round((t - t[0]) / med).astype(int)
    keep = np.r_[True, np.diff(k) > 0]                       # two peaks in one cycle: keep the first
    t, k = t[keep], k[keep]
    if t.size < N_MIN or np.any(np.diff(t)[np.diff(k) == 1] > GAP * med):
        return None
    k = k - k.mean()
    A = np.c_[np.ones(k.size), k]; c1, *_ = np.linalg.lstsq(A, t, rcond=None)
    A2 = np.c_[A, k ** 2]; c2, *_ = np.linalg.lstsq(A2, t, rcond=None)
    return np.array([np.sum((t - A @ c1) ** 2), np.sum((t - A2 @ c2) ** 2), k.size, c2[2], c1[1]])


def fits(peaks, ttx, wash):
    return [cell_fit(tp, ttx + 24, wash) for tp in peaks]


def group_stats(F, ens):
    out = {}
    for gname, es in GROUPS.items():
        R = np.array([F[c] for c in np.where(np.isin(ens, es))[0] if F[c] is not None])
        if R.shape[0] < 5:
            out[gname] = dict(q=np.nan, cbar=np.nan, sdc=np.nan, sigma_q=np.nan, n_cells=int(R.shape[0]),
                              n_cyc=np.nan, T=np.nan); continue
        c = R[:, 3]; lo, hi = np.percentile(c, [5, 95]); cw = np.clip(c, lo, hi)          # winsorised curvatures
        out[gname] = dict(q=float(1 - R[:, 1].sum() / R[:, 0].sum()), cbar=float(np.mean(cw)),
                          sdc=float(np.std(cw, ddof=1)), sigma_q=float(np.sqrt(R[:, 1].sum() / (R[:, 2] - 3).sum())),
                          n_cells=int(R.shape[0]), n_cyc=float(np.median(R[:, 2])), T=float(np.median(R[:, 4])))
    return out


def d_end(n):
    """Deviation of k² from its least-squares line at the window end, k = 0 … n−1 (cycles², centred k)."""
    k = np.arange(int(round(n))) - (int(round(n)) - 1) / 2
    A = np.c_[np.ones(k.size), k]; c, *_ = np.linalg.lstsq(A, k ** 2, rcond=None)
    return float((k ** 2 - A @ c)[-1])


def main(n_real):
    res = {}
    for i in SLICES:
        t_ = time.time()
        g = TG.load(i); tg = C4.load_targets(i); ttx, wash = int(g["ttx"]), int(g["wash"])
        tps = FI.peak_times(i, g)
        dat = group_stats(fits([tps[c] for c in tg["idx"]], ttx, wash), tg["ens"])
        sig_q = np.array([dat[k]["sigma_q"] for k in ("cA", "sA", "cB", "sB")])
        p = np.load(os.path.join(C4.OUT, f"scn{i}_wrn{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]
        null = []
        for k in range(n_real):
            sim = CI.simulate_cells(i, p, np.repeat(sig_q[None], 3, axis=0), 7000 * i + 29 * k)
            null.append(group_stats(fits([np.concatenate(pc) for pc in sim["peaks"]], ttx, wash), sim["ens"]))
        r = dict(data=dat, sigma_q=sig_q.tolist(),
                 null={gn: {s: [float(q[gn][s]) for q in null] for s in KEYS} for gn in GROUPS})
        for gn in GROUPS:
            d = r["data"][gn]; v = np.array(r["null"][gn]["sdc"], float); v = v[np.isfinite(v)]
            dv = d["sdc"] ** 2 - np.median(v) ** 2 if v.size and np.isfinite(d["sdc"]) else np.nan
            ph2 = (2 * np.pi / d["T"]) ** 2 * max(dv, 0) * d_end(d["n_cyc"]) ** 2 if np.isfinite(dv) else np.nan
            d.update(dvar_c=float(dv), R_factor=float(np.exp(-ph2 / 2)) if np.isfinite(ph2) else np.nan)
        res[i] = r; report(i, r); print(f"   ({time.time() - t_:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(OUT, "wandering_check.json"), "w"), indent=1)


def report(i, r):
    print(f"\n=== SCN{i}: data [null median, 5–95 %] (percentile in the static-frequency null); σ_q (h) "
          + "/".join(f"{v:.2f}" for v in r["sigma_q"]))
    print(f"  {'':6s} {'cells':>5s} {'cyc':>4s} | {'quadratic share q':>29s} | {'mean curvature (h/cyc²)':>29s} | "
          f"{'curvature SD (h/cyc²)':>29s} | {'R factor':>8s}")
    for gn in GROUPS:
        d = r["data"][gn]; row = f"  {gn:6s} {d['n_cells']:5d} {d['n_cyc']:4.0f} |"
        for s in KEYS:
            v = np.array(r["null"][gn][s], float); v = v[np.isfinite(v)]
            if v.size == 0 or not np.isfinite(d[s]):
                row += f" {'n/a':>29s} |"; continue
            row += f" {d[s]:+7.3f} [{np.median(v):+6.3f}, {np.percentile(v, 5):+6.3f}…{np.percentile(v, 95):+6.3f}] {100 * np.mean(v < d[s]):3.0f}% |"
        print(row + f" {d['R_factor']:8.2f}")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--real") + 1]) if "--real" in sys.argv else 20)
