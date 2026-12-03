r"""
Are the wrw dephasing factors frequency widths?  Microscopic test against the measured TTX frequencies (SCN1–3)
===============================================================================================================

If wrw's effective widths s_e Δ_e (SCN_REVIEW §37) are the cells' intrinsic frequency widths, a microscopic network
with those widths, the fitted coupling (including any residual coupling under TTX, i.e. frequency pulling) and the real
cell counts, observed through peak times with the measured per-ensemble timing noise, must reproduce what the data show
for the measured TTX frequencies (§38), per ensemble and lobe:
  hIQR  half-IQR of the full-window frequencies f̂ = 24 n / (t_last − t_first) (c/d) — the robust measured spread that
        the naive mixture widths are fitted to;
  sd_x  √ cross-half covariance of f̂ (halves share no peak → error-free stable spread; signed);
  σ_m, σ_D  interval moments (check that the simulated timing noise matches).
Simulator: scn_coupling_inference.simulate_cells (Heun, adaptive dt; Lorentzian frequencies from the ensemble mixtures
with widths × s_e; initial phases from the OA initial state; onset transient as Cauchy phase drifts), peak-timing noise
σ_m per ensemble = the data's TTX value (§38). Control: model wrn (s_e = 1, the measured widths). Statistics exactly as
scn_dephasing_check on [t_ttx + 24 h, t_wash).

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_wrw_micro_check.py [--real 20]
Output: data_paths.MPMF/circadian_data/coreshell4/dephasing_check/wrw_micro_check.json
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
if "--v3" not in sys.argv:
    sys.argv.append("--v3")                    # scn_coreshell4 reads the target version at import
import numpy as np
import scn_targets as TG
import scn_coreshell4 as C4
import scn_coupling_inference as CI
import scn_frequency_inference_tests as FI
import scn_dephasing_check as DCK

OUT = DCK.OUT
SLICES = (1, 2, 3)
MODELS = ("wrn", "wrw")
GROUPS = DCK.GROUPS
STATS = ("hiqr", "sdx", "sigma_m", "sigma_D")


def stats(peaks, ens, ttx, wash):
    """Per group: measured-frequency spread (hIQR), error-free stable spread (sd_x), σ_m, σ_D in [ttx + 24, wash)."""
    a0 = ttx + 24; mid = 0.5 * (a0 + wash)
    full = [DCK.cell_stats(tp, a0, wash) for tp in peaks]
    h1 = [DCK.cell_stats(tp, a0, mid)[1][0] for tp in peaks]; h2 = [DCK.cell_stats(tp, mid, wash)[1][0] for tp in peaks]
    M = np.array([m for m, _ in full]); F = np.array([q[0] for _, q in full], float)
    F1, F2 = np.array(h1, float), np.array(h2, float)
    out = {}
    for gname, es in GROUPS.items():
        sel = np.isin(ens, es); mo = DCK.moments(M[sel])
        f = F[sel][np.isfinite(F[sel])]
        q25, q75 = np.percentile(f, [25, 75]) if f.size > 4 else (np.nan, np.nan)
        sp = DCK.spreads(F1[sel], F2[sel], np.zeros(sel.sum()), np.zeros(sel.sum()))
        out[gname] = dict(hiqr=float(0.5 * (q75 - q25)), sdx=sp["sdx"], sigma_m=mo["sigma_m"], sigma_D=mo["sigma_D"])
    return out


def main(n_real):
    res = {}
    for i in SLICES:
        t_ = time.time()
        g = TG.load(i); tg = C4.load_targets(i); ttx, wash = int(g["ttx"]), int(g["wash"])
        tps = FI.peak_times(i, g)
        dat = stats([tps[c] for c in tg["idx"]], tg["ens"], ttx, wash)
        sig_e = np.array([dat[k]["sigma_m"] for k in ("cA", "sA", "cB", "sB")])
        sigma = np.repeat(sig_e[None], 3, axis=0)                                # same σ_m in all epochs (TTX used)
        r = dict(data=dat, sigma_m_used=sig_e.tolist())
        for name in MODELS:
            p = np.load(os.path.join(C4.OUT, f"scn{i}_{name}{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]
            sims = []
            for k in range(n_real):
                sim = CI.simulate_cells(i, p, sigma, 1000 * i + 37 * k)
                sims.append(stats([np.concatenate(pc) for pc in sim["peaks"]], sim["ens"], ttx, wash))
            r[name] = {gn: {s: [float(q[gn][s]) for q in sims] for s in STATS} for gn in GROUPS}
        res[i] = r
        report(i, r); print(f"   ({time.time() - t_:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(OUT, "wrw_micro_check.json"), "w"), indent=1)


def report(i, r):
    print(f"\n=== SCN{i}: data | wrn sim median [5–95 %] (data percentile) | wrw sim …   σ_m used (h): "
          + "/".join(f"{v:.2f}" for v in r["sigma_m_used"]))
    for s, lab in (("hiqr", "measured spread hIQR (c/d)"), ("sdx", "stable spread sd_x (c/d)"),
                   ("sigma_m", "σ_m (h)"), ("sigma_D", "σ_D (h)")):
        print(f"  {lab}")
        for gn in GROUPS:
            d = r["data"][gn][s]; row = f"    {gn:6s} {d:7.3f} |"
            for name in MODELS:
                v = np.array(r[name][gn][s], float); v = v[np.isfinite(v)]
                row += f" {name} {np.median(v):6.3f} [{np.percentile(v, 5):6.3f},{np.percentile(v, 95):6.3f}] " \
                       f"({100 * np.mean(v < d):3.0f}%) |"
            print(row)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--real") + 1]) if "--real" in sys.argv else 20)
