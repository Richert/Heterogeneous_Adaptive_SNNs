r"""
What is the excess TTX dephasing of model wrw (SCN_REVIEW §37)?  Per ensemble and per lobe, SCN1–3
=================================================================================================

wrw needs dephasing factors s_e > 1 (whole lobe A in SCN1, lobe B in SCN2): the ensembles lose coherence under TTX
faster than their measured (error-inflated) frequency spread allows. Three candidate explanations, three signatures,
all from the epoch-wise TTX peak times of the target cells (scn_frequency_inference_tests.peak_times), window
[t_ttx + 24 h, t_wash), split into halves H1, H2:

(a) PHASE DIFFUSION (accumulating jitter). Interval moments (§13 T1): E1 = ⟨(P_k − P_{k+1})²⟩ = 2σ_D² + 6σ_m²,
    E2 = ⟨(P_k − P_{k+2})²⟩ = 2σ_D² + 4σ_m²; D_θ = 2π² σ_D² / T³ (rad²/h) decays a mean field like an extra Lorentzian
    width Δ_D = D_θ · 24/2π (c/d). Signature: σ_D > 0 where s_e > 1, with Δ_D ≈ (s_e − 1) Δ_e.
(b) FREQUENCY PULLING by incomplete block (the user's point): residual coupling pulls the frequencies together while
    the ensemble is still coherent, so the measured spread UNDERESTIMATES the intrinsic one and s_e > 1 would be a
    true width. Per cell f̂_h = 24 n / (t_last − t_first) (c/d) in each half; error variance
    Var(f̂) = f̂² (2σ_m² + n σ_D²)/(t_last − t_first)²; the halves share no peak, so their errors are independent and
    Cov(f̂_1, f̂_2) is the error-free covariance of the cells' frequencies. Error-corrected spreads
    sd_h = √(Var(f̂_h) − ⟨SE_h²⟩), sd_× = √Cov. Signature: sd_2 > sd_1 (spread grows as coherence and with it the pull
    decays), most where s_e > 1; the late spread sd_2 approaches s_e × the measured spread.
(c) MEASUREMENT NOISE beyond the ceiling: σ_m (non-accumulating peak-timing error) larger, or growing from H1 to H2,
    in the excess lobe (the ceiling c(t) should already include it).
Frequencies are winsorised at ±WINS c/d around the ensemble median (cycle-slip outliers). CIs: B bootstrap resamples
of the cells. Reference: the wrw factors s_e and the measured (naive mixture) widths Δ_e of scn_coreshell4.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_dephasing_check.py [--boot 500]
Output: data_paths.MPMF/circadian_data/coreshell4/dephasing_check/dephasing_check.json
"""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
if "--v3" not in sys.argv:
    sys.argv.append("--v3")                    # scn_coreshell4 reads the target version at import
import numpy as np
import data_paths as dp
import scn_targets as TG
import scn_coreshell4 as C4
import scn_frequency_inference_tests as FI

OUT = dp.ensure(os.path.join(C4.OUT, "dephasing_check"))
SLICES = (1, 2, 3)
GAP = FI.GAP
WINS = 0.1
GROUPS = dict(cA=(0,), sA=(1,), cB=(2,), sB=(3,), lobeA=(0, 1), lobeB=(2, 3))
SKEYS = dict(cA="s_cA", sA="s_sA", cB="s_cB", sB="s_sB")


def cell_stats(tp, a, b):
    """Per cell: interval-moment contributions (sum d1, n1, sum d2, n2, sum P, nP) and (f̂, n cycles, span) in [a, b)."""
    t = tp[(tp >= a) & (tp < b)]
    if t.size < 2:
        return np.zeros(6), (np.nan, 0, np.nan)
    P = np.diff(t); med = np.median(P); ok = P < GAP * med
    d1 = [(P[k] - P[k + 1]) ** 2 for k in range(P.size - 1) if ok[k] and ok[k + 1]]
    d2 = [(P[k] - P[k + 2]) ** 2 for k in range(P.size - 2) if ok[k] and ok[k + 1] and ok[k + 2]]
    mom = np.array([sum(d1), len(d1), sum(d2), len(d2), P[ok].sum(), ok.sum()], float)
    n = int(np.round((t[-1] - t[0]) / med))
    return mom, ((24.0 * n / (t[-1] - t[0])) if n > 0 else np.nan, n, t[-1] - t[0])


def moments(M):
    """σ_m, σ_D (h), T (h), D_θ (rad²/h) and Δ_D (c/d) from summed per-cell contributions M (cells, 6)."""
    s = M.sum(0)
    if s[1] < 5 or s[3] < 5:
        return dict(sigma_m=np.nan, sigma_D=np.nan, T=np.nan, D=np.nan, width_D=np.nan, sm2=np.nan, sD2=np.nan)
    E1, E2, T = s[0] / s[1], s[2] / s[3], s[4] / s[5]
    sm2 = (E1 - E2) / 2; sD2 = (E2 - 4 * sm2) / 2; D = 2 * np.pi ** 2 * max(sD2, 0) / T ** 3
    return dict(sigma_m=float(np.sqrt(max(sm2, 0))), sigma_D=float(np.sqrt(max(sD2, 0))), T=float(T), D=float(D),
                width_D=float(D * 24 / (2 * np.pi)), sm2=float(sm2), sD2=float(sD2))


def spreads(F1, F2, V1, V2):
    """Error-corrected SDs of the half-window frequencies and the cross-half (error-free) SD, mean shift (c/d)."""
    ok = np.isfinite(F1) & np.isfinite(F2)
    if ok.sum() < 6:
        return dict(sd1=np.nan, sd2=np.nan, sdx=np.nan, cov=np.nan, dvar=np.nan, shift=np.nan, r=np.nan, n=int(ok.sum()))
    f1, f2 = F1[ok], F2[ok]
    f1 = np.clip(f1, np.median(f1) - WINS, np.median(f1) + WINS); f2 = np.clip(f2, np.median(f2) - WINS, np.median(f2) + WINS)
    r1, r2 = np.var(f1, ddof=1), np.var(f2, ddof=1)
    v1, v2 = r1 - np.mean(V1[ok]), r2 - np.mean(V2[ok])
    cx = np.cov(f1, f2)[0, 1]
    sq = lambda v: float(np.sign(v) * np.sqrt(abs(v)))                 # signed sqrt (negative = error-dominated)
    # dvar: raw variance change H1 → H2 (equal half-windows: the error variance cancels if σ_m is stationary)
    return dict(sd1=sq(v1), sd2=sq(v2), sdx=sq(cx), cov=float(cx), dvar=float(r2 - r1), shift=float(np.mean(f2 - f1)),
                r=float(np.corrcoef(f1, f2)[0, 1]), n=int(ok.sum()))


def analyse(i, B, rng):
    g = TG.load(i); tg = C4.load_targets(i); tps = FI.peak_times(i, g)
    ttx, wash = int(g["ttx"]), int(g["wash"]); a0 = ttx + 24; mid = 0.5 * (a0 + wash)
    idx, ens = tg["idx"], tg["ens"]
    full = [cell_stats(tps[c], a0, wash) for c in idx]
    h1 = [cell_stats(tps[c], a0, mid) for c in idx]; h2 = [cell_stats(tps[c], mid, wash) for c in idx]
    Mf, M1, M2 = (np.array([m for m, _ in z]) for z in (full, h1, h2))
    fr = lambda z: np.array([q for _, q in z], float)                   # (cells, 3): f̂, n, span
    Q1, Q2, Qf = fr(h1), fr(h2), fr(full)
    fit = np.load(os.path.join(C4.OUT, f"scn{i}_wrw{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]
    mix = C4.mixtures(i, tg)
    res = {}
    for gname, es in GROUPS.items():
        cells = np.where(np.isin(ens, es))[0]

        def stats(sel):
            mo = moments(Mf[sel]); m1 = moments(M1[sel]); m2 = moments(M2[sel])
            sm2, sD2 = max(mo["sm2"], 0) if np.isfinite(mo["sm2"]) else 0, max(mo["sD2"], 0) if np.isfinite(mo["sD2"]) else 0
            var = lambda Q: Q[sel, 0] ** 2 * (2 * sm2 + Q[sel, 1] * sD2) / Q[sel, 2] ** 2
            sp = spreads(Q1[sel, 0], Q2[sel, 0], var(Q1), var(Q2))
            ff = Qf[sel, 0][np.isfinite(Qf[sel, 0])]
            ff = np.clip(ff, np.median(ff) - WINS, np.median(ff) + WINS)
            vf = np.var(ff, ddof=1); vfc = vf - np.nanmean(var(Qf))
            return dict(sigma_m=mo["sigma_m"], sigma_D=mo["sigma_D"], width_D=mo["width_D"],
                        sigma_m_h1=m1["sigma_m"], sigma_m_h2=m2["sigma_m"], sigma_D_h1=m1["sigma_D"],
                        sigma_D_h2=m2["sigma_D"], sd_full_raw=float(np.sqrt(vf)),
                        sd_full_corr=float(np.sign(vfc) * np.sqrt(abs(vfc))), **sp)
        est = stats(cells)
        boots = [stats(rng.choice(cells, cells.size)) for _ in range(B)]
        ci = {k: [float(np.nanpercentile([b[k] for b in boots], 5)), float(np.nanpercentile([b[k] for b in boots], 95))]
              for k in ("sigma_m", "sigma_D", "width_D", "sd1", "sd2", "sdx", "shift", "sd_full_corr", "cov", "dvar")}
        BOOT[(i, gname)] = {k: np.array([b[k] for b in boots]) for k in ("cov", "dvar", "sigma_m", "shift")}
        ref = {}
        if gname in SKEYS:
            e = es[0]; m = mix["ens"] == e; w = mix["w"][m] / mix["w"][m].sum()
            ref = dict(s=float(fit[SKEYS[gname]]), width=float(np.sum(w * mix["De"][m]) * CPD),
                       excess_width=float((fit[SKEYS[gname]] - 1) * np.sum(w * mix["De"][m]) * CPD))
        res[gname] = dict(n=int(cells.size), est=est, ci90=ci, ref=ref)
    return res


CPD = 24 / (2 * np.pi)
BOOT = {}


def lobe_contrast(i, res):
    """Lobe A − lobe B: error-free static variance (cross-half covariance), raw variance change H1 → H2, σ_m, mean
    frequency shift; 90 % CI and the bootstrap fraction ≤ 0 (independent resamples of the two lobes)."""
    out = {}
    for k in ("cov", "dvar", "sigma_m", "shift"):
        d = BOOT[(i, "lobeA")][k] - BOOT[(i, "lobeB")][k]
        est = res["lobeA"]["est"][k] - res["lobeB"]["est"][k]
        out[k] = dict(est=float(est), ci90=[float(np.nanpercentile(d, 5)), float(np.nanpercentile(d, 95))],
                      p_le0=float(np.nanmean(d <= 0)))
    print("  lobe A − lobe B: " + " | ".join(
        f"{k} {v['est']:+.4g} [{v['ci90'][0]:+.3g},{v['ci90'][1]:+.3g}] P(≤0) {v['p_le0']:.2f}" for k, v in out.items()))
    print("  per lobe: cov (c/d)² A {:.2e} B {:.2e} | dvar A {:+.2e} [{:+.1e},{:+.1e}] B {:+.2e} [{:+.1e},{:+.1e}]".format(
        res["lobeA"]["est"]["cov"], res["lobeB"]["est"]["cov"], res["lobeA"]["est"]["dvar"], *res["lobeA"]["ci90"]["dvar"],
        res["lobeB"]["est"]["dvar"], *res["lobeB"]["ci90"]["dvar"]))
    return out


def report(i, res):
    print(f"\n=== SCN{i}  (TTX window from t_ttx + 24 h; halves H1/H2; 90 % bootstrap CIs)")
    print(f"{'':7s}{'n':>4s}{'s_e':>6s}{'excess Δ':>9s} | {'σ_m (h)':>14s}{'σ_m H1/H2':>11s}{'σ_D (h)':>16s}"
          f"{'Δ_D (c/d)':>18s} | {'sd H1':>16s}{'sd H2':>16s}{'sd cross':>16s}{'r(H1,H2)':>9s}{'shift':>8s}")
    for gname, r in res.items():
        e, c, ref = r["est"], r["ci90"], r["ref"]
        f = lambda k, p=3: f"{e[k]:.{p}f} [{c[k][0]:.{p}f},{c[k][1]:.{p}f}]"
        print(f"{gname:7s}{r['n']:4d}" + (f"{ref['s']:6.2f}{ref['excess_width']:+9.3f}" if ref else f"{'':6s}{'':9s}") +
              f" | {f('sigma_m', 2):>14s}{e['sigma_m_h1']:5.2f}/{e['sigma_m_h2']:<5.2f}{f('sigma_D', 2):>16s}{f('width_D', 4):>18s} | "
              f"{f('sd1'):>16s}{f('sd2'):>16s}{f('sdx'):>16s}{e['r']:9.2f}{e['shift']:+8.3f}")


if __name__ == "__main__":
    B = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 500
    rng = np.random.default_rng(7); out = {}
    for i in SLICES:
        out[i] = analyse(i, B, rng); report(i, out[i]); out[i]["lobe_contrast"] = lobe_contrast(i, out[i])
    json.dump(out, open(os.path.join(OUT, "dephasing_check.json"), "w"), indent=1)
