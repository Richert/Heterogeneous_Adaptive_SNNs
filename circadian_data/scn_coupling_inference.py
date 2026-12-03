r"""
Non-parametric inference of the coupling time course from single-cell peak times (SCN_REVIEW §34, way forward (i).2)
====================================================================================================================

Instead of fitting a parametric coupling course ρ(t) to the coherence R(t) (scn_coreshell4), the coupling is estimated
directly from how each cell's cycle length responds to the measured mean fields. Phase model of the four-ensemble fits:

    dθ_i/dt = ω_i + Im[ Σ_s K_{r(i) s}(t) e^{−iα} S_s(t) e^{−iθ_i} ],
    core receivers:  S_core = ½ (Z_core,A + Z_core,B),  S_shell = Z_shell,own lobe      (K_cc, K_sc = ε K_cs)
    shell receivers: S_core = Z_core,own lobe,          S_shell = Z_shell,own lobe      (K_cs, K_ss)

Averaged over one inter-peak interval k of cell i (peaks t_k < t_{k+1} of the SAME epoch, 16–34 h apart):

    y_ik = 2π / (t_{k+1} − t_k) − ω_i  =  c_b + Σ_s K_{r s}(b) X_ik^s + noise,   X_ik^s = ⟨Im(S_s e^{−iθ_i})⟩_interval

(α ≈ 0 in all fits, so the cos α term is used). θ_i is the cell's own peak-interpolated phase; the mean fields are
leave-one-out ensemble means of the non-crossing peak phases (scn_epoch_processing cross=False); ω_i = the cell's TTX
frequency (scn_coreshell4 targets). One regression per time bin b (pre-TTX; TTX days 1, 2, 3–4, 5+; post-washout day 1,
2, 3–4, 5+) and receiver group, with an intercept c_b (absorbs any common offset between ω_i and the coupled frequency,
e.g. a TTX effect on the intrinsic period). Uncertainty: bootstrap over cells.
Peak-timing noise enters both y (through t_k, t_{k+1}) and X (through the interpolated θ_i), so OLS is biased; the IV
estimate instruments X_ik with X_i,k−2 (peaks t_{k−2}, t_{k−1}: noise independent of y_ik; relative phases persist over
cycles). Validation ('synth'): microscopic simulation of a fitted model (finite N, real cell counts, frequencies from
the mixtures, as scn_finite_n_band) with known K(t), peak times = 2πk crossings + Gaussian timing noise of the size
measured in the data (σ² = −lag-1 autocovariance of the interval lengths, per epoch), then the same estimator.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_coupling_inference.py synth data figure [--slices 1,2,3,4]
        [--truth tr] [--boot 200] [--offset 0.75]      # offset: SD (h) of static per-cell peak offsets in 'synth'
Reported per bin and receiver group: K of the core source, of the shell source and their sum Σ (robust when the core
and shell mean fields are nearly collinear, e.g. right after the washout collapse).
'calib': the estimator SATURATES for strong coupling (tightly locked cells carry little frequency-driven phase
variation), so a data estimate maps to two candidate coupling strengths. Calibration curve per slice: all couplings of
the fitted model scaled by x ∈ SCALES (N_SEEDS simulations each), the same estimator on the pooled post-washout
intervals (≥ washout + 48 h), plus two branch-deciding observables computed identically for data and simulations:
post-washout peak-time IQR and slice R → calib.npy, calibration.{png,pdf}.
    python scn_coupling_inference.py calib --slices 1,2,3,4 [--truth tr] [--offset 0.75]
'degree': the post-washout coupling estimate for core cells split by Abel's MIC degree (unconnected vs connected).
'spatial': does each cell's within-ensemble phase (coupled state) follow its TTX frequency or its position along the
core→shell axis? → degree_split.npy, spatial_check.json.
    python scn_coupling_inference.py degree spatial --slices 1,2,3,4
Output: data_paths.MPMF/circadian_data/coupling_inference/{results.npy, summary.json, coupling_inference.{png,pdf}}
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import data_paths as dp
import scn_common as S
import scn_epoch_processing as EP
import scn_coreshell4 as C4
import scn_washout_reset as W

OUT = dp.ensure(os.path.join(S.OUT, "coupling_inference"))
T_MIN, T_MAX = 16.0, 34.0               # valid single-cycle interval (h)
MIN_HOURS = 10                          # hours with a defined drive per interval
DT_SIM = 0.25
SEED = 17
PAIRS = {"core": ("K_cc", "K_sc"), "shell": ("K_cs", "K_ss")}     # (core source, shell source) per receiver group


def bins(ttx, wash):
    """(name, start, stop) of the time bins (h)."""
    d = 24.0
    return [("pre", -np.inf, ttx), ("TTX d1", ttx, ttx + d), ("TTX d2", ttx + d, ttx + 2 * d),
            ("TTX d3-4", ttx + 2 * d, ttx + 4 * d), ("TTX d5+", ttx + 4 * d, wash),
            ("post d1", wash, wash + d), ("post d2", wash + d, wash + 2 * d), ("post d3-4", wash + 2 * d, wash + 4 * d),
            ("post d5+", wash + 4 * d, np.inf)]


# ─── inputs ──────────────────────────────────────────────────────────────────────────────────────
def data_inputs(i):
    """Per-cell peak lists per epoch, ensemble labels and TTX frequencies (rad/h) of the four-ensemble cells."""
    g, x, pk = W.epoch_peaks(i)
    tg = C4.load_targets(i)
    peaks = [[pk[e][c] for e in range(3)] for c in tg["idx"]]
    return dict(peaks=peaks, ens=np.asarray(tg["ens"]), om=2 * np.pi * np.asarray(tg["f"]) / 24,
                T=int(x.shape[0]), ttx=int(g["ttx"]), wash=int(g["wash"]))


def timing_noise(peaks, ttx, wash):
    """Peak-timing error σ (h) per epoch from the interval lengths: σ² = −cov(T_k, T_k+1) (non-accumulating error)."""
    out = []
    for e in range(3):
        a, b = [], []
        for pc in peaks:
            tp = np.asarray(pc[e]); dt = np.diff(tp); dt = dt[(dt > T_MIN) & (dt < T_MAX)]
            if dt.size >= 3:
                d0 = dt - dt.mean(); a += list(d0[:-1]); b += list(d0[1:])
        cv = -np.mean(np.array(a) * np.array(b)) if len(a) >= 30 else np.nan
        out.append(float(np.sqrt(max(cv, 0.0))) if np.isfinite(cv) else np.nan)
    if not np.isfinite(out[0]):                                    # too few pre-TTX cycles: use the post-washout value
        out[0] = out[2]
    return out                                                     # [pre, TTX, post]


def phases(inp):
    bnds = EP.bounds(inp["T"], inp["ttx"], inp["wash"])
    return np.array([EP.epoch_peak_phase([np.asarray(p) for p in pc], inp["T"], bnds, 1.0) for pc in inp["peaks"]]).T


# ─── estimator ───────────────────────────────────────────────────────────────────────────────────
def intervals(inp, PH=None):
    """Rows (cell, receiver group, bin index, y, X_core, X_shell, interval index within the cell's epoch)."""
    T, ttx, wash = inp["T"], inp["ttx"], inp["wash"]; ens = inp["ens"]; om = inp["om"]
    PH = phases(inp) if PH is None else PH
    E = np.exp(1j * PH); ok = np.isfinite(PH); E[~ok] = 0
    sums = np.array([E[:, ens == e].sum(1) for e in range(4)]); cnts = np.array([ok[:, ens == e].sum(1) for e in range(4)])
    B = bins(ttx, wash); rows = []
    for c in range(ens.size):
        e = ens[c]; L = e // 2; core = e % 2 == 0
        Zloo = []
        for f in range(4):                                             # leave-one-out ensemble fields
            s_, n_ = sums[f].copy(), cnts[f].astype(float).copy()
            if f == e:
                s_ = s_ - E[:, c]; n_ = n_ - ok[:, c]
            Zloo.append(np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan))
        Sc = 0.5 * (Zloo[0] + Zloo[2]) if core else Zloo[2 * L]
        Ss = Zloo[2 * L + 1]
        for ep in range(3):
            tp = np.asarray(inp["peaks"][c][ep])
            for k in range(tp.size - 1):
                a, b = tp[k], tp[k + 1]; Tk = b - a
                if not (T_MIN < Tk < T_MAX):
                    continue
                h = np.arange(int(np.ceil(a)), int(np.floor(b)) + 1); h = h[(h >= 0) & (h < T)]
                th = 2 * np.pi * (h - a) / Tk                          # own phase, linear between its peaks
                dc = np.imag(Sc[h] * np.exp(-1j * th)); ds = np.imag(Ss[h] * np.exp(-1j * th))
                m = np.isfinite(dc) & np.isfinite(ds)
                if m.sum() < MIN_HOURS:
                    continue
                mid = 0.5 * (a + b); bi = next(j for j, (_, lo, hi) in enumerate(B) if lo <= mid < hi)
                rows.append((c, 0 if core else 1, bi, 2 * np.pi / Tk - om[c], dc[m].mean(), ds[m].mean(), ep, k))
    return np.array(rows, float)


def _iv_lags(R):
    """Instrument columns: the regressors of the same cell's interval k−2 in the same epoch (NaN if missing)."""
    Z = np.full((R.shape[0], 2), np.nan)
    key = {(int(r[0]), int(r[6]), int(r[7])): j for j, r in enumerate(R)}
    for j, r in enumerate(R):
        jj = key.get((int(r[0]), int(r[6]), int(r[7]) - 2))
        if jj is not None:
            Z[j] = R[jj, 4:6]
    return Z


def regress(R, Z=None, cells=None):
    """Per (receiver group, bin): OLS and IV coefficients (core source, shell source). cells: bootstrap weights."""
    nb = int(R[:, 2].max()) + 1 if R.size else 0
    out = np.full((2, nb, 2, 3), np.nan)              # group, bin, (OLS, IV), (K_core-source, K_shell-source, sum)
    w = np.ones(R.shape[0]) if cells is None else cells[R[:, 0].astype(int)]
    for gr in (0, 1):
        for b in range(nb):
            m = (R[:, 1] == gr) & (R[:, 2] == b) & (w > 0)
            if m.sum() < 15:
                continue
            y = R[m, 3]; X = np.column_stack([np.ones(m.sum()), R[m, 4], R[m, 5]]); ww = np.sqrt(w[m])
            try:
                out[gr, b, 0, :2] = np.linalg.lstsq(X * ww[:, None], y * ww, rcond=None)[0][1:]
            except np.linalg.LinAlgError:
                pass
            if Z is not None:
                zz = Z[m]; mm = np.all(np.isfinite(zz), axis=1)
                if mm.sum() >= 15:
                    Zi = np.column_stack([np.ones(mm.sum()), zz[mm]]) * ww[mm, None]
                    Xi = X[mm] * ww[mm, None]; yi = y[mm] * ww[mm]
                    Xh = Zi @ np.linalg.lstsq(Zi, Xi, rcond=None)[0]   # first stage
                    out[gr, b, 1, :2] = np.linalg.lstsq(Xh, yi, rcond=None)[0][1:]
    out[..., 2] = out[..., 0] + out[..., 1]
    return out


def estimate(inp, n_boot, seed, PH=None):
    R = intervals(inp, PH); Z = _iv_lags(R); est = regress(R, Z)
    rng = np.random.default_rng(seed); N = inp["ens"].size; boot = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        boot.append(regress(R, Z, cnt))
    boot = np.array(boot) if boot else np.full((1,) + est.shape, np.nan)
    n_obs = np.array([[int(np.sum((R[:, 1] == gr) & (R[:, 2] == b))) for b in range(est.shape[1])] for gr in (0, 1)])
    return dict(est=est, lo=np.nanpercentile(boot, 2.5, axis=0), hi=np.nanpercentile(boot, 97.5, axis=0), n_obs=n_obs,
                bins=[b[0] for b in bins(inp["ttx"], inp["wash"])])


# ─── model-implied coupling per bin and synthetic validation ─────────────────────────────────────
def model_coupling(i, model, ttx, wash):
    """Bin averages of ρ(t)·K (and the slice-wide washout transient, added to both sources' scale) of a fit."""
    f = os.path.join(C4.OUT, f"scn{i}_{model}{C4.TAG}_fit.npy")
    if not os.path.exists(f):
        return None
    p = np.load(f, allow_pickle=True).item()["params"]
    K = dict(K_cc=p["K_cc"], K_sc=p["eps"] * p["K_cs"], K_cs=p["K_cs"], K_ss=p["K_ss"])
    out = np.full((2, len(bins(ttx, wash)), 3), np.nan)
    for b, (_, lo, hi) in enumerate(bins(ttx, wash)):
        t = np.arange(max(lo, ttx - 72), min(hi, wash + 240), 0.25)
        r = C4.rho_any(p, i, t, float(ttx), float(wash)).mean()
        for gr, (kc, ks) in enumerate(PAIRS.values()):
            out[gr, b] = [r * K[kc], r * K[ks], r * (K[kc] + K[ks])]
    return out


def simulate_cells(i, p, sigma, seed, offset=0.0):
    """One microscopic realisation of fit p (real cell counts): noisy peak times per epoch per cell (as data_inputs).
    offset: SD (h) of a static per-cell shift of all its peak times (waveform / reporter offset between the PER2 peak
    and the clock phase; persistent, so the lag-2 instrument cannot remove it).
    sigma: peak-timing SD (h) per epoch (pre, TTX, post), or (3, 4) per epoch and ensemble. Width factors s_e of
    model wrw (p['s_cA'], …) scale the intrinsic Lorentzian widths of their ensemble (1 if absent)."""
    g, tg, mdl, prep, z0, ti = C4.context(i)
    rng = np.random.default_rng(seed); ne = tg["n"].astype(int); ens = np.repeat(np.arange(4), ne); N = ens.size
    wf = np.array([p.get(k, 1.0) for k in C4.WS])
    sig = np.asarray(sigma, float); sig = np.repeat(sig[:, None], 4, axis=1) if sig.ndim == 1 else sig
    om = np.empty(N); th = np.empty(N)
    for e in range(4):
        c = np.where(mdl["ens"] == e)[0]; wc = mdl["w"][c] / mdl["w"][c].sum(); cols = np.where(ens == e)[0]
        k = c[rng.choice(c.size, size=cols.size, p=wc)]
        om[cols] = mdl["Om"][k] + wf[e] * mdl["De"][k] * np.tan(np.pi * (rng.random(k.size) - 0.5))
        r = np.clip(np.abs(z0[k]), 1e-9, 1 - 1e-9)
        th[cols] = np.angle(z0[k]) + 2 * np.arctan((1 - r) / (1 + r) * np.tan(np.pi * (rng.random(k.size) - 0.5)))
    om = np.clip(om, 2 * np.pi / 34, 2 * np.pi / 16)                              # keep single cycles in band
    eta = np.tan(np.pi * (rng.random(N) - 0.5))
    G = C4.coupling_matrix(p) * np.exp(-1j * p["alpha"])
    Em = np.zeros((N, 4)); Em[np.arange(N), ens] = 1 / ne[ens]
    ttx, wash = float(g["ttx"]), float(g["wash"]); t0, t1 = int(ti[0]), int(ti[-1])
    tc_ = np.arange(t0, t1 + 1, 0.25)                                            # step: K_eff · dt ≤ 0.25 (Heun)
    keff = C4.rho_any(p, i, tc_, ttx, wash).max() * np.abs(G).sum(1).max() + p.get("K_w", 0.0)
    dt = min(DT_SIM, 0.25 / max(keff, 1e-9))
    n = int(np.ceil((t1 - t0) / dt)); dt = (t1 - t0) / n; tt = t0 + dt * np.arange(n + 1)
    rg = C4.rho_any(p, i, tt, ttx, wash)
    gtr = np.where(tt >= ttx, p.get("g_tr", 0.0) * np.exp(-np.clip(tt - ttx, 0, None) / p.get("tau_tr", 1.0)), 0.0)
    kw = np.where(tt >= wash, p.get("K_w", 0.0) * np.exp(-np.clip(tt - wash, 0, None) / p.get("tau_w", 1.0)), 0.0)
    ea = np.exp(-1j * p["alpha"])

    def f(j, th):
        z = np.exp(1j * th); H = rg[j] * ((z @ Em) @ G.T)[ens] + kw[j] * ea * z.mean()
        return om + eta * gtr[j] + np.imag(H * np.conj(z))
    TH = np.empty((n + 1, N)); TH[0] = th
    for j in range(n):                                                           # Heun (rg/gtr/kw on the 0.25-h grid)
        k1 = f(j, th); k2 = f(min(j + 1, n), th + dt * k1); th = th + 0.5 * dt * (k1 + k2); TH[j + 1] = th
    bnd = [(t0, ttx), (ttx, wash), (wash, t1 + 1)]; peaks = []; shift = rng.normal(0, offset, N)
    for c in range(N):
        u = TH[:, c] / (2 * np.pi); lv = np.arange(np.ceil(u.min()), np.floor(u.max()) + 1)
        tc = np.array([tt[np.argmax(u >= v)] - dt * (u[np.argmax(u >= v)] - v) /
                       max(u[np.argmax(u >= v)] - u[max(np.argmax(u >= v) - 1, 0)], 1e-9) for v in lv])
        tc = np.sort(tc[tc > tt[0]])
        pc = []
        for e_, (a, b) in enumerate(bnd):
            q = tc[(tc >= a) & (tc < b)]; q = q + shift[c] + rng.normal(0, sig[e_, ens[c]], q.size)
            pc.append(np.sort(q[(q >= a) & (q < b)]))
        peaks.append(pc)
    se = np.asarray(tg["se"])[np.argsort(tg["ens"], kind="stable")]                 # per-cell SE (c/d), ensemble order
    om_hat = om + rng.normal(0, 1, N) * 2 * np.pi * se / 24                         # ω_i as estimated under TTX
    return dict(peaks=peaks, ens=ens, om=om_hat, T=int(g["T"]), ttx=int(ttx), wash=int(wash))


def run(slices, stages, truth, n_boot, offset=0.0):
    f = os.path.join(OUT, "results.npy")
    res = np.load(f, allow_pickle=True).item() if os.path.exists(f) else {}
    for i in slices:
        t_ = time.time(); inp = data_inputs(i); sig = timing_noise(inp["peaks"], inp["ttx"], inp["wash"])
        r = res.setdefault(i, {}); r["sigma"] = sig
        print(f"SCN{i}: peak-timing σ pre/TTX/post = " + "/".join(f"{s:.2f}" for s in sig) + " h", flush=True)
        if "synth" in stages:
            pf = os.path.join(C4.OUT, f"scn{i}_{truth}{C4.TAG}_fit.npy")
            p = np.load(pf, allow_pickle=True).item()["params"]
            sim = simulate_cells(i, p, sig, SEED + i, offset)
            r["synth"] = estimate(sim, n_boot, SEED + 10 * i); r["truth"] = model_coupling(i, truth, inp["ttx"], inp["wash"])
            r["truth_model"] = truth
        if "data" in stages:
            r["data"] = estimate(inp, n_boot, SEED + 20 * i)
            r["models"] = {m: model_coupling(i, m, inp["ttx"], inp["wash"]) for m in ("tr", "wr")}
        np.save(f, res, allow_pickle=True)
        for key in ("synth", "data"):
            if key in r and key in stages:
                e = r[key]
                for gr, (gn, (kc, ks)) in enumerate(zip(PAIRS, PAIRS.values())):
                    print(f"   [{key}] {gn} receivers ({kc} | {ks}; OLS / IV; n):", flush=True)
                    for b, bn in enumerate(e["bins"]):
                        tr_ = r.get("truth") if key == "synth" else None
                        tru = f" | truth {tr_[gr, b, 0]:.3f} {tr_[gr, b, 1]:.3f} Σ {tr_[gr, b, 2]:.3f}" if tr_ is not None else ""
                        print(f"      {bn:10s} OLS {e['est'][gr, b, 0, 0]:+.3f} {e['est'][gr, b, 0, 1]:+.3f}  IV "
                              f"{e['est'][gr, b, 1, 0]:+.3f} [{e['lo'][gr, b, 1, 0]:+.3f}, {e['hi'][gr, b, 1, 0]:+.3f}] "
                              f"{e['est'][gr, b, 1, 1]:+.3f} | Σ OLS {e['est'][gr, b, 0, 2]:+.3f} IV {e['est'][gr, b, 1, 2]:+.3f} "
                              f"[{e['lo'][gr, b, 1, 2]:+.3f}, {e['hi'][gr, b, 1, 2]:+.3f}]  n {e['n_obs'][gr, b]}{tru}", flush=True)
        print(f"   [{time.time() - t_:.0f} s]", flush=True)
    return res


SCALES = np.geomspace(0.03, 10.0, 8)
N_SEEDS = 3


def post_stats(inp, PH=None):
    """Observables of the coupled state after washout, identical for data and simulations: Σ coupling into the cores
    and shells (OLS/IV, intervals with midpoints ≥ washout + 48 h pooled), the peak-time IQR (h; circular deviations
    from the cells' mean, peaks 3–5 after washout averaged) and the slice R (non-crossing phases, washout + 48–120 h)."""
    wash = inp["wash"]; PH = phases(inp) if PH is None else PH
    R = intervals(inp, PH); Z = _iv_lags(R); R = R.copy(); post = R[:, 2] >= 7; R[post, 2] = 7
    est = regress(R, Z)
    iq = []
    for n in (2, 3, 4):
        lat = np.array([tw[n] - wash - 24 * n for tw in (np.asarray(pc[2])[np.asarray(pc[2]) > wash + W.SKIP]
                                                         for pc in inp["peaks"]) if tw.size > n])
        if lat.size > 10:
            dev = np.angle(np.exp(2j * np.pi * (lat - W.cmean(lat)) / 24)) * 24 / (2 * np.pi)
            iq.append(W.iqr(dev))
    t = np.arange(wash + 48, min(wash + 120, PH.shape[0]))
    Rs = EP.coherence(PH[t]) if t.size else np.array([np.nan])
    return dict(core_ols=est[0, 7, 0, 2], core_iv=est[0, 7, 1, 2], shell_ols=est[1, 7, 0, 2], shell_iv=est[1, 7, 1, 2],
                iqr=float(np.mean(iq)) if iq else np.nan, R=float(np.nanmean(Rs)))


def calibrate(slices, truth, offset):
    """Estimator output and coupled-state observables vs a common scale x of all couplings of the fitted model."""
    out = {}
    for i in slices:
        t_ = time.time(); inp = data_inputs(i); sig = timing_noise(inp["peaks"], inp["ttx"], inp["wash"])
        p = np.load(os.path.join(C4.OUT, f"scn{i}_{truth}{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]
        rows = np.full((SCALES.size, N_SEEDS, 6), np.nan)
        for a, x in enumerate(SCALES):
            q = dict(p); q.update({k: p[k] * x for k in ("K_cc", "K_cs", "K_ss", "K_w") if k in p})
            for s in range(N_SEEDS):
                st = post_stats(simulate_cells(i, q, sig, SEED + 1000 * i + 37 * a + s, offset))
                rows[a, s] = [st[k] for k in ("core_ols", "core_iv", "shell_ols", "shell_iv", "iqr", "R")]
        d = post_stats(inp)
        out[i] = dict(scales=SCALES, sim=rows, data=np.array([d[k] for k in ("core_ols", "core_iv", "shell_ols",
                                                                              "shell_iv", "iqr", "R")]),
                      truth=truth, offset=offset, K_post_fit=p["K_cc"] * C4.f_post_eff(p, i, inp["wash"]))
        m = np.nanmean(rows, axis=1)
        print(f"SCN{i} ({truth}, offset {offset} h; fitted post-washout K_cc = {out[i]['K_post_fit']:.3f} rad/h) "
              f"[{time.time() - t_:.0f} s]\n   x      Σcore OLS/IV     IQR (h)   R      | data: Σcore {d['core_ols']:+.3f}/"
              f"{d['core_iv']:+.3f}, IQR {d['iqr']:.2f}, R {d['R']:.2f}", flush=True)
        for a, x in enumerate(SCALES):
            print(f"   {x:6.3f} {m[a, 0]:+.3f}/{m[a, 1]:+.3f}    {m[a, 4]:5.2f}    {m[a, 5]:.2f}", flush=True)
    np.save(os.path.join(OUT, "calib.npy"), out, allow_pickle=True)
    return out


def calib_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    set_prl_style("pnas")
    cal = np.load(os.path.join(OUT, "calib.npy"), allow_pickle=True).item(); sl = sorted(cal)
    fig, ax = plt.subplots(3, len(sl), figsize=(PNAS_DOUBLE, 4.8), squeeze=False, sharex=True,
                           gridspec_kw=dict(hspace=0.3, wspace=0.35, left=0.08, right=0.99, top=0.94, bottom=0.1))
    for k, i in enumerate(sl):
        c = cal[i]; x = c["scales"]
        for r_, (col, lab) in enumerate(((1, "Σ coupling into cores\n(estimator, IV)"), (4, "post-washout\npeak IQR (h)"),
                                         (5, "post-washout R"))):
            a = ax[r_, k]; y = c["sim"][:, :, col]
            a.fill_between(x, np.nanmin(y, 1), np.nanmax(y, 1), color="#1f77b4", alpha=0.25, lw=0)
            a.plot(x, np.nanmean(y, 1), "o-", color="#1f77b4", ms=2.5, lw=0.9)
            a.axhline(c["data"][col], color="k", lw=0.9, ls="--"); a.axvline(1.0, color="#d62728", lw=0.7, ls=":")
            a.set_xscale("log")
            if k == 0:
                a.set_ylabel(lab, fontsize=6)
            if r_ == 0:
                a.set_title(f"SCN{i}", fontweight="bold")
        ax[2, k].set_xlabel(f"coupling scale x ({c['truth']} fit = 1)")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"calibration.{ext}"), dpi=250)


def mic_degrees(i, inp):
    """Functional-network degree (Abel 2016 MIC, README thresholds) of the four-ensemble cells; −1 if unmatched."""
    from scipy.spatial import cKDTree
    import scn_targets as TG, scn_coreshell_targets as CT
    g = TG.load(i); _, locs = S.load(i); tg = C4.load_targets(i)
    wl = np.loadtxt(os.path.join(S.RAW, "ttx_wash_trajectories", f"scn{i}_TTXwash_locs.csv"), delimiter=",")
    M = np.loadtxt(os.path.join(S.RAW, "raw_mic_scores", f"mic_indiv_scn{i}.csv"), delimiter=",")
    A = M > CT.MIC_THRESH[i]; np.fill_diagonal(A, False); k = A.sum(1)
    dist, idx = cKDTree(wl).query(locs[g["cells"]][tg["idx"]].astype(float))
    return np.where(dist < CT.MATCH_PX, k[idx], -1)


def _slope(y, x, z=None, w=None):
    """No-intercept slope of y on x (inputs already demeaned within slice); IV with instrument z if given."""
    w = np.ones_like(y) if w is None else w
    if z is None:
        return float(np.sum(w * x * y) / np.sum(w * x * x))
    return float(np.sum(w * z * y) / np.sum(w * z * x))


def degree_split(slices, n_boot):
    """Coupling into CORE cells (single regressor: core mean-field drive; K_sc ≈ 0 in the fits), post-washout
    intervals ≥ washout + 48 h, for unconnected (MIC degree 0) vs connected (≥ 1) matched cells. If cells differ in
    coupling, the weakly coupled ones dominate the pooled regression; then connected cells should show the larger
    estimate. Per slice and pooled (y, x, z demeaned within slice × degree class), bootstrap over cells."""
    rows = []
    for i in slices:
        inp = data_inputs(i); R = intervals(inp); Z = _iv_lags(R); deg = mic_degrees(i, inp)
        m = (R[:, 1] == 0) & (R[:, 2] >= 7)
        c = R[m, 0].astype(int)
        for cell, y, x, z in zip(c, R[m, 3], R[m, 4], Z[m, 0]):
            if deg[cell] >= 0:
                rows.append((i, cell, int(deg[cell] > 0), deg[cell], y, x, z))
    D = np.array(rows, float)
    rng = np.random.default_rng(SEED)

    def est(sub, w=None):
        out = {}
        for cls in (0, 1):
            q = sub[sub[:, 2] == cls]; ww = None if w is None else w[sub[:, 2] == cls]
            if q.shape[0] < 20:
                out[cls] = (np.nan, np.nan); continue
            y, x, z = q[:, 4].copy(), q[:, 5].copy(), q[:, 6].copy(); ok = np.isfinite(z)
            for s in np.unique(q[:, 0]):                                  # demean within slice
                ms = q[:, 0] == s
                for v in (y, x):
                    v[ms] -= v[ms].mean()
                zz = ms & ok
                if zz.any():
                    z[zz] -= z[zz].mean()
            wv = np.ones(q.shape[0]) if ww is None else ww
            out[cls] = (_slope(y, x, w=wv), _slope(y[ok], x[ok], z[ok], wv[ok]) if ok.sum() >= 20 else np.nan)
        return out

    res = {}
    for key in [str(i) for i in slices] + ["pooled"]:
        sub = D if key == "pooled" else D[D[:, 0] == int(key)]
        e = est(sub); cells = np.unique(sub[:, :2], axis=0); boot = []
        for _ in range(n_boot):
            pick = cells[rng.integers(0, len(cells), len(cells))]
            cnt = {}
            for s, c in map(tuple, pick):
                cnt[(s, c)] = cnt.get((s, c), 0) + 1
            w = np.array([cnt.get((r[0], r[1]), 0) for r in sub], float)
            bo = est(sub, w); boot.append([bo[0][0], bo[0][1], bo[1][0], bo[1][1]])
        boot = np.array(boot)
        ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
        n_c = [int(len(np.unique(sub[sub[:, 2] == k][:, :2], axis=0))) for k in (0, 1)]
        res[key] = dict(est=e, n_cells=n_c, n_rows=[int(np.sum(sub[:, 2] == k)) for k in (0, 1)],
                        ci={k: [ci(boot[:, j]) for j in range(4)][k] for k in range(4)},
                        diff_ols=ci(boot[:, 2] - boot[:, 0]), diff_iv=ci(boot[:, 3] - boot[:, 1]))
        r = res[key]
        print(f"{key:>6s}: unconnected ({n_c[0]} cells, {r['n_rows'][0]} intervals) OLS {e[0][0]:+.3f} "
              f"[{r['ci'][0][0]:+.3f}, {r['ci'][0][1]:+.3f}] IV {e[0][1]:+.3f} [{r['ci'][1][0]:+.3f}, {r['ci'][1][1]:+.3f}] | "
              f"connected ({n_c[1]}, {r['n_rows'][1]}) OLS {e[1][0]:+.3f} [{r['ci'][2][0]:+.3f}, {r['ci'][2][1]:+.3f}] IV "
              f"{e[1][1]:+.3f} [{r['ci'][3][0]:+.3f}, {r['ci'][3][1]:+.3f}] | connected − unconnected OLS "
              f"[{r['diff_ols'][0]:+.3f}, {r['diff_ols'][1]:+.3f}] IV [{r['diff_iv'][0]:+.3f}, {r['diff_iv'][1]:+.3f}]",
              flush=True)
    np.save(os.path.join(OUT, "degree_split.npy"), res, allow_pickle=True)
    return res


def axis_coordinate(i):
    """Per four-ensemble cell: position along the mirror-symmetric core→shell axis of scn_coreshell_geometry (lobe
    frame, the coordinate that defines the split; oriented so that it increases towards the shell)."""
    import scn_coreshell_frequency as CF, scn_coreshell_geometry as GE
    geo = json.load(open(os.path.join(S.OUT, "writeup", "scn_core_shell_geometry.json")))["slices"][str(i)]
    d = CF.slice_data(i); xl, yl, _, _ = GE.frame(d)
    best = geo["best"]; pr = geo[best]["params"]
    coord = (np.cos(pr["phi"]) * xl + np.sin(pr["phi"]) * yl) if best == "Pm" else np.hypot(xl - pr["a"], yl - pr["b"])
    return geo[best]["sign"] * coord                       # core = low coordinate if sign = +1 (C4.ensembles)


def spatial_check(slices):
    """What organises the within-ensemble phase map of the coupled SCN: each cell's TTX frequency (global mean-field
    locking: faster cells lead) or its position along the core→shell axis (spatial phase wave)? Relative phase of each
    cell to its own ensemble's (leave-one-out) mean field, circular mean over post-washout days 2–5 and over pre-TTX;
    Spearman correlations within ensembles (ensemble-demeaned) and a joint OLS on both standardised predictors."""
    from scipy.stats import spearmanr
    res = {}
    pooled = {w: [] for w in ("pre", "post")}
    for i in slices:
        inp = data_inputs(i); PH = phases(inp); ens = inp["ens"]; ttx, wash = inp["ttx"], inp["wash"]
        E = np.exp(1j * PH); ok = np.isfinite(PH); E[~ok] = 0
        om = inp["om"] * 24 / (2 * np.pi); ax_ = axis_coordinate(i)
        assert ax_.size == ens.size
        win = dict(pre=np.arange(max(int(np.nanmin(np.where(ok.mean(1) > 0.8)[0])), 0), ttx - 24),
                   post=np.arange(wash + 48, min(wash + 120, PH.shape[0])))
        r = {}
        for w, t in win.items():
            phi = np.full(ens.size, np.nan)
            for c in range(ens.size):
                m = ens == ens[c]
                Zl = (E[t][:, m].sum(1) - E[t, c]) / np.maximum(ok[t][:, m].sum(1) - ok[t, c], 1)
                v = np.exp(1j * PH[t, c]) * np.conj(Zl); v = v[np.isfinite(v)]
                if v.size > 12:
                    phi[c] = np.angle(v.mean()) * 24 / (2 * np.pi)          # h, > 0: cell leads its ensemble
            dm = lambda a: np.concatenate([a[ens == e] - np.nanmean(a[ens == e]) for e in range(4)])
            order = np.concatenate([np.where(ens == e)[0] for e in range(4)])
            y, xo, xa = dm(phi), dm(om), dm(ax_)
            g = np.isfinite(y) & np.isfinite(xo) & np.isfinite(xa)
            rho_o, p_o = spearmanr(y[g], xo[g]); rho_a, p_a = spearmanr(y[g], xa[g])
            Xs = np.column_stack([(xo[g] - xo[g].mean()) / xo[g].std(), (xa[g] - xa[g].mean()) / xa[g].std()])
            b = np.linalg.lstsq(Xs, y[g] - y[g].mean(), rcond=None)[0]
            r2 = lambda X: 1 - np.sum((y[g] - y[g].mean() - X @ np.linalg.lstsq(X, y[g] - y[g].mean(), rcond=None)[0]) ** 2) \
                / np.sum((y[g] - y[g].mean()) ** 2)
            r[w] = dict(n=int(g.sum()), sd_phase_h=float(np.nanstd(y[g])), rho_freq=float(rho_o), p_freq=float(p_o),
                        rho_axis=float(rho_a), p_axis=float(p_a), beta_freq_h=float(b[0]), beta_axis_h=float(b[1]),
                        r2_freq=float(r2(Xs[:, :1])), r2_axis=float(r2(Xs[:, 1:])), r2_both=float(r2(Xs)),
                        phi=phi.tolist())
            pooled[w].append(np.column_stack([y[g], (xo[g] - xo[g].mean()) / xo[g].std(),
                                              (xa[g] - xa[g].mean()) / xa[g].std()]))
            q = r[w]
            print(f"SCN{i} {w:4s} (n {q['n']}, within-ensemble phase SD {q['sd_phase_h']:.2f} h): ρ(phase, freq) "
                  f"{q['rho_freq']:+.2f} (p {q['p_freq']:.1g}) | ρ(phase, axis→shell) {q['rho_axis']:+.2f} "
                  f"(p {q['p_axis']:.1g}) | joint β freq {q['beta_freq_h']:+.2f} h, axis {q['beta_axis_h']:+.2f} h per SD | "
                  f"R² freq {q['r2_freq']:.3f}, axis {q['r2_axis']:.3f}, both {q['r2_both']:.3f}", flush=True)
        phis = [np.array(r[w]["phi"]) for w in ("pre", "post")]; gg = np.isfinite(phis[0]) & np.isfinite(phis[1])
        r["rho_pre_post"] = float(spearmanr(phis[0][gg], phis[1][gg])[0])
        print(f"SCN{i}: persistence of the phase map pre-TTX → post-washout ρ {r['rho_pre_post']:+.2f}", flush=True)
        res[str(i)] = r
    from scipy.stats import spearmanr as sp
    for w in ("pre", "post"):
        P = np.vstack(pooled[w])
        print(f"pooled {w}: n {P.shape[0]} | ρ freq {sp(P[:, 0], P[:, 1])[0]:+.2f} (p {sp(P[:, 0], P[:, 1])[1]:.1g}) | "
              f"ρ axis {sp(P[:, 0], P[:, 2])[0]:+.2f} (p {sp(P[:, 0], P[:, 2])[1]:.1g})", flush=True)
    json.dump(res, open(os.path.join(OUT, "spatial_check.json"), "w"), indent=1)
    return res


def figure(slices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    set_prl_style("pnas")
    res = np.load(os.path.join(OUT, "results.npy"), allow_pickle=True).item()
    fig, ax = plt.subplots(4, len(slices), figsize=(PNAS_DOUBLE, 6.5), squeeze=False, sharex=True,
                           gridspec_kw=dict(hspace=0.25, wspace=0.35, left=0.08, right=0.99, top=0.95, bottom=0.12))
    lab = ["K_cc (core←core)", "K_sc (core←shell)", "K_cs (shell←core)", "K_ss (shell←shell)"]
    for k, i in enumerate(slices):
        r = res.get(i, {})
        for row, (gr, s) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            a = ax[row, k]; a.axhline(0, color="0.6", lw=0.5)
            for key, col, off in (("data", "k", 0.0), ("synth", "#1f77b4", 0.2)):
                if key not in r:
                    continue
                e = r[key]; xb = np.arange(len(e["bins"])) + off
                a.errorbar(xb, e["est"][gr, :, 1, s], yerr=[e["est"][gr, :, 1, s] - e["lo"][gr, :, 1, s],
                           e["hi"][gr, :, 1, s] - e["est"][gr, :, 1, s]], fmt="o", ms=2.5, color=col, lw=0.7,
                           label=f"{key} (IV)" if row == 0 and k == 0 else None)
                a.plot(xb, e["est"][gr, :, 0, s], "x", ms=3, color=col, label=f"{key} (OLS)" if row == 0 and k == 0 else None)
            if r.get("truth") is not None:
                a.plot(np.arange(r["truth"].shape[1]) + 0.2, r["truth"][gr, :, s], "_", ms=8, mew=1.5, color="#1f77b4")
            for m, col in (("tr", "#d62728"), ("wr", "#2ca02c")):
                mc = r.get("models", {}).get(m)
                if mc is not None:
                    a.plot(np.arange(mc.shape[1]), mc[gr, :, s], "_", ms=8, mew=1.5, color=col,
                           label=f"fit {m}" if row == 0 and k == 0 else None)
            if k == 0:
                a.set_ylabel(lab[row], fontsize=6)
            if row == 0:
                a.set_title(f"SCN{i}", fontweight="bold")
            if row == 3 and "data" in r:
                a.set_xticks(range(len(r["data"]["bins"]))); a.set_xticklabels(r["data"]["bins"], rotation=60, fontsize=5)
    ax[0, 0].legend(frameon=False, fontsize=5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"coupling_inference.{ext}"), dpi=250)


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    slices = arg("--slices", [1, 2, 3, 4], lambda s_: [int(v) for v in s_.split(",")])
    stages = [s for s in ("synth", "data") if s in sys.argv]
    if stages:
        run(slices, stages, arg("--truth", "tr"), arg("--boot", 200, int), arg("--offset", 0.0, float))
    if "spatial" in sys.argv:
        spatial_check(slices)
    if "degree" in sys.argv:
        degree_split(slices, arg("--boot", 200, int))
    if "calib" in sys.argv:
        calibrate(slices, arg("--truth", "tr"), arg("--offset", 0.75, float)); calib_figure()
    if "figure" in sys.argv:
        figure(slices)
