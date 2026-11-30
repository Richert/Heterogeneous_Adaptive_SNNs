r"""
Finite-N predictive band of the fitted four-ensemble model
==========================================================

The OA fit (scn_coreshell4, v2) describes infinitely many cells per ensemble. The slices have 21–48 cells per shell, so
the measured R(t) is one finite-N realisation. Here the fitted model is simulated microscopically with the actual cell
counts n_e, N_REAL times:
  ω_i      drawn from the ensemble's fitted Lorentzian mixture (component by weight, then Cauchy)
  θ_i(t0)  drawn from the wrapped Cauchy of the fitted OA initial state of that component (Poisson kernel)
  dθ_i/dt = ω_i + η_i g_tr(t) + Im(H_e(t) e^{−iθ_i}),   H_e = ρ(t) e^{−iα} Σ_f G_ef Z_f
  η_i      standard Cauchy, fixed per cell: reproduces the OA onset damping −g_tr z exactly (⟨e^{iη G}⟩ = e^{−|G|})
Model observables are ceiling-scaled like the fit (c_e(t)·|Z_e|). Reported per slice: 5–95 % and 25–75 % bands of
ensemble and slice R(t); the percentile of the data's TTX-mean shell R and of the lobe asymmetry
(late-TTX R_shell,A − R_shell,B) within the realisations; fraction of the TTX window where data lie in the 5–95 % band.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_finite_n_band.py [--slices 1,2,3] [--model tr] [--n-real 500]
Output: data_paths.MPMF/circadian_data/coreshell4/finite_n/{summary_<model>.json, finite_n_band_<model>.{png,pdf}}
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import data_paths as dp
import scn_coreshell4 as C4

OUT = dp.ensure(os.path.join(C4.OUT, "finite_n"))
DT = 0.25
SEED = 5


def simulate(i, model, n_real):
    g, tg, mdl, prep, z0, ti = C4.context(i)
    p = np.load(os.path.join(C4.OUT, f"scn{i}_{model}{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]
    rng = np.random.default_rng(SEED + 100 * i)
    ne = tg["n"].astype(int); ens = np.repeat(np.arange(4), ne); N = ens.size
    om = np.empty((n_real, N)); th = np.empty((n_real, N))
    for e in range(4):
        c = np.where(mdl["ens"] == e)[0]; wc = mdl["w"][c] / mdl["w"][c].sum(); cols = np.where(ens == e)[0]
        k = c[rng.choice(c.size, size=(n_real, cols.size), p=wc)]
        om[:, cols] = mdl["Om"][k] + mdl["De"][k] * np.tan(np.pi * (rng.random(k.shape) - 0.5))
        r = np.clip(np.abs(z0[k]), 1e-9, 1 - 1e-9)
        th[:, cols] = np.angle(z0[k]) + 2 * np.arctan((1 - r) / (1 + r) * np.tan(np.pi * (rng.random(k.shape) - 0.5)))
    eta = np.tan(np.pi * (rng.random((n_real, N)) - 0.5))
    G = C4.coupling_matrix(p) * np.exp(-1j * p["alpha"])
    E = np.zeros((N, 4)); E[np.arange(N), ens] = 1 / ne[ens]                       # cell → ensemble mean
    ttx, wash = float(g["ttx"]), float(g["wash"]); t0, t1 = int(ti[0]), int(ti[-1])
    sub = int(round(1 / DT)); n = t1 - t0
    tgr = t0 + 0.5 * DT * np.arange(2 * n * sub + 1)
    rg = C4.rho_any(p, i, tgr, ttx, wash)
    gtr = np.where(tgr >= ttx, p.get("g_tr", 0.0) * np.exp(-np.clip(tgr - ttx, 0, None) / p.get("tau_tr", 1.0)), 0.0)

    def f(j, th):
        z = np.exp(1j * th); H = rg[j] * ((z @ E) @ G.T)                          # (n_real, 4)
        return om + eta * gtr[j] + np.imag(H[:, ens] * np.conj(z))
    Ze = np.empty((n + 1, n_real, 4), complex); Zs = np.empty((n + 1, n_real), complex)
    rec = lambda th: (np.exp(1j * th) @ E, np.exp(1j * th).mean(axis=1))
    Ze[0], Zs[0] = rec(th)
    for s_ in range(n * sub):
        j = 2 * s_
        k1 = f(j, th); k2 = f(j + 1, th + 0.5 * DT * k1); k3 = f(j + 1, th + 0.5 * DT * k2); k4 = f(j + 2, th + DT * k3)
        th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (s_ + 1) % sub == 0:
            Ze[(s_ + 1) // sub], Zs[(s_ + 1) // sub] = rec(th)
    Re = np.abs(Ze) * np.array([tg["c"][e][ti] for e in range(4)]).T[:, None, :]  # (T, n_real, 4)
    Rs = np.abs(Zs) * g["c"][ti][:, None]
    oa = C4.simulate(p, i)
    oaR = np.array([tg["c"][e][ti] * np.abs(oa[0][:, e]) for e in range(4)]).T
    return dict(ti=ti, Re=Re, Rs=Rs, oaRe=oaR, oaRs=g["c"][ti] * np.abs(oa[1]), ttx=int(ttx), wash=int(wash),
                data_e=np.array([tg["R"][e][ti] for e in range(4)]).T, data_s=g["R"][ti], mask=g["mask"][ti] > 0, n=ne)


def stats(s):
    ti = s["ti"]; ttx, wash = s["ttx"], s["wash"]
    win = (ti >= ttx + 24) & (ti < wash) & s["mask"]; late = (ti >= wash - 48) & (ti < wash) & s["mask"]
    pct = lambda sim, d: float(np.mean(sim < d) * 100)
    out = dict(n=s["n"].tolist())
    for e, nm in ((1, "shell A"), (3, "shell B"), (0, "core A"), (2, "core B")):
        sim = s["Re"][win][:, :, e].mean(axis=0); d = float(np.nanmean(s["data_e"][win, e]))
        lo, hi = np.percentile(s["Re"][:, :, e], [5, 95], axis=1)
        inb = float(np.mean((s["data_e"][win, e] >= lo[win]) & (s["data_e"][win, e] <= hi[win])))
        out[nm] = dict(data_ttx_mean=d, sim_median=float(np.median(sim)), sim_5_95=np.percentile(sim, [5, 95]).tolist(),
                       percentile=pct(sim, d), frac_in_band=inb)
    asym = s["Re"][late][:, :, 1].mean(axis=0) - s["Re"][late][:, :, 3].mean(axis=0)
    d = float(np.nanmean(s["data_e"][late, 1]) - np.nanmean(s["data_e"][late, 3]))
    out["lobe_asym_late"] = dict(data=d, sim_5_95=np.percentile(asym, [5, 95]).tolist(), percentile=pct(asym, d),
                                 sim_abs_95=float(np.percentile(np.abs(asym), 95)))
    lo, hi = np.percentile(s["Rs"], [5, 95], axis=1)
    out["slice"] = dict(frac_in_band=float(np.mean((s["data_s"][win] >= lo[win]) & (s["data_s"][win] <= hi[win]))))
    return out


def main(slices, model, n_real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    set_prl_style("pnas"); t_ = time.time(); summ = {}
    fig, ax = plt.subplots(len(slices), 5, figsize=(PNAS_DOUBLE, 1.5 * len(slices)), squeeze=False, sharex="row",
                           gridspec_kw=dict(hspace=0.5, wspace=0.28, left=0.06, right=0.99, top=0.93, bottom=0.09))
    cols = {0: "#08519c", 1: "#08519c", 2: "#e6550d", 3: "#e6550d"}
    for k, i in enumerate(slices):
        s = simulate(i, model, n_real); r = stats(s); summ[str(i)] = r
        print(f"SCN{i} ({model}, n {r['n']}, {n_real} realisations):", flush=True)
        for nm in ("core A", "shell A", "core B", "shell B"):
            v = r[nm]
            print(f"    {nm:7s}: TTX-mean R data {v['data_ttx_mean']:.2f} | sim median {v['sim_median']:.2f} "
                  f"[5–95 %: {v['sim_5_95'][0]:.2f}–{v['sim_5_95'][1]:.2f}] → percentile {v['percentile']:.0f} | "
                  f"data inside 5–95 % band {100 * v['frac_in_band']:.0f} % of TTX window", flush=True)
        a_ = r["lobe_asym_late"]
        print(f"    late-TTX lobe asymmetry R_shA − R_shB: data {a_['data']:+.2f} | sim 5–95 % "
              f"{a_['sim_5_95'][0]:+.2f}…{a_['sim_5_95'][1]:+.2f} → percentile {a_['percentile']:.0f} "
              f"(|asym| 95 %: {a_['sim_abs_95']:.2f}) | slice R in band {100 * r['slice']['frac_in_band']:.0f} %",
              flush=True)
        td = s["ti"] / 24
        panels = [("core A", s["Re"][:, :, 0], s["oaRe"][:, 0], s["data_e"][:, 0], cols[0]),
                  ("shell A", s["Re"][:, :, 1], s["oaRe"][:, 1], s["data_e"][:, 1], cols[1]),
                  ("core B", s["Re"][:, :, 2], s["oaRe"][:, 2], s["data_e"][:, 2], cols[2]),
                  ("shell B", s["Re"][:, :, 3], s["oaRe"][:, 3], s["data_e"][:, 3], cols[3]),
                  ("slice", s["Rs"], s["oaRs"], s["data_s"], "0.3")]
        for c_, (nm, sim, oa, dat, col) in enumerate(panels):
            a = ax[k, c_]; a.axvspan(s["ttx"] / 24, s["wash"] / 24, color="0.93", lw=0)
            q = np.percentile(sim, [5, 25, 75, 95], axis=1)
            a.fill_between(td, q[0], q[3], color=col, alpha=0.15, lw=0)
            a.fill_between(td, q[1], q[2], color=col, alpha=0.3, lw=0)
            a.plot(td, oa, color=col, lw=0.8, ls="--")
            a.plot(td, np.where(s["mask"], dat, np.nan), color="k", lw=0.9)
            a.set_ylim(0, 1.02)
            if k == 0:
                a.set_title(nm, fontsize=7)
            if c_ == 0:
                a.set_ylabel(f"SCN{i}  R", fontweight="bold")
            if k == len(slices) - 1:
                a.set_xlabel("time (days)")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"finite_n_band_{model}.{ext}"), dpi=250)
    json.dump(summ, open(os.path.join(OUT, f"summary_{model}.json"), "w"), indent=1)
    print(f"[done] {time.time() - t_:.0f} s")


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    main(arg("--slices", [1, 2, 3], lambda s_: [int(v) for v in s_.split(",")]), arg("--model", "tr"),
         arg("--n-real", 500, int))
