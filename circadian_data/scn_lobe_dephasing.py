r"""
Lobe-asymmetry diagnostic: is the different shell desynchronisation of lobe A vs B under TTX set by the frequencies or
by residual coupling?
=================================================================================================================

Per slice, starting from the fitted four-ensemble model (scn_coreshell4, v2, model tr by default), the shell coherence
during TTX is compared across:
  data      measured shell R (lobe A, lobe B)
  fit       the fitted model (global TTX multiplier ρ(t))
  free      coupling switched off between TTX application and washout (ρ = 0; onset transient g_tr kept): pure
            dephasing of the fitted frequency mixture from the fitted state at TTX onset
  cells     model-free dephasing of the measured cells: |⟨exp i(φ_i(t_ttx) + ω_i (t − t_ttx))⟩| with the measured
            phases at TTX onset and the measured TTX-epoch frequencies (frequency noise inflates the decay; no ceiling)
Lobe-specific block scan: the TTX-epoch coupling into lobe L (its core and shell rows) is scaled by s ∈ S_GRID while the
other lobe keeps the fit; reported: TTX-window shell RMSE of lobe L (model c·|Z| vs data R).

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_lobe_dephasing.py [--slices 1,2,3] [--model tr]
Output: data_paths.MPMF/circadian_data/coreshell4/lobe_dephasing/{summary.json, lobe_dephasing.{png,pdf}}
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import data_paths as dp
import scn_coreshell4 as C4

OUT = dp.ensure(os.path.join(C4.OUT, "lobe_dephasing"))
S_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def simulate(p, i, ttx_scale=(1.0, 1.0)):
    """C4.simulate with the coupling INTO lobe L (rows of its core and shell) scaled by ttx_scale[L] during TTX."""
    g, tg, model, prep, z0, ti = C4.context(i)
    Om, De, w, ce, pe = model["Om"], model["De"], model["w"], model["ens"], model["p"]
    W = np.zeros((4, Om.size)); W[ce, np.arange(Om.size)] = w / pe[ce]
    Gm = C4.coupling_matrix(p)[ce] * np.exp(-1j * p["alpha"])
    lobe = ce // 2; ttx, wash = float(g["ttx"]), float(g["wash"])
    t0, t1 = int(ti[0]), int(ti[-1]); n = t1 - t0; sub = int(round(1 / C4.DT)); DT = C4.DT
    tgr = t0 + 0.5 * DT * np.arange(2 * n * sub + 1)
    rg = C4.rho_any(p, i, tgr, ttx, wash)
    inttx = (tgr >= ttx) & (tgr < wash)
    sc = np.array(ttx_scale)[lobe]                                               # (M,)
    gtr = np.where(tgr >= ttx, p.get("g_tr", 0.0) * np.exp(-np.clip(tgr - ttx, 0, None) / p.get("tau_tr", 1.0)), 0.0)
    lin = 1j * Om - De

    def f(j, z):
        H = rg[j] * (sc if inttx[j] else 1.0) * (Gm @ (W @ z))
        return (lin - gtr[j]) * z + 0.5 * (H - np.conj(H) * z * z)
    z = z0.astype(complex).copy(); out = np.empty((n + 1, z.size), complex); out[0] = z
    for s_ in range(n * sub):
        j = 2 * s_
        k1 = f(j, z); k2 = f(j + 1, z + 0.5 * DT * k1); k3 = f(j + 1, z + 0.5 * DT * k2); k4 = f(j + 2, z + DT * k3)
        z = z + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (s_ + 1) % sub == 0:
            out[(s_ + 1) // sub] = z
    return out @ W.T


def cells_dephasing(i, t):
    g, tg, model, prep, z0, ti = C4.context(i)
    ttx = int(g["ttx"]); ph0 = g["PH"][ttx][tg["idx"]]; om = 2 * np.pi * tg["f"] / 24
    out = np.full((4, t.size), np.nan)
    for e in (1, 3, 0, 2):
        m = (tg["ens"] == e) & np.isfinite(ph0) & np.isfinite(om)
        out[e] = np.abs(np.mean(np.exp(1j * (ph0[m][None] + om[m][None] * (t[:, None] - ttx))), axis=1))
    out[:, t < ttx] = np.nan
    return out


def analyse(i, model):
    g, tg, mdl, prep, z0, ti = C4.context(i)
    p = np.load(os.path.join(C4.OUT, f"scn{i}_{model}{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]
    ttx, wash = int(g["ttx"]), int(g["wash"])
    win = (ti >= ttx + 24) & (ti < wash) & (g["mask"][ti] > 0)
    late = (ti >= wash - 48) & (ti < wash) & (g["mask"][ti] > 0)
    data = np.array([tg["R"][e][ti] for e in range(4)])
    model_R = lambda Ze: np.array([tg["c"][e][ti] * np.abs(Ze[:, e]) for e in range(4)])
    cur = dict(fit=model_R(simulate(p, i)), free=model_R(simulate(p, i, (0.0, 0.0))))
    cur["cells"] = cells_dephasing(i, ti.astype(float))
    rmse = lambda a, e, m: float(np.sqrt(np.nanmean((a[e][m] - data[e][m]) ** 2)))
    res = dict(late_R={k: [float(np.nanmean(v[e][late])) for e in (1, 3)] for k, v in [("data", data), *cur.items()]},
               rmse_ttx={k: [rmse(v, e, win) for e in (1, 3)] for k, v in cur.items()})
    scan = {}
    for L in (0, 1):
        e = 2 * L + 1; row = []
        for s in S_GRID:
            sc = [1.0, 1.0]; sc[L] = s
            row.append(rmse(model_R(simulate(p, i, tuple(sc))), e, win))
        scan["AB"[L]] = row
    res["scan"] = scan
    res["rho_ttx_med"] = float(np.median(C4.rho_any(p, i, np.arange(ttx + 48, wash - 24, dtype=float), ttx, wash)))
    res["K"] = {k: p[k] for k in ("K_cc", "K_cs", "K_ss", "eps")}
    return res, dict(t=ti / 24, data=data, ttx=ttx / 24, wash=wash / 24, **cur)


def main(slices, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    set_prl_style("pnas"); t_ = time.time(); summ = {}
    fig, ax = plt.subplots(len(slices), 3, figsize=(PNAS_DOUBLE, 1.7 * len(slices)), squeeze=False,
                           gridspec_kw=dict(hspace=0.5, wspace=0.3, left=0.08, right=0.985, top=0.94, bottom=0.08))
    sty = dict(data=dict(color="k", lw=1.0), fit=dict(color="#d62728", lw=1.0),
               free=dict(color="#1f77b4", lw=1.0, ls="--"), cells=dict(color="0.55", lw=0.8, ls=":"))
    for k, i in enumerate(slices):
        r, tr_ = analyse(i, model); summ[str(i)] = r
        print(f"SCN{i} ({model}, median TTX ρ {r['rho_ttx_med']:.3g}): late-TTX shell R A/B  " +
              "  ".join(f"{n} {v[0]:.2f}/{v[1]:.2f}" for n, v in r["late_R"].items()) +
              " | TTX RMSE A/B " + "  ".join(f"{n} {v[0]:.3f}/{v[1]:.3f}" for n, v in r["rmse_ttx"].items()), flush=True)
        for L in "AB":
            print(f"    lobe {L} TTX-coupling scale s: " +
                  "  ".join(f"{s:g}:{v:.3f}" for s, v in zip(S_GRID, r["scan"][L])), flush=True)
        for c_, e in enumerate((1, 3)):
            a = ax[k, c_]; a.axvspan(tr_["ttx"], tr_["wash"], color="0.92", lw=0)
            for n in ("data", "fit", "free", "cells"):
                a.plot(tr_["t"], tr_[n][e], label=n, **sty[n])
            a.set_ylim(0, 1.02); a.set_title(f"SCN{i} shell {'AB'[c_]}", fontsize=7)
            if k == len(slices) - 1:
                a.set_xlabel("time (days)")
        a = ax[k, 2]
        for L, col in zip("AB", ("#08519c", "#e6550d")):
            a.semilogx(np.maximum(S_GRID, 0.1), r["scan"][L], "o-", ms=2.5, color=col, lw=0.9, label=f"shell {L}")
        a.set_title("shell RMSE (TTX) vs lobe TTX-coupling scale s", fontsize=6.5)
        a.set_xticks([0.1, 1, 10]); a.set_xticklabels(["0", "1", "10"])
        if k == 0:
            ax[0, 0].legend(frameon=False, fontsize=5, loc="lower left"); a.legend(frameon=False, fontsize=5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"lobe_dephasing_{model}.{ext}"), dpi=250)
    json.dump(summ, open(os.path.join(OUT, f"summary_{model}.json"), "w"), indent=1)
    print(f"[done] {time.time() - t_:.0f} s")


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    main(arg("--slices", [1, 2, 3], lambda s_: [int(v) for v in s_.split(",")]), arg("--model", "tr"))
