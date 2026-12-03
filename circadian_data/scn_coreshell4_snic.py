r"""
SNIC check of the shell-locking fold: beat-period scaling T ∝ (x_f − x)^(−1/2) below the fold
=============================================================================================

For each case (slice, model) with a fold x_f on the locked branch (scn_coreshell4_pycobi), the four-ensemble network
(scn_coreshell4_dynamics.reference) is simulated at x = x_f (1 − d), d ∈ D_GRID (vectorised RK4, DT h): after T_TR h the
shell–core phase difference of EACH lobe, Δψ_L = arg(Z_shell,L Z̄_core,L), is unwrapped over T_MEAS h; beat period of
lobe L: T_L = 2π T_MEAS / |Δψ_L(end) − Δψ_L(start)| (the fold can belong to either lobe's shell); reported: the
lobe that beats. Saddle-node on an invariant circle: T ∝ d^(−1/2) (log–log slope −0.5); a
saddle-node off the circle / homoclinic would give a different (logarithmic) scaling.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_coreshell4_snic.py [--cases 1:tr,1:base,2:tr,3:tr,3:base] [--v3]
(--v3 for v3-target fits such as wrwt; the fold is the lowest LP for base, the first LP from the top otherwise)
Output: data_paths.MPMF/circadian_data/coreshell4/pycobi/snic_scaling[_<models>].{json,png,pdf} (suffix unless tr/base)
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
import scn_coreshell4_dynamics as D
import scn_coreshell4_pycobi as P

CASES = ("1:tr", "1:base", "2:tr", "3:tr", "3:base", "4:tr", "4:base")
D_GRID = np.geomspace(3e-3, 0.2, 10)
DT = 0.5
T_TR, T_MEAS = 3e4, 2e5


def beat_periods(i, model):
    f = np.load(os.path.join(P.OUT, f"scn{i}_{model}.npy"), allow_pickle=True).item()
    eq = f["eq"]; lp = eq["x"][eq["bif"] == "LP"]
    if lp.size == 0:
        return None
    xf = float(lp.min()) if model == "base" else float(lp[0])
    r = D.reference([i], model)[i]; rhs, Wt = D.make_rhs(r["mix"], r["G"], r["alpha"])
    x = xf * (1 - D_GRID); kap = x * r["kc"]; B = x.size; zeros = np.zeros(B)
    z = np.ones((B, r["mix"]["Om"].size), complex)
    for _ in range(int(T_TR / DT)):
        z = D.rk4(rhs, z, kap, zeros, zeros, zeros, DT)
    dpsi = lambda z: np.angle((z @ Wt)[:, [1, 3]] * np.conj((z @ Wt)[:, [0, 2]]))
    prev = dpsi(z); total = np.zeros((B, 2))
    for s in range(int(T_MEAS / DT)):
        z = D.rk4(rhs, z, kap, zeros, zeros, zeros, DT)
        if (s + 1) % 4 == 0:
            ph = dpsi(z); total += np.angle(np.exp(1j * (ph - prev))); prev = ph
    TL = np.where(np.abs(total) > 2 * np.pi, 2 * np.pi * T_MEAS / np.maximum(np.abs(total), 1e-12), np.nan)
    lobe = int(np.argmax(np.sum(np.isfinite(TL), axis=0)))
    T = TL[:, lobe]
    ok = np.isfinite(T)
    slope = np.polyfit(np.log(D_GRID[ok]), np.log(T[ok]), 1)[0] if ok.sum() >= 3 else np.nan
    return dict(x_fold=xf, d=D_GRID.tolist(), T=T.tolist(), slope=float(slope), lobe="AB"[lobe],
                T_lobes=TL.tolist())


def main(cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_SINGLE
    set_prl_style("pnas")
    res = {}; t_ = time.time()
    fig, ax = plt.subplots(figsize=(PNAS_SINGLE, 2.6))
    for c in cases:
        i, model = c.split(":"); r = beat_periods(int(i), model)
        if r is None:
            print(f"[snic] SCN{i} {model}: no fold"); continue
        res[c] = r
        ax.loglog(r["d"], r["T"], "o-", ms=3, lw=0.9, label=f"SCN{i} {model}, lobe {r['lobe']} (slope {r['slope']:.2f})")
        print(f"[snic] SCN{i} {model}: fold x_f = {r['x_fold']:.3f}, beating lobe {r['lobe']}; beat period (h) " +
              ", ".join(f"{d:.3g}: {T:.0f}" for d, T in zip(r["d"], r["T"])) + f" | log–log slope {r['slope']:.3f}",
              flush=True)
    d = np.array(D_GRID); ax.loglog(d, 300 * (d / d[-1]) ** -0.5, "k--", lw=0.7, label="∝ d$^{-1/2}$")
    ax.set_xlabel("distance below the fold d = 1 − x/x$_f$"); ax.set_ylabel("shell–core beat period (h)")
    ax.legend(frameon=False, fontsize=5.5); fig.tight_layout()
    models = sorted({c.split(":")[1] for c in cases})          # non-default model sets get their own files
    name = "snic_scaling" + ("" if set(models) <= {"tr", "base"} else "_" + "-".join(models))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(P.OUT, f"{name}.{ext}"), dpi=250)
    json.dump(res, open(os.path.join(P.OUT, f"{name}.json"), "w"), indent=1)
    print(f"[done] {time.time() - t_:.0f} s")


if __name__ == "__main__":
    arg = lambda k, d_: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d_
    main(arg("--cases", ",".join(CASES)).split(","))
