r"""
PyCoBi validation of the shell-locking transition of the four-ensemble SCN network (scn_coreshell4_dynamics)
============================================================================================================

Network: the fixed four-ensemble mixtures (core / shell × lobe A / B) and the fitted POST-WASHOUT coupling structure G
and lag α of model MODEL (scn_coreshell4_dynamics.reference), scaled by K (continuation parameter; x = K/κ_c):
    ż_m = (iΩ_m − Δ_m) z_m + ½ (H_e − H̄_e z_m²),   H_e = K e^{−iα} Σ_e' G[e, e'] Z_e',   Z_e' = Σ_{n∈e'} (w_n/p_e') z_n
TIME RESCALING: all rates are multiplied by TSCALE (τ = t / TSCALE h) so that no coefficient falls below ~1e-4 —
PyRates' Fortran line wrap splits scientific literals (e.g. 2.2e-5) at the exponent sign (known bug); bifurcation
points in K are unchanged, LC periods are converted back to hours; couplings below PRUNE × max(G) are dropped.
Reduced coordinates as scn_pycobi_bifurcation: the largest CORE component is pinned real and the frame co-rotates
with it (dimension 2M − 1); shells beating relative to the cores = limit cycles in this frame.

Per (slice, model), one Auto session in its own process (sequential): IVP settle on the locked state at
K = X_TOP · x_post · κ_c, equilibrium continuation DOWNWARD in K to X_BOT · κ_c (folds LP, Hopf HB, stability from the
analytical Jacobian), limit cycles from every HB (R_shell min / max). Compared with the brute-force sweep.

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_coreshell4_pycobi.py run [--cases 1:tr,2:tr,3:tr,1:base,...]
    ... figure [--models tr,base]
    --v3: fits on the v3 targets (scn_coreshell4 TAG _v3, e.g. --cases 1:wrwt,2:wrwt,3:wrwt), passed to each case
Output: data_paths.MPMF/circadian_data/coreshell4/pycobi/scn<i>_<model>.npy, scn_coreshell4_pycobi.{png,pdf}
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import subprocess, time
import numpy as np
import data_paths as dp

OUT = dp.ensure(dp.mpmf("circadian_data", "coreshell4", "pycobi"))
AUTO_DIR = "~/PycharmProjects/auto-07p"
CASES = [f"{i}:{m}" for m in ("tr", "base") for i in (1, 2, 3)]
X_TOP, X_BOT = 2.0, 1.5
T_SETTLE = 6000.0
CASE_TIMEOUT = 2400
FORT9_MAX = 2e9
LC_PERIOD_MAX = 2e4                       # h
TSCALE = 100.0
PRUNE = 1e-9


def _num(v):
    return f"{float(v):.12f}"


def network(i, model):
    import scn_coreshell4_dynamics as D
    r = D.reference([i], model)[i]; mix = r["mix"]
    w, Om, De, ce = (np.asarray(mix[k], float) for k in ("w", "Om", "De", "ens"))
    ce = ce.astype(int); pe = np.array([w[ce == e].sum() for e in range(4)])
    core = np.isin(ce, (0, 2)); pin = int(np.argmax(np.where(core, w, -1)))
    order = np.r_[pin, [m for m in range(w.size) if m != pin]]
    Omr = Om - Om[pin]
    return dict(w=w[order], Om=Omr[order], De=De[order], ens=ce[order], pe=pe, G=np.asarray(r["G"]),
                alpha=float(r["alpha"]), kc=float(r["kc"]), x_post=float(r["x_post"]))


def equations(net):
    w, ens, pe, a = (net[k] for k in ("w", "ens", "pe", "alpha"))
    Om, De = TSCALE * net["Om"], TSCALE * net["De"]
    G = TSCALE * np.where(np.abs(net["G"]) > PRUNE * np.abs(net["G"]).max(), net["G"], 0.0)
    M = w.size
    xs = [f"x{j}" for j in range(M)]; ys = ["0"] + [f"y{j}" for j in range(1, M)]
    Ze = []
    for e in range(4):
        idx = np.where(ens == e)[0]
        X = "(" + " + ".join(f"{_num(w[j] / pe[e])}*{xs[j]}" for j in idx) + ")"
        Yt = [f"{_num(w[j] / pe[e])}*{ys[j]}" for j in idx if j != 0]
        Ze.append((X, "(" + " + ".join(Yt) + ")" if Yt else "0"))
    ca, sa = _num(np.cos(a)), _num(np.sin(a))
    H = []
    for e in range(4):
        Sr = " + ".join(f"{_num(G[e, f])}*{Ze[f][0]}" for f in range(4) if G[e, f] != 0) or "0"
        Si = " + ".join(f"{_num(G[e, f])}*{Ze[f][1]}" for f in range(4) if G[e, f] != 0) or "0"
        H.append((f"(K*({ca}*({Sr}) + {sa}*({Si})))", f"(K*({ca}*({Si}) - {sa}*({Sr})))"))

    def F(m):
        x, y = xs[m], ys[m]; Hr, Hi = H[ens[m]]
        if m == 0:
            return (f"(-{_num(De[0])}*x0 + 0.5*({Hr} - x0^2*{Hr}))", f"({_num(Om[0])}*x0 + 0.5*({Hi} + x0^2*{Hi}))")
        return (f"(-{_num(De[m])}*{x} - ({_num(Om[m])})*{y} + 0.5*({Hr} - (({x}^2 - {y}^2)*{Hr} + 2*{x}*{y}*{Hi})))",
                f"(-{_num(De[m])}*{y} + ({_num(Om[m])})*{x} + 0.5*({Hi} - (2*{x}*{y}*{Hr} - ({x}^2 - {y}^2)*{Hi})))")
    re0, im0 = F(0); Orot = f"(({im0})/x0)"
    eqs = [f"d/dt * x0 = {re0}"]
    for m in range(1, M):
        re, im = F(m)
        eqs += [f"d/dt * x{m} = {re} + {Orot}*y{m}", f"d/dt * y{m} = {im} - {Orot}*x{m}"]
    return eqs


def state_names(M):
    return ["x0"] + [v for m in range(1, M) for v in (f"x{m}", f"y{m}")]


def ens_R(net, arr):
    """R per ensemble (4, n) and slice R from state arrays {name: values}."""
    w, ens, pe = net["w"], net["ens"], net["pe"]; M = w.size
    X = lambda sel, ww: sum(ww[m] * arr[f"x{m}"] for m in sel)
    Y = lambda sel, ww: sum(ww[m] * arr[f"y{m}"] for m in sel if m > 0)
    Re = []
    for e in range(4):
        sel = np.where(ens == e)[0]; ww = w / pe[e]
        Re.append(np.hypot(X(sel, ww), Y(sel, ww) if any(m > 0 for m in sel) else 0 * X(sel, ww)))
    allm = range(M)
    return np.array(Re), np.hypot(X(allm, w), Y(allm, w))


def run_case(i, model):
    from pycobi import ODESystem
    from pyrates import OperatorTemplate, NodeTemplate, CircuitTemplate, clear
    import scn_pycobi_bifurcation as PB
    os.chdir(dp.local_work("scn_coreshell4_pycobi"))
    t0 = time.time(); net = network(i, model); M = net["w"].size; tag = f"c4s{i}{model}"
    K_top = X_TOP * net["x_post"] * net["kc"]; K_bot = X_BOT * net["kc"]
    var = {"x0": "output(0.95)"}
    for m in range(1, M):
        var[f"x{m}"] = "variable(0.95)"; var[f"y{m}"] = "variable(0.0)"
    var["K"] = float(K_top)
    op = OperatorTemplate(name=f"{tag}_op", equations=equations(net), variables=var)
    circ = CircuitTemplate(name=tag, nodes={"p": NodeTemplate(name=f"{tag}_node", operators=[op])})
    ode = ODESystem.from_template(circ, auto_dir=AUTO_DIR, init_cont=False, analytical_jacobian=True,
                                  auto_constants=("ivp", "eq"))
    log = []
    ode.run(c="ivp", name="time", DS=1e-3, DSMIN=1e-9, DSMAX=1.0, NMX=500000, EPSL=1e-8, EPSU=1e-8, EPSS=1e-6,
            UZR={14: T_SETTLE / TSCALE}, STOP={"UZ1"})
    dsmax = (K_top - K_bot) / 300
    ode.run(origin="time", starting_point="UZ1", name="eq", c="eq", ICP="K", RL0=K_bot, RL1=K_top * 1.01,
            IPS=1, ILP=1, ISP=2, ISW=1, MXBF=0, STOP=["BP1"], NMX=8000, NPR=5, DS=-dsmax / 10, DSMIN=1e-12,
            DSMAX=dsmax, EPSL=1e-7, EPSU=1e-7, EPSS=1e-5, get_stability=True)
    s = ode.get_summary("eq")
    K = np.asarray(s[PB._col(s, "K")], float)
    arr = {n: np.asarray(s[PB._col(s, n)], float) for n in state_names(M)}
    Re, R = ens_R(net, arr)
    stab = np.asarray(s[("stability", "")]).astype(bool) if ("stability", "") in s.columns else np.ones(K.size, bool)
    bif = np.asarray(s[("bifurcation", "")]).astype(str)
    eq = dict(K=K, x=K / net["kc"], R=R, Re=Re, stable=stab, bif=bif)
    log.append(f"eq: {K.size} pts, x ∈ [{eq['x'].min():.2f}, {eq['x'].max():.2f}], LP at x = "
               f"{np.round(eq['x'][bif == 'LP'], 2)}, HB at x = {np.round(eq['x'][bif == 'HB'], 2)}")
    lcs = []
    for k in range(1, int(np.sum(bif == "HB")) + 1):
        nm = f"lc{k}"
        try:
            ode.run(origin="eq", starting_point=f"HB{k}", name=nm, c="eq", IPS=2, ISW=-1, ICP=["K", 11], NTST=400,
                    NCOL=4, ILP=1, ISP=2, NMX=8000, NPR=10, DS=1e-3, DSMIN=1e-12, DSMAX=dsmax * 20, EPSL=1e-7,
                    EPSU=1e-7, EPSS=1e-6, RL0=K_bot, RL1=K_top, UZSTOP={11: LC_PERIOD_MAX / TSCALE},
                    get_stability=True)
            sl = ode.get_summary(nm); Kl = np.asarray(sl[PB._col(sl, "K")], float)
            per = TSCALE * np.asarray(sl[PB._col(sl, "PAR(11)")], float)
            st = np.asarray(sl[("stability", "")]).astype(bool) if ("stability", "") in sl.columns else np.ones(Kl.size, bool)
            lcs.append(dict(x=Kl / net["kc"], period=per, stable=st, bif=np.asarray(sl[("bifurcation", "")]).astype(str)))
            log.append(f"{nm}: x ∈ [{lcs[-1]['x'].min():.2f}, {lcs[-1]['x'].max():.2f}], period ∈ "
                       f"[{np.nanmin(per):.0f}, {np.nanmax(per):.0f}] h, stable fraction {st.mean():.2f}")
        except Exception as e:
            log.append(f"{nm}: FAILED ({type(e).__name__}: {e})")
    ode.close_session(clear_files=True); clear(circ)
    np.save(os.path.join(OUT, f"scn{i}_{model}.npy"), dict(slice=i, model=model, net=net, eq=eq, lc=lcs, log=log),
            allow_pickle=True)
    print(f"[auto] SCN{i} {model} (M = {M}, dim {2 * M - 1}, x_post = {net['x_post']:.2f}; {time.time() - t0:.0f} s)\n   "
          + "\n   ".join(log), flush=True)


def run_all(cases):
    wd = dp.local_work("scn_coreshell4_pycobi")
    for c in cases:
        i, model = c.split(":")
        logf = os.path.join(wd, f"case_{i}{model}.log"); fh = open(logf, "w")
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "one", i, model]
                             + (["--v3"] if "--v3" in sys.argv else []),          # target/fit version → scn_coreshell4
                             stdout=fh, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        f9, t0, why = os.path.join(wd, "fort.9"), time.time(), ""
        while p.poll() is None:
            time.sleep(2)
            if time.time() - t0 > CASE_TIMEOUT:
                why = "timeout"
            elif os.path.exists(f9) and os.path.getsize(f9) > FORT9_MAX:
                why = "fort.9 runaway"
            if why:
                os.killpg(p.pid, 9); p.wait()
                if os.path.exists(f9):
                    os.remove(f9)
                break
        fh.close(); out = open(logf).read()
        lines = [l for l in out.splitlines() if l.startswith("[auto]") or l.startswith("   ")]
        print("\n".join(lines) if lines else f"[auto] SCN{i} {model}: FAILED {why}\n{out[-1500:]}", flush=True)


def figure(models=("tr", "base")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    set_prl_style("pnas")
    fig, ax = plt.subplots(len(models), 3, figsize=(PNAS_DOUBLE, 2.1 * len(models)), squeeze=False,
                           gridspec_kw=dict(hspace=0.5, wspace=0.3, left=0.08, right=0.98, top=0.93, bottom=0.1))
    for r_, model in enumerate(models):
        res_dyn = os.path.join(dp.mpmf("circadian_data", "coreshell4", f"dynamics_{model}"), "results.npy")
        dyn = np.load(res_dyn, allow_pickle=True).item() if os.path.exists(res_dyn) else {}
        for k, i in enumerate((1, 2, 3)):
            a = ax[r_, k]; f = os.path.join(OUT, f"scn{i}_{model}.npy")
            if i in dyn and "sweep" in dyn[i]:
                sw = dyn[i]["sweep"]
                a.plot(sw["x"], sw["R_ens"][:, 1], color="0.75", lw=2.5, label="sweep, shell A")
            if os.path.exists(f):
                d = np.load(f, allow_pickle=True).item(); eq = d["eq"]
                for e, col in ((0, "#08519c"), (1, "#e6550d"), (3, "#fdae6b")):
                    y = eq["Re"][e]
                    a.plot(np.where(eq["stable"], eq["x"], np.nan), y, color=col, lw=1.1)
                    a.plot(np.where(~eq["stable"], eq["x"], np.nan), y, color=col, lw=0.8, ls="--")
                for lab, mk in (("LP", "v"), ("HB", "o")):
                    m = eq["bif"] == lab
                    a.plot(eq["x"][m], eq["Re"][1][m], mk, color="k", ms=3.5, mfc="w")
                a.axvline(d["net"]["x_post"], color="#c0392b", ls="--", lw=0.9)
            a.set_xscale("log"); a.set_ylim(0, 1.02); a.set_title(f"SCN{i} ({model})", fontsize=7, fontweight="bold")
            a.set_xlabel("coupling scale x = κ/κ$_c$")
            if k == 0:
                a.set_ylabel("R (core A, shells)")
    ax[0, 0].legend(frameon=False, fontsize=5)
    sfx = "" if tuple(models) == ("tr", "base") else "_" + "-".join(models)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"scn_coreshell4_pycobi{sfx}.{ext}"), dpi=250)


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        run_case(int(sys.argv[2]), sys.argv[3])
    else:
        arg = lambda k, d_: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d_
        if "run" in sys.argv:
            run_all(arg("--cases", ",".join(CASES)).split(","))
        if "figure" in sys.argv:
            figure(tuple(arg("--models", "tr,base").split(",")))
