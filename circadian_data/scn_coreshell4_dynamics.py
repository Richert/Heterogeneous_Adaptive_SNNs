r"""
Dynamical consequences of the measured core/shell frequency distributions: four-ensemble mean field at the fitted
post-washout coupling (bifurcation in the coupling scale, entrainment with light to the CORE only, jet lag)
==================================================================================================================

Reference network (SCN_REVIEW.md §26): the four-ensemble model of scn_coreshell4 (core / shell × lobe A / B, fixed noise-
floor mixtures of the measured TTX frequencies) with the POST-WASHOUT coupling matrix G_post = f_post · G(K_cc, K_cs,
ε K_cs, K_ss) and lag α of the fit `MODEL` (default "tr"; sensitivity: "base"). The coupling is expressed by one scale
κ multiplying G_post: κ = 1 is the fitted network, κ_c the critical scale at which the incoherent state loses
stability (eigenvalues of the linearised OA equations), x = κ/κ_c the coupling relative to threshold (x_post = 1/κ_c).
SCN4/5 (couplings not identifiable): the median coupling STRUCTURE (K_cs/K_cc, K_ss/K_cc, ε) and the median x_post of
SCN1–3, with their own mixtures and α.

  sweep      x log-spaced in [X_MIN, X_FAC · x_post] (x_post = 5–76: the strong core coupling sets κ_c, the shells lock
             to the cores only far above it): states from a synchronised and a near-incoherent start (RK4, T_SET + T_MEAS h): mean / min /
             max of R (slice, cores, shells); incoherent | stationary | limit cycle | bistable
  entrain    light I(t) = F · ½ [1 + tanh(β sin θ_d)/tanh β] (β = 4.2) added to the input of the CORE components only
             (retinorecipient core), θ_d = ω_f t; grid (f_d, F) at x ∈ X_ENTRAIN = (1.2, x_mid, x_post) (x_mid geometric
             mean): an ensemble is LOCKED if the phase-locking value of arg Z_e − θ_d over the last T_MEAS_E h ≥ PLV_LOCK;
             class: all locked | cores only | none
  jetlag     entrained at f_d = 1 c/d, F = F_JET, x = x_post; instantaneous shift of θ_d by Δ ∈ SHIFTS h (> 0 east /
             advance); phase error ψ_e of each ensemble from the DAILY (24-h moving) average of Z_e e^{−iθ_d} (the hourly
             phase ripples by ~±1 h within the light cycle), relative to the same daily average before the shift;
             re-entrainment time = first day after which |ψ_e| < 1 h for good (NaN: not within T_JET); minimum slice R
  figure     per slice: (1) R vs x (sweep), (2) entrainment classes at x_post, (3) jet-lag phase errors (8 h east)

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_coreshell4_dynamics.py ref sweep entrain jetlag figure
        [--slices 1,2,3,4,5] [--model tr] [--procs 8]
    --v3: use the fits on the v3 targets (scn_coreshell4 TAG _v3), e.g. --v3 --model wrwt --slices 1,2,3
Output: data_paths.MPMF/circadian_data/coreshell4/dynamics_<model>/
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
from multiprocessing import Pool
import data_paths as dp
import scn_coreshell4 as C4

CPD = 24 / (2 * np.pi)
DT = 0.5
X_MIN, X_FAC = 0.5, 2.0
N_X = 161
T_SET, T_MEAS = 3000.0, 1000.0
BETA = 4.2
FD_GRID = np.linspace(0.75, 1.25, 31)
F_GRID = np.linspace(0.0, 0.15, 31)
T_SET_E, T_MEAS_E = 150 * 24.0, 40 * 24.0
PLV_LOCK = 0.9
F_JET = 0.06
SHIFTS = (-8, -4, 4, 8, 12)
T_JET = 60 * 24.0
CORE = np.array([True, False, True, False])


# ─── reference network ───────────────────────────────────────────────────────────────────────────
def fitted(i, model):
    return np.load(os.path.join(C4.OUT, f"scn{i}_{model}{C4.TAG}_fit.npy"), allow_pickle=True).item()["params"]


def lin_matrix(mix, G, alpha):
    """Linearisation of the OA equations about z = 0: A = diag(iΩ − Δ) + ½ e^{−iα} C, C_mn = G[e(m), e(n)] w_n / p_e(n)."""
    ce, w, pe = mix["ens"], mix["w"], mix["p"]
    Cm = G[ce][:, ce] * (w / pe[ce])[None]
    return np.diag(1j * mix["Om"] - mix["De"]), 0.5 * np.exp(-1j * alpha) * Cm


def kappa_c(mix, G, alpha):
    A0, B = lin_matrix(mix, G, alpha)
    grow = lambda k: np.linalg.eigvals(A0 + k * B).real.max()
    lo, hi = 0.0, 1.0
    while grow(hi) < 0:
        hi *= 2
        if hi > 1e6:
            return np.inf
    for _ in range(60):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if grow(mid) < 0 else (lo, mid)
    return hi


def reference(slices, model):
    ref = {}
    for i in (1, 2, 3):
        p = fitted(i, model); mix = C4.context(i)[2]
        G = C4.coupling_matrix(p) * p["f_post"]; kc = kappa_c(mix, G, p["alpha"])
        ref[i] = dict(G=G, alpha=p["alpha"], kc=kc, x_post=1 / kc,
                      ratios=dict(cs=p["K_cs"] / p["K_cc"], ss=p["K_ss"] / p["K_cc"], eps=p["eps"]))
    med = {k: float(np.median([ref[i]["ratios"][k] for i in (1, 2, 3)])) for k in ("cs", "ss", "eps")}
    x_med = float(np.median([ref[i]["x_post"] for i in (1, 2, 3)]))
    out = {}
    for i in slices:
        mix = C4.context(i)[2]
        if i in (1, 2, 3):
            r = ref[i]; src = "fit"
        else:
            p = fitted(i, model)
            G1 = C4.coupling_matrix(dict(K_cc=1.0, K_cs=med["cs"], K_ss=med["ss"], eps=med["eps"]))
            kc1 = kappa_c(mix, G1, p["alpha"]); G = G1 * kc1 * x_med
            r = dict(G=G, alpha=p["alpha"], kc=1 / x_med, x_post=x_med, ratios=med); src = "median SCN1–3"
        out[i] = dict(r, mix=mix, source=src)
        print(f"[ref {model}] SCN{i} ({src}): x_post = {r['x_post']:.2f} | post-washout K (rad/h): K_cc "
              f"{2 * r['G'][0, 0]:.3g}, K_cs {r['G'][1, 0]:.3g}, K_sc {r['G'][0, 1]:.3g}, K_ss {r['G'][1, 1]:.3g}",
              flush=True)
    return out


# ─── vectorised mean field ───────────────────────────────────────────────────────────────────────
def make_rhs(mix, G, alpha):
    ce, w, pe = mix["ens"], mix["w"], mix["p"]
    Wt = np.zeros((ce.size, 4)); Wt[np.arange(ce.size), ce] = w / pe[ce]
    lin = 1j * mix["Om"] - mix["De"]; Ge = G[ce] * np.exp(-1j * alpha)             # (M, 4)
    core_c = CORE[ce].astype(float)

    def rhs(z, kap, I):
        H = kap[:, None] * ((z @ Wt) @ Ge.T) + I[:, None] * core_c[None]
        return lin[None] * z + 0.5 * (H - np.conj(H) * z * z)
    return rhs, Wt


def rk4(rhs, z, kap, I0, Ih, I1, dt):
    k1 = rhs(z, kap, I0); k2 = rhs(z + 0.5 * dt * k1, kap, Ih); k3 = rhs(z + 0.5 * dt * k2, kap, Ih)
    k4 = rhs(z + dt * k3, kap, I1)
    return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def light(F, th):
    return F * 0.5 * (1 + np.tanh(BETA * np.sin(th)) / np.tanh(BETA))


# ─── analyses ────────────────────────────────────────────────────────────────────────────────────
def sweep(r):
    mix = r["mix"]; rhs, Wt = make_rhs(mix, r["G"], r["alpha"])
    xs = np.geomspace(X_MIN, X_FAC * max(r["x_post"], 2.0), N_X); kap = xs * r["kc"]; B = xs.size; M = mix["Om"].size
    out = {}
    rng = np.random.default_rng(0); zeros = np.zeros(B)
    for lab, z0 in (("sync", np.ones((B, M), complex)),
                    ("incoh", 1e-3 * np.exp(2j * np.pi * rng.uniform(size=(B, M))))):
        z = z0.copy()
        for _ in range(int(T_SET / DT)):
            z = rk4(rhs, z, kap, zeros, zeros, zeros, DT)
        Rs, Re = [], []
        for _ in range(int(T_MEAS / DT)):
            z = rk4(rhs, z, kap, zeros, zeros, zeros, DT)
            Rs.append(np.abs(z @ mix["w"])); Re.append(np.abs(z @ Wt))
        Rs = np.array(Rs); Re = np.array(Re)
        out[lab] = dict(mean=Rs.mean(0), min=Rs.min(0), max=Rs.max(0), ens=Re.mean(0))
    a, b = out["sync"], out["incoh"]
    cls = np.where(a["mean"] < 0.02, 0, np.where(a["max"] - a["min"] > 0.01, 2, 1))
    cls = np.where(np.abs(a["mean"] - b["mean"]) > 0.05, 3, cls)
    return dict(x=xs, cls=cls, R=a["mean"], Rmin=a["min"], Rmax=a["max"], R_incoh=b["mean"], R_ens=a["ens"])


def entrain_map(args):
    r, x = args
    mix = r["mix"]; rhs, Wt = make_rhs(mix, r["G"], r["alpha"])
    FF, FD = np.meshgrid(F_GRID, FD_GRID, indexing="ij"); F = FF.ravel(); wf = FD.ravel() / CPD
    B = F.size; kap = np.full(B, x * r["kc"])
    z = np.ones((B, mix["Om"].size), complex); t = 0.0
    for _ in range(int(T_SET_E / DT)):
        z = rk4(rhs, z, kap, light(F, wf * t), light(F, wf * (t + DT / 2)), light(F, wf * (t + DT)), DT); t += DT
    acc = np.zeros((B, 4), complex); n = 0; sub = int(round(1 / DT))
    for s in range(int(T_MEAS_E / DT)):
        z = rk4(rhs, z, kap, light(F, wf * t), light(F, wf * (t + DT / 2)), light(F, wf * (t + DT)), DT); t += DT
        if (s + 1) % sub == 0:
            Ze = z @ Wt; acc += Ze / np.maximum(np.abs(Ze), 1e-12) * np.exp(-1j * wf * t)[:, None]; n += 1
    plv = (np.abs(acc) / n).reshape(FF.shape + (4,))
    lock = plv >= PLV_LOCK
    cls = np.where(lock.all(-1), 2, np.where(lock[..., CORE].all(-1), 1, 0))
    return x, plv, cls


def jetlag(r):
    mix = r["mix"]; rhs, Wt = make_rhs(mix, r["G"], r["alpha"])
    wf = 1.0 / CPD; S = np.array(SHIFTS, float); B = S.size; kap = np.full(B, r["x_post"] * r["kc"])
    Fv = np.full(B, F_JET); z = np.ones((B, mix["Om"].size), complex); t = 0.0
    for _ in range(int(T_SET_E / DT)):
        z = rk4(rhs, z, kap, light(Fv, wf * t), light(Fv, wf * (t + DT / 2)), light(Fv, wf * (t + DT)), DT); t += DT
    acc = np.zeros((B, 4), complex)
    for s in range(int(24 / DT)):                                         # daily-averaged reference phase
        z = rk4(rhs, z, kap, light(Fv, wf * t), light(Fv, wf * (t + DT / 2)), light(Fv, wf * (t + DT)), DT); t += DT
        acc += (z @ Wt) * np.exp(-1j * wf * t)
    ref_ph = np.angle(acc)
    sh = S * 2 * np.pi / 24; t0 = t; rec = []
    for s in range(int(T_JET / DT)):
        th = lambda tt: wf * tt + sh
        z = rk4(rhs, z, kap, light(Fv, th(t)), light(Fv, th(t + DT / 2)), light(Fv, th(t + DT)), DT); t += DT
        if (s + 1) % int(round(1 / DT)) == 0:
            rec.append((t - t0, (z @ Wt) * np.exp(-1j * (wf * t + sh))[:, None], np.abs(z @ mix["w"])))
    tt = np.array([q[0] for q in rec]); X = np.array([q[1] for q in rec]); Rsl = np.array([q[2] for q in rec])
    cs = np.cumsum(np.concatenate([np.zeros((1,) + X.shape[1:]), X]), axis=0)
    Xd = (cs[24:] - cs[:-24]) / 24                                          # 24-h moving average (complex)
    td = tt[23:]
    dpsi = np.angle(Xd * np.exp(-1j * ref_ph)[None]) * 24 / (2 * np.pi)
    rt = np.full((B, 4), np.nan)
    for b in range(B):
        for e in range(4):
            bad = np.where(np.abs(dpsi[:, b, e]) >= 1.0)[0]
            if not bad.size:
                rt[b, e] = 0.0
            elif bad[-1] + 1 < td.size:
                rt[b, e] = td[bad[-1] + 1] / 24
    return dict(t=td, dpsi=dpsi, R=Rsl, re_days=rt, Rmin=Rsl.min(0))


# ─── driver ──────────────────────────────────────────────────────────────────────────────────────
def main(slices, model, steps, procs):
    out_dir = dp.ensure(os.path.join(C4.OUT, f"dynamics_{model}"))
    ref = reference(slices, model)
    summ = {str(i): dict(source=ref[i]["source"], x_post=ref[i]["x_post"], kc=ref[i]["kc"],
                         G_post=ref[i]["G"].tolist(), alpha=ref[i]["alpha"]) for i in slices}
    res = {}
    if "sweep" in steps:
        t_ = time.time()
        for i in slices:
            s = sweep(ref[i]); res.setdefault(i, {})["sweep"] = s
            lc = s["x"][s["cls"] == 2]; bi = s["x"][s["cls"] == 3]
            summ[str(i)]["sweep"] = dict(R_at_post=float(np.interp(ref[i]["x_post"], s["x"], s["R"])),
                                         lc=[float(lc.min()), float(lc.max())] if lc.size else None,
                                         bistable=[float(bi.min()), float(bi.max())] if bi.size else None)
            print(f"[sweep {model}] SCN{i}: R(x_post) {summ[str(i)]['sweep']['R_at_post']:.2f} | limit cycle "
                  f"{summ[str(i)]['sweep']['lc']} | bistable {summ[str(i)]['sweep']['bistable']}", flush=True)
        print(f"[sweep] {time.time() - t_:.0f} s", flush=True)
    if "entrain" in steps:
        t_ = time.time(); jobs = []
        for i in slices:
            xp = ref[i]["x_post"]
            for x in (1.2, float(np.sqrt(1.2 * max(xp, 1.2))), xp):
                jobs.append((i, x))
        with Pool(procs) as pool:
            R = pool.map(entrain_map, [(ref[i], x) for i, x in jobs], chunksize=1)
        for (i, x), (_, plv, cls) in zip(jobs, R):
            res.setdefault(i, {}).setdefault("entrain", []).append((x, plv, cls))
            area = lambda c: float(np.mean(cls == c))
            summ[str(i)].setdefault("entrain", []).append(dict(x=x, frac_all=area(2), frac_core_only=area(1)))
            print(f"[entrain {model}] SCN{i} x = {x:.2f}: all locked {area(2):.0%}, cores only {area(1):.0%} of the "
                  f"(f_d, F) grid", flush=True)
        print(f"[entrain] {time.time() - t_:.0f} s", flush=True)
    if "jetlag" in steps:
        t_ = time.time()
        for i in slices:
            j = jetlag(ref[i]); res.setdefault(i, {})["jetlag"] = j
            summ[str(i)]["jetlag"] = {str(s): dict(re_days=j["re_days"][k].tolist(), Rmin=float(j["Rmin"][k]))
                                      for k, s in enumerate(SHIFTS)}
            print(f"[jetlag {model}] SCN{i}: " + " | ".join(
                f"{s:+d} h: core {np.nanmax(j['re_days'][k, CORE]):.1f} d, shell {np.nanmax(j['re_days'][k, ~CORE]):.1f} d,"
                f" R_min {j['Rmin'][k]:.2f}" for k, s in enumerate(SHIFTS)), flush=True)
        print(f"[jetlag] {time.time() - t_:.0f} s", flush=True)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=float)
    np.save(os.path.join(out_dir, "results.npy"), res, allow_pickle=True)
    if "figure" in steps:
        figure(slices, ref, res, out_dir, model)


def figure(slices, ref, res, out_dir, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.gridspec import GridSpec
    from prl_style import set_prl_style, PNAS_DOUBLE, pnas_panel_label
    set_prl_style("pnas")
    n = len(slices)
    fig = plt.figure(figsize=(PNAS_DOUBLE, 7.4))
    gs = GridSpec(4, 1, figure=fig, height_ratios=(1, 1, 1, 1.05), hspace=0.62, left=0.075, right=0.98, top=0.95,
                  bottom=0.065)
    rows = [gs[r].subgridspec(1, n, wspace=0.32) for r in range(3)]
    r4 = gs[3].subgridspec(1, 3, wspace=0.35, width_ratios=(1.2, 1.2, 1))
    cmap = ListedColormap(["#f0f0f0", "#9ecae1", "#08519c"])
    EC = {0: ("#08519c", "-", "core A"), 1: ("#e6550d", "-", "shell A"), 2: ("#6baed6", "--", "core B"),
          3: ("#fdae6b", "--", "shell B")}
    for k, i in enumerate(slices):
        r = res.get(i, {}); xp = ref[i]["x_post"]
        a = fig.add_subplot(rows[0][k])
        if "sweep" in r:
            sw = r["sweep"]; lx = np.log(sw["x"]); hw = 0.5 * np.mean(np.diff(lx))
            for c_, col in ((2, "#fdd0a2"), (3, "#dadaeb")):
                for xv in lx[sw["cls"] == c_]:
                    a.axvspan(np.exp(xv - hw), np.exp(xv + hw), color=col, lw=0)
            a.plot(sw["x"], sw["R"], "k-", lw=1.1, label="slice")
            for e in range(4):
                a.plot(sw["x"], sw["R_ens"][:, e], color=EC[e][0], ls=EC[e][1], lw=0.8, label=EC[e][2])
            a.axvline(1, color="0.5", ls=":", lw=0.6); a.axvline(xp, color="#c0392b", ls="--", lw=0.9)
            a.set_xscale("log"); a.set_ylim(0, 1.02); a.set_xlabel("coupling scale x = κ/κ$_c$")
        a.set_title(f"SCN{i}" + (" (median coupling)" if ref[i]["source"] != "fit" else ""), fontweight="bold",
                    fontsize=6.5)
        if k == 0:
            a.set_ylabel("R"); pnas_panel_label(a, "A", dx=-22)
            a.legend(frameon=False, fontsize=4.8, loc="lower right", handlelength=1.2)
        a = fig.add_subplot(rows[1][k])
        if "entrain" in r:
            x, plv, cls = r["entrain"][-1]
            a.imshow(cls, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5,
                     extent=(FD_GRID[0], FD_GRID[-1], F_GRID[0], F_GRID[-1]))
            a.set_xlabel("driving frequency (c/d)"); a.set_title(f"x = x$_{{post}}$ = {x:.1f}", fontsize=6)
        if k == 0:
            a.set_ylabel("light F (rad/h)"); pnas_panel_label(a, "B", dx=-22)
            a.legend(handles=[Patch(color="#08519c", label="all locked"), Patch(color="#9ecae1", label="cores only"),
                              Patch(color="#f0f0f0", label="none")], frameon=False, fontsize=4.8, loc="upper left")
        a = fig.add_subplot(rows[2][k])
        if "jetlag" in r:
            j = r["jetlag"]; b = SHIFTS.index(8)
            for e in range(4):
                a.plot(j["t"] / 24, j["dpsi"][:, b, e], color=EC[e][0], ls=EC[e][1], lw=0.9)
            a.axhline(0, color="0.5", lw=0.5); a.axhspan(-1, 1, color="0.92", lw=0)
            a.set_ylim(-12, 12); a.set_xlabel("days after 8-h east shift")
        if k == 0:
            a.set_ylabel("daily phase error (h)"); pnas_panel_label(a, "C", dx=-22)
    a1 = fig.add_subplot(r4[0]); a2 = fig.add_subplot(r4[1]); a3 = fig.add_subplot(r4[2])
    cols = plt.get_cmap("viridis")(np.linspace(0, 0.85, n))
    for k, i in enumerate(slices):
        j = res.get(i, {}).get("jetlag")
        if j is None:
            continue
        core = np.nanmax(j["re_days"][:, CORE], axis=1); shell = np.nanmax(j["re_days"][:, ~CORE], axis=1)
        a1.plot(SHIFTS, core, "o-", color=cols[k], ms=2.5, lw=0.9, label=f"SCN{i}")
        a2.plot(SHIFTS, shell, "o--", color=cols[k], ms=2.5, lw=0.9)
        a3.plot(SHIFTS, j["Rmin"], "o-", color=cols[k], ms=2.5, lw=0.9)
    for a_, t_ in ((a1, "cores"), (a2, "shells")):
        a_.set_xlabel("shift (h; > 0 east)"); a_.set_ylabel(f"re-entrainment, {t_} (d)"); a_.set_ylim(0, None)
        a_.axvline(0, color="0.6", lw=0.5)
    a1.legend(frameon=False, fontsize=5, ncol=2); pnas_panel_label(a1, "D", dx=-22)
    a3.set_xlabel("shift (h; > 0 east)"); a3.set_ylabel("minimum slice R"); a3.set_ylim(0, 1)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"scn_coreshell4_dynamics.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    steps = [s for s in ("sweep", "entrain", "jetlag", "figure") if s in sys.argv]
    main(arg("--slices", [1, 2, 3, 4, 5], lambda s_: [int(v) for v in s_.split(",")]), arg("--model", "tr"),
         steps, arg("--procs", os.cpu_count(), int))
