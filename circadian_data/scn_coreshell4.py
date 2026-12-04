r"""
Four-ensemble (core / shell × left / right lobe) Lorentzian-mixture mean field of the SCN slices
================================================================================================

Ensembles e ∈ {core A, shell A, core B, shell B}: the mirror-symmetric planar (or offset-radial) core/shell split of
scn_coreshell_geometry (shell = the faster, sparsely connected group), applied per lobe. Each ensemble has its own FIXED
noise-floor Lorentzian mixture of its cells' TTX frequencies (epoch-wise peaks with cycle-slip handling, naive fit,
scn_deconvolution.fit_mixture) — no width factors, no noise term: the frequency distributions are the primary result
(scn_frequency_figure, scn_core_shell_geometry) and only the COUPLING is fitted here.

    ż_m = (iΩ_m − Δ_m − γ_tr(t)) z_m + ½ (H_e − H̄_e z_m²)
    H_core,L  = ρ(t) e^{−iα} [ K_cc · ½ (Z_core,A + Z_core,B) + ε K_cs Z_shell,L ]
    H_shell,L = ρ(t) e^{−iα} [ K_cs Z_core,L + K_ss Z_shell,L ]
  Literature (SCN_REVIEW.md): dense core → shell projection (K_cs), sparse shell → core (ε K_cs, ε ∈ [0, EPS_MAX]),
  dense within-core coupling incl. the symmetric left–right core–core link (same K_cc), weaker within-shell coupling
  (K_ss); no gap-junction term (weak, and dye coupling is reduced by TTX). All synaptic coupling is TTX-SENSITIVE
  through ONE multiplier ρ(t) (user's time course): 1 before TTX | f_ttx (residual coupling = imperfect block) |
  linear ramp to f_wash from the recovery onset t_rec = t_ttx + 24 h + u_rec (t_wash − t_ttx − 24 h) to washout |
  relaxation from f_wash to f_post with τ_post = TAU_POST after washout.
Models: "base" (9 parameters: K_cc, K_cs, K_ss, ε, α, f_ttx, u_rec, f_wash, f_post);
        "tr" = base + a TTX-onset dephasing transient γ_tr(t) = g_tr e^{−(t − t_ttx)/τ_tr} (t ≥ t_ttx), shared by all
        components (11 parameters) — an explicitly labelled extra TTX effect, used only if base fails;
        "trl" = tr + λ, lobe-specific TTX block f_ttx,A/B = f_ttx λ^{∓1/2} (12 parameters; SCN_REVIEW §32);
        "wr" (2026-12-01, SCN_REVIEW §34) = washout reset: no recovery ramp, no rebound (ρ: 1 | f_ttx | → f_post), a
        transient SLICE-WIDE coupling K_w e^{−(t − t_wash)/τ_w} on the slice mean field (reaches cores and shells),
        and the onset transient (11 parameters, as tr); "wrr" = tr + K_w, τ_w (13).
        "wrn" (2026-12-02, SCN_REVIEW §37) = wr fitted to the FINITE-N observable c_e √(|Z_e|² + (1 − |Z_e|²)/n_e)
        (expected coherence of n_e cells drawn from an ensemble with mean field Z_e; the shells have 21–48 cells);
        "wrw" = wrn + one DEPHASING FACTOR s_e per ensemble (s_cA, s_sA, s_cB, s_sB ∈ [0.05, 3]) scaling the widths
        of that ensemble's mixture components, Δ_m → s_e Δ_m (centres and weights stay fixed by the period sample).
        Under TTX the ensembles are uncoupled, so s_e Δ_e is the decay rate of R_e: s_e < 1 = narrower than the
        error-inflated measured spread; s_e > 1 = dephasing beyond the measured spread (phase noise, which acts as
        extra width under OA, or a low finite-N draw). 15 parameters. wrn/wrw starts are seeded from the wr fit.
        "wrwt" (SCN_REVIEW §40) = wrw with the factors active ONLY under TTX (measured widths before TTX and after
        washout; §39: s_e > 1 are a TTX-specific dephasing, not intrinsic widths). Seeded from the wrw fit.
        "wrl" (SCN_REVIEW §40) = wrn + λ: LOBE-SPECIFIC TTX block f_ttx,A/B = f_ttx λ^{∓1/2} (as trl, on the wr
        time course: each lobe relaxes from its own block level to f_post after washout); measured widths
        throughout, 12 parameters. §40: in SCN1, lobe B stays more coherent than its own frequencies predict.
        Seeded from wrn (λ = 1).
        "wrwth" (SCN_REVIEW §43) = wrwt fitted WITHOUT the post-washout core–shell phase term ("fix:hold=1"): a
        held-out test of the shell-locking distance — the post-washout shell drift (§34 κ/Δω) is then not fitted.
        Half the starts reuse wrwt's TTX/washout-kick parameters with ALL couplings drawn fresh (SEED_FRESH), half generic.
--v3: targets whose per-cell phases never cross a treatment change (scn_targets.build_v3; the default targets
interpolate from the last TTX peak to the first post-washout peak, which fakes a coherence rise before washout) with a
phase-coverage mask around washout; cached as scn<i>_target4_v3.npz, fits saved with tag _v3.

Targets (cached, coreshell4/scn<i>_target4.npz): R(t) of the four ensembles and of the slice, the core–shell phase
difference per lobe, measurement ceilings c_e(t) per ensemble (perfectly synchronised synthetic traces through the same
pipeline, as scn_targets), the mask of scn_targets. Loss over the mask: ½ [cell-count-weighted mean of the squared
errors of c_e|Z_e| − R_e over the four ensembles (v2: small, noisy shells count less) + the slice error] + the
sampling-error-weighted core–shell phase term per lobe (as scn_coreshell_model) + the collective-frequency term of
scn_model_fit. Reported per fit: the PRE-TTX coupling matrix K and the POST-washout matrix f_post·K, and their range
over all starts within NEAR of the best loss (stability of the couplings used downstream).

    PATH="$HOME/conda/envs/pycobi/bin:$PATH" python scn_coreshell4.py targets time fit figure [--slices 1,2,3,4,5]
        [--models base,tr] [--starts 32] [--procs 64]
    Anatomy-first split pilot (2026-12-03): ... --v3 ceil --slices 1,2,3 (once), then per partition
        ... --v3 --split <name> targets fit loglik --models wrwt --slices 1,2,3 --starts 8
    (partitions from scn_core_ellipse.py pilot; outputs in coreshell4/splits/<name>/; loglik = split-invariant
    per-cell phase log-likelihood of the fit, cell_loglik)
Output: data_paths.MPMF/circadian_data/coreshell4/
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "shared")]
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
import data_paths as dp
import scn_common as S
import scn_targets as TG
import scn_epoch_processing as EP
import scn_model_fit as F
import scn_lmmf_sim as SIM

OUT = dp.ensure(os.path.join(S.OUT, "coreshell4"))
ENS = ("core A", "shell A", "core B", "shell B")
DT = 0.5
TAU_POST = 2.0
EPS_MAX = 1.0                             # v2 (2026-11-25): 0.3 → 1 (ε ran to 0.3 in SCN3–5)
TAG = "_v2"                               # v2: cell-count-weighted ensemble errors, ε ≤ 1, near-optimum spread
# v3 (2026-12-01, --v3): targets whose phases never cross a treatment change (scn_targets.build_v3) and a
# phase-coverage mask around washout instead of ±24 h; fits saved with tag _v3 (v2 files untouched)
V3 = "--v3" in sys.argv
TVER = "_v3" if V3 else ""
if V3:
    TAG = "_v3"


# SPLIT (2026-12-03, step 2 of the anatomy-first core/shell split, scn_core_ellipse.py pilot): --split <name> takes
# the four ensembles from core_ellipse/pilot/scn<i>_<name>.npz (ens = 2·nucleus + shell, nucleus 0 = LEFT in the
# dorsal-up display frame, so "A" = left, "B" = right); targets, mixtures, fits and scores go to coreshell4/splits/<name>/.
# Fits are seeded from the default-split fit of the same model (lobe-specific factors mapped A/B → left/right).
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else None
OUTS = dp.ensure(os.path.join(OUT, "splits", SPLIT)) if SPLIT else OUT


def tgload(i):
    return TG.load(i, version=TVER)


def lobeA_side(i):
    """Display side (0 = left, 1 = right) of scn_common.lobes' lobe A (scn_core_ellipse outlines)."""
    return int(json.load(open(os.path.join(S.OUT, "core_ellipse", "outlines.json")))[str(i)]["lobeA_side"])
NEAR = 0.05                               # starts within 5 % of the best loss define the near-optimal set
SIG_R = 0.05
SIG0 = 0.5 * 2 * np.pi / 24
PSI_RMIN = 0.3
CPD = 24 / (2 * np.pi)
PAR = dict(K_cc=(1e-3, 5.0, "log"), K_cs=(1e-3, 5.0, "log"), K_ss=(1e-4, 5.0, "log"), eps=(0.0, EPS_MAX, "lin"),
           alpha=(-0.6, 0.6, "lin"), f_ttx=(1e-4, 1.0, "log"), u_rec=(0.0, 1.0, "lin"), f_wash=(0.02, 5.0, "log"),
           f_post=(0.02, 10.0, "log"), g_tr=(1e-5, 0.3, "log"), tau_tr=(1.0, 72.0, "log"),
           beta=(0.3, 10.0, "log"), P0=(0.0, 0.5, "lin"), lag=(0.0, 48.0, "lin"), lam=(1e-2, 1e2, "log"),
           K_w=(1e-3, 20.0, "log"), tau_w=(1.0, 96.0, "log"),
           s_cA=(0.05, 3.0, "log"), s_sA=(0.05, 3.0, "log"), s_cB=(0.05, 3.0, "log"), s_sB=(0.05, 3.0, "log"))
BASE = ("K_cc", "K_cs", "K_ss", "eps", "alpha", "f_ttx", "u_rec", "f_wash", "f_post")
# PROXY-DRIVEN coupling (2026-11-30): ρ(t) = max((P(t + lag) − P0) / (1 − P0), RHO_MIN)^β, P = the slice's median
# noise-corrected relative single-cell envelope (scn_coupling_proxy; 1 before TTX). Replaces f_ttx, u_rec, f_wash, f_post.
PX = ("K_cc", "K_cs", "K_ss", "eps", "alpha", "beta", "P0", "lag")
BETA_GRID = (1.5, 2.0, 3.0, 4.0, 6.0)                       # shared-β profile: β fixed, the rest fitted per slice
RHO_MIN = 1e-4
# LOBE-SPECIFIC TTX block (2026-11-30, trl = tr + λ): residual coupling under TTX f_ttx,A = f_ttx/√λ, f_ttx,B = f_ttx·√λ;
# each lobe ramps from its own block level to the shared f_wash; pre-TTX and post-washout coupling are shared.
# WASHOUT RESET (2026-12-01, SCN_REVIEW §34): after washout every cell (cores AND shells) collapses onto the slice's
# mean phase within one cycle, then relaxes; modelled as a transient slice-wide coupling K_w e^{−(t − t_wash)/τ_w} on
# the slice mean field. wr: no recovery ramp and no rebound (ρ = 1 | f_ttx | → f_post with TAU_POST), + K_w, τ_w and
# the onset transient (11 parameters, as tr); wrr: tr's ramp/rebound course + K_w, τ_w (13).
WR = ("K_cc", "K_cs", "K_ss", "eps", "alpha", "f_ttx", "f_post", "K_w", "tau_w", "g_tr", "tau_tr")
# PER-ENSEMBLE DEPHASING (2026-12-02, SCN_REVIEW §37): "fix:fn=1" switches the loss to the finite-N observable;
# s_e scales the component widths of ensemble e (order of ENS: core A, shell A, core B, shell B)
WS = ("s_cA", "s_sA", "s_cB", "s_sB")
MODELS = dict(base=BASE, tr=BASE + ("g_tr", "tau_tr"), trl=BASE + ("g_tr", "tau_tr", "lam"), px=PX,
              pxtr=PX + ("g_tr", "tau_tr"), wr=WR, wrr=BASE + ("g_tr", "tau_tr", "K_w", "tau_w"),
              wrn=WR + ("fix:fn=1",), wrw=WR + WS + ("fix:fn=1",), wrwt=WR + WS + ("fix:fn=1", "fix:wttx=1"),
              wrl=WR + ("lam", "fix:fn=1"),
              wrwth=WR + WS + ("fix:fn=1", "fix:wttx=1", "fix:hold=1"))
# wrwt (2026-12-02, SCN_REVIEW §39–40): the factors act ONLY during TTX (t_ttx ≤ t < t_wash); before TTX and after
# washout the ensembles keep their measured widths. §39: s_e > 1 are not static intrinsic widths but a TTX-specific
# dephasing, so the coupled epochs (and the couplings used downstream) should see the measured widths.
# Seeds: half of the starts are perturbations of the first model's fit; later models contribute only the factors WS.
SEED_FROM = dict(wrn=("wr",), wrw=("wr",), wrwt=("wrw",),   # wrwt: the wrw optimum is the better seed (smoke test)
                 wrl=("wrn",), wrwth=("wrwt",))
# keys drawn FRESH (around START, as the generic starts) in every seeded start: wrwth must not inherit the coupling
# that wrwt fitted with the post-washout phase term (only the TTX / washout-kick parameters are reused)
SEED_FRESH = dict(wrwth=("K_cc", "K_cs", "K_ss", "eps", "alpha", "f_post"))
for _b in BETA_GRID:
    MODELS[f"pxtr_b{_b:g}"] = tuple(k for k in PX if k != "beta") + ("g_tr", "tau_tr", f"fix:beta={_b:g}")
START = dict(K_cc=0.3, K_cs=0.15, K_ss=0.05, eps=0.05, alpha=0.0, f_ttx=0.05, u_rec=0.8, f_wash=1.5, f_post=0.8,
             g_tr=0.01, tau_tr=12.0, beta=2.5, P0=0.1, lag=6.0, lam=1.0, K_w=0.5, tau_w=12.0,
             s_cA=1.0, s_sA=1.0, s_cB=1.0, s_sB=1.0)
_PROXY = {}


def proxy(i):
    """Hourly slice-median relative envelope P(t) of slice i (scn_coupling_proxy)."""
    if i not in _PROXY:
        st = np.load(os.path.join(S.OUT, "coupling_proxy", "proxy.npy"), allow_pickle=True).item()
        _PROXY[i] = np.asarray(st[i]["P_all"], float)
    return _PROXY[i]


def free_keys(keys):
    return [k for k in keys if not k.startswith("fix:")]


# ─── ensembles, mixtures, targets ────────────────────────────────────────────────────────────────
def ensembles(i):
    """(cell index into the scn_targets cells, ensemble label 0..3) from the geometry fit (json) of slice i."""
    import scn_coreshell_frequency as CF
    import scn_coreshell_geometry as GE
    import scn_frequency_figure as FF
    r = FF.analyse(i, "epoch"); f, se = r["f"]["ttx"], r["se"]["ttx"]
    idx = np.where(np.isfinite(f) & np.isfinite(se))[0]
    if SPLIT:                                                         # anatomy-first split (scn_core_ellipse pilot)
        z_ = np.load(os.path.join(S.OUT, "core_ellipse", "pilot", f"scn{i}_{SPLIT}.npz"))
        assert z_["ens"].size == idx.size, "pilot partition does not match the fit-target cells"
        return idx, z_["ens"].astype(int), f[idx], se[idx], f"split:{SPLIT}"
    geo = json.load(open(os.path.join(S.OUT, "writeup", "scn_core_shell_geometry.json")))["slices"][str(i)]
    d = CF.slice_data(i); xl, yl, _, _ = GE.frame(d)
    best = geo["best"]; pr = geo[best]["params"]; sgn = geo[best]["sign"]
    coord = (np.cos(pr["phi"]) * xl + np.sin(pr["phi"]) * yl) if best == "Pm" else np.hypot(xl - pr["a"], yl - pr["b"])
    k = int(np.argmin(np.abs(GE.Q_GRID - pr["q"])))
    low = GE.split_by_quantile(coord, d["lobe"])[k]
    core = low if sgn == 1 else ~low
    ens = 2 * d["lobe"] + (~core).astype(int)                # 0 core A, 1 shell A, 2 core B, 3 shell B
    return idx, ens, f[idx], se[idx], best


def synthetic_phases(i):
    """(N_CEIL, T, cells) phases of PERFECTLY synchronised synthetic traces of the scn_targets cells through the same
    pipeline (each cell's trend, envelope and calibrated noise; scn_pipeline_validation "sync"), cached: the ensemble
    ceilings of ANY split are coherences of subsets of these (identical to the former per-split computation)."""
    fp = os.path.join(OUT, f"scn{i}_ceiling_phases{TVER}.npy")
    if os.path.exists(fp):
        return np.load(fp)
    import scn_pipeline_validation as V
    g = tgload(i); d = S.process(i); sel = np.zeros(d["N"], bool); sel[g["cells"]] = True
    ttx, wash = int(g["ttx"]), int(g["wash"]); P = []
    for k in range(TG.N_CEIL):
        trend, A, noise, kick, Theta = V.ground_truth_inputs(d, sel, 1.0, np.random.default_rng(TG.SEED + 100 * i + k))
        xs = trend + A * np.cos(V.true_phases(d, sel, Theta, "sync", kick))
        P.append(EP.process(xs + float(g["noise_scale"]) * noise, ttx, wash, cross=not V3, **TG.PIPE)["PH"])
    P = np.array(P); np.save(fp, P)
    return P


def build_targets(i):
    g = tgload(i); idx, ens, f, se, best = ensembles(i); ttx, wash = int(g["ttx"]), int(g["wash"])
    PH = g["PH"][:, idx]
    Z = [TG.mean_field(PH[:, ens == e]) for e in range(4)]
    P_ = synthetic_phases(i)[:, :, idx]
    C = [[EP.coherence(P_[k][:, ens == e]) for e in range(4)] for k in range(P_.shape[0])]
    c = np.nanmean(np.array(C), axis=0)
    out = dict(idx=idx, ens=ens, f=f, se=se, Z=np.array(Z), R=np.abs(np.array(Z)), c=c,
               n=np.bincount(ens, minlength=4), split=best)
    np.savez_compressed(os.path.join(OUTS, f"scn{i}_target4{TVER}.npz"), **out)
    T = int(g["T"]); v0, v1 = S.valid_window(T)
    m = lambda x, a, b: float(np.nanmean(x[a:b]))
    print(f"SCN{i} ({best}): n {out['n'].tolist()} | pre R/c " + " ".join(f"{m(out['R'][e], v0, ttx - 24):.2f}/"
          f"{m(c[e], v0, ttx - 24):.2f}" for e in range(4)) + " | TTX c " +
          " ".join(f"{m(c[e], ttx + 24, wash):.2f}" for e in range(4)), flush=True)
    return out


def load_targets(i):
    f = os.path.join(OUTS, f"scn{i}_target4{TVER}.npz")
    if not os.path.exists(f):
        return build_targets(i)
    z = np.load(f, allow_pickle=True)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def mixtures(i, tg):
    """Naive noise-floor mixture per ensemble (rad/h), cached; cell → component assignment."""
    import scn_deconvolution as DC
    f = os.path.join(OUTS, f"scn{i}_mixtures4.json")
    if os.path.exists(f):
        mixes = json.load(open(f))
    else:
        mixes = [DC.fit_mixture(tg["f"][tg["ens"] == e], tg["se"][tg["ens"] == e], {}, np.random.default_rng(10 + e),
                                deconv=False) for e in range(4)]
        json.dump(mixes, open(f, "w"), indent=1)
    Om, De, w, ce = [], [], [], []
    assign = np.zeros(tg["f"].size, int); N = tg["f"].size
    for e, mx in enumerate(mixes):
        cells = np.where(tg["ens"] == e)[0]
        mu = np.array(mx["mu"]); ga = np.array(mx["gamma"]); we = np.array(mx["w"])
        resp = we[None] * ga[None] / ((tg["f"][cells, None] - mu[None]) ** 2 + ga[None] ** 2)
        assign[cells] = len(Om) + np.argmax(resp, axis=1)
        Om += list(mu / CPD); De += list(ga / CPD); w += list(cells.size / N * we); ce += [e] * mu.size
    w = np.array(w); ce = np.array(ce)
    return dict(Om=np.array(Om), De=np.array(De), w=w, ens=ce, assign=assign,
                p=np.array([w[ce == e].sum() for e in range(4)]), mixes=mixes)


_CTX = {}


def context(i):
    if i not in _CTX:
        g = tgload(i); tg = load_targets(i); model = mixtures(i, tg); prep = F.prepare(g)
        z0 = SIM.initial_state(model, g["PH"][prep["t0"]][tg["idx"]])
        _CTX[i] = (g, tg, model, prep, z0, np.arange(prep["t0"], prep["t1"] + 1))
    return _CTX[i]


# ─── parameters, coupling time course, simulation, loss ──────────────────────────────────────────
def to_x(p, keys):
    x = []
    for k in free_keys(keys):
        lo, hi, tr = PAR[k]
        if tr == "log":
            u = (np.log(np.clip(p[k], lo * 1.000001, hi * 0.999999)) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            u = (np.clip(p[k], lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo)) - lo) / (hi - lo)
        x.append(np.log(u / (1 - u)))
    return np.array(x)


def from_x(x, keys):
    p = {}
    for k in keys:
        if k.startswith("fix:"):
            n_, v_ = k[4:].split("="); p[n_] = float(v_)
    for k, xi in zip(free_keys(keys), x):
        lo, hi, tr = PAR[k]; u = 1 / (1 + np.exp(-xi))
        p[k] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))) if tr == "log" else float(lo + u * (hi - lo))
    return p


def t_rec(p, ttx, wash):
    if "u_rec" not in p:
        return np.nan
    return ttx + S.TRANSIENT_H + p["u_rec"] * (wash - ttx - S.TRANSIENT_H)


def rho_proxy(p, i, tg):
    P = proxy(i); th = np.arange(P.size, dtype=float)
    v = (np.interp(tg + p["lag"], th, P) - p["P0"]) / (1 - p["P0"])
    return np.maximum(v, RHO_MIN) ** p["beta"]


def rho_any(p, i, tg, ttx, wash):
    return rho_proxy(p, i, tg) if "beta" in p else rho_t(p, tg, ttx, wash)


def f_post_eff(p, i, wash):
    """Post-washout coupling multiplier: f_post, or the median proxy ρ from washout + 48 h to the end."""
    if "beta" not in p:
        return p["f_post"]
    P = proxy(i); t = np.arange(wash + 48, P.size - S.EDGE_END_H, dtype=float)
    return float(np.median(rho_proxy(p, i, t)))


def rho_t(p, tg, ttx, wash, f_ttx=None):
    r = np.ones_like(tg); ft = p["f_ttx"] if f_ttx is None else f_ttx
    if "u_rec" not in p:                          # wr: block, then relaxation to f_post after washout (no rebound)
        r[(tg >= ttx) & (tg < wash)] = ft
        b = tg >= wash
        r[b] = p["f_post"] + (ft - p["f_post"]) * np.exp(-(tg[b] - wash) / TAU_POST)
        return r
    tr = t_rec(p, ttx, wash)
    r[(tg >= ttx) & (tg < tr)] = ft
    a = (tg >= tr) & (tg < wash)
    r[a] = ft + (p["f_wash"] - ft) * (tg[a] - tr) / max(wash - tr, 1e-9)
    b = tg >= wash
    r[b] = p["f_post"] + (p["f_wash"] - p["f_post"]) * np.exp(-(tg[b] - wash) / TAU_POST)
    return r


def rho_lobes(p, tg, ttx, wash):
    """(len(tg), 2) coupling multiplier of lobe A, B in model trl: λ splits the TTX block level f_ttx λ^{∓1/2}."""
    sq = np.sqrt(p["lam"])
    return np.stack([rho_t(p, tg, ttx, wash, p["f_ttx"] / sq), rho_t(p, tg, ttx, wash, p["f_ttx"] * sq)], axis=1)


def coupling_matrix(p):
    """G[target ensemble, source ensemble] (before ρ(t) e^{−iα})."""
    G = np.zeros((4, 4))
    for L in (0, 1):
        c, s = 2 * L, 2 * L + 1
        G[c, 0] += 0.5 * p["K_cc"]; G[c, 2] += 0.5 * p["K_cc"]; G[c, s] = p["eps"] * p["K_cs"]
        G[s, c] = p["K_cs"]; G[s, s] = p["K_ss"]
    return G


def simulate(p, i, comp=False):
    g, tg, model, prep, z0, ti = context(i)
    Om, De, w, ce, pe = model["Om"], model["De"], model["w"], model["ens"], model["p"]
    W = np.zeros((4, Om.size)); W[ce, np.arange(Om.size)] = w / pe[ce]          # ensemble mean-field weights
    Gm = coupling_matrix(p)[ce] * np.exp(-1j * p["alpha"])                       # (M, 4): input to each component
    t0, t1 = int(ti[0]), int(ti[-1]); n = t1 - t0; sub = int(round(1 / DT))
    tgr = t0 + 0.5 * DT * np.arange(2 * n * sub + 1)
    rg = rho_any(p, i, tgr, float(g["ttx"]), float(g["wash"]))
    if "lam" in p:
        rg = rho_lobes(p, tgr, float(g["ttx"]), float(g["wash"]))[:, ce // 2]   # (time, M): lobe of each component
    gtr = np.where(tgr >= float(g["ttx"]), p.get("g_tr", 0.0) * np.exp(-np.clip(tgr - float(g["ttx"]), 0, None) /
                                                                       p.get("tau_tr", 1.0)), 0.0)
    kw = np.where(tgr >= float(g["wash"]), p.get("K_w", 0.0) * np.exp(-np.clip(tgr - float(g["wash"]), 0, None) /
                                                                       p.get("tau_w", 1.0)), 0.0) * np.exp(-1j * p["alpha"])
    lin_s = 1j * Om - De * np.array([p.get(k, 1.0) for k in WS])[ce]           # wrw: per-ensemble width factors
    if p.get("wttx", 0.0) > 0:                                                   # wrwt: factors only under TTX
        lin_0 = 1j * Om - De
        in_ttx = (tgr >= float(g["ttx"])) & (tgr < float(g["wash"]))
        LIN = [lin_s if b else lin_0 for b in in_ttx]
    else:
        LIN = [lin_s] * tgr.size

    def f(j, z):
        H = rg[j] * (Gm @ (W @ z)) + kw[j] * (w @ z)              # structured coupling + slice-wide washout transient
        return (LIN[j] - gtr[j]) * z + 0.5 * (H - np.conj(H) * z * z)
    z = z0.astype(complex).copy(); out = np.empty((n + 1, z.size), complex); out[0] = z
    for s_ in range(n * sub):
        j = 2 * s_
        k1 = f(j, z); k2 = f(j + 1, z + 0.5 * DT * k1); k3 = f(j + 1, z + 0.5 * DT * k2); k4 = f(j + 2, z + DT * k3)
        z = z + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (s_ + 1) % sub == 0:
            out[(s_ + 1) // sub] = z
    if comp:
        return out @ W.T, out @ w, out                                             # + (n+1, M) component z_m
    return out @ W.T, out @ w                                                      # (n+1, 4), (n+1,)


def observable(Z, c, n, fn):
    """Fitted coherence: ceiling × |Z|, or (fn) ceiling × the rms coherence of n cells drawn from mean field Z."""
    R = np.abs(Z)
    return c * (np.sqrt(R ** 2 + (1 - R ** 2) / n) if fn else R)


def observables(p, i, Ze, Z):
    """(time, 4) ensemble and (time,) slice observables of a simulation (finite-N if p['fn'])."""
    g, tg, model, prep, z0, ti = context(i)
    fn = p.get("fn", 0.0) > 0
    Re = np.stack([observable(Ze[:, e], tg["c"][e][ti], tg["n"][e], fn) for e in range(4)], axis=1)
    return Re, observable(Z, g["c"][ti], g["PH"].shape[1], fn)


def loss(x, keys, i, detail=False):
    g, tg, model, prep, z0, ti = context(i)
    p = from_x(x, keys)
    Ze, Z = simulate(p, i)
    if not (np.all(np.isfinite(Ze)) and np.all(np.isfinite(Z))):
        return (1e3, None) if detail else 1e3
    # mask: the slice targets' mask AND all four ensemble targets defined (v3: a small shell can lack phases for some
    # hours while the slice R exists; v2 interpolated those gaps, so this is a no-op for v2)
    msk = (g["mask"][ti] > 0) & np.all([np.isfinite(tg["R"][e][ti] * tg["c"][e][ti]) for e in range(4)], axis=0)
    n = msk.sum()
    Re, Rg = observables(p, i, Ze, Z)
    err = [(Re[:, e] - tg["R"][e][ti]) ** 2 for e in range(4)]
    err.append((Rg - g["R"][ti]) ** 2)
    ne = tg["n"].astype(float)
    eR = np.where(msk, 0.5 * (np.tensordot(ne / ne.sum(), np.array(err[:4]), axes=1) + err[4]), 0.0)
    ph = []
    for L in (0, 1):
        c, s = 2 * L, 2 * L + 1
        dm = np.angle(Ze[:, s] * np.conj(Ze[:, c])); dd = np.angle(tg["Z"][s][ti] * np.conj(tg["Z"][c][ti]))
        var = 1 / (2 * tg["n"][c] * np.maximum(tg["R"][c][ti], 1e-3) ** 2) + \
            1 / (2 * tg["n"][s] * np.maximum(tg["R"][s][ti], 1e-3) ** 2) + SIG0 ** 2
        e_ = SIG_R ** 2 * np.angle(np.exp(1j * (dm - dd))) ** 2 / var
        keep = (ti < float(g["wash"])) if p.get("hold", 0.0) > 0 else True      # wrwth: no post-washout phase
        ph.append(np.where(msk & np.isfinite(e_) & keep, e_, 0.0))
    fterm = sum(((F.collective_frequency(Z[a - ti[0]:b - ti[0]]) - nu) / F.SIGMA_NU) ** 2
                for (a, b), nu in zip(prep["stretches"], prep["nu"]))
    L = (eR.sum() + 0.5 * (ph[0] + ph[1]).sum() + fterm) / n
    if not np.isfinite(L):
        return (1e3, None) if detail else 1e3
    if detail:
        rm = lambda a: float(np.sqrt(np.mean(a[msk])))
        return L, dict(params=p, Ze=Ze, Z=Z, Re=Re, Rg=Rg, ti=ti, rmse_e=[rm(a) for a in err[:4]], rmse_g=rm(err[4]),
                       phase_term=float(0.5 * (ph[0] + ph[1])[msk].mean()))
    return L


def cell_loglik(p, i):
    """SPLIT-INVARIANT score of a fit (2026-12-03): mean log-likelihood, in nats per cell-hour relative to a uniform
    phase, of every fit-target cell's phase RELATIVE TO THE SLICE MEAN PHASE under the fitted model. A cell assigned to
    frequency component m has the wrapped-Cauchy (OA / Poisson-kernel) phase density with complex parameter
    ζ = c(t) z_m(t) e^{−iΨ_model(t)}: c = the SLICE measurement ceiling (a wrapped-Cauchy measurement error convolves
    to |ζ| = c|z_m|; the slice ceiling does not depend on the split), Ψ_model the model's slice mean phase, compared
    with θ_j(t) − Ψ_data(t). The same cells, hours (slice mask) and phases enter for every split, so the score compares
    splits on the same data (the split-dependent R loss does not)."""
    g, tg, model, prep, z0, ti = context(i)
    Ze, Z, out = simulate(p, i, comp=True)
    PH = g["PH"][ti][:, tg["idx"]]
    rel = PH - np.angle(TG.mean_field(PH))[:, None]
    zeta = np.clip(g["c"][ti], 0, 1)[:, None] * out[:, model["assign"]] * np.exp(-1j * np.angle(Z))[:, None]
    r2 = np.minimum(np.abs(zeta) ** 2, 1 - 1e-9)
    ll = np.log((1 - r2) / np.abs(np.exp(1j * np.nan_to_num(rel)) - zeta) ** 2)
    ok = np.isfinite(PH) & (g["mask"][ti] > 0)[:, None] & np.isfinite(ll)
    ttx, wash = float(g["ttx"]), float(g["wash"])
    ep = dict(all=np.ones(ti.size, bool), pre=ti < ttx, ttx=(ti >= ttx) & (ti < wash), post=ti >= wash)
    return {k: dict(nats=float(ll[ok & m[:, None]].mean()), n=int((ok & m[:, None]).sum())) for k, m in ep.items()}


def loglik_stage(slices, models):
    for name in models:
        res = {}
        for i in slices:
            fp = os.path.join(OUTS, f"scn{i}_{name}{TAG}_fit.npy")
            if not os.path.exists(fp):
                continue
            r = np.load(fp, allow_pickle=True).item(); sc = cell_loglik(r["params"], i)
            res[str(i)] = dict(score=sc, loss=float(r["loss"]))
            print(f"[loglik {name}{' ' + SPLIT if SPLIT else ''}] SCN{i}: " + ", ".join(
                f"{k} {v['nats']:+.4f}" for k, v in sc.items()) + f" nats/cell-h | R loss {r['loss'] * 1e3:.3f}e-3",
                flush=True)
        json.dump(res, open(os.path.join(OUTS, f"loglik_{name}{TAG}.json"), "w"), indent=1)


# ─── fitting ─────────────────────────────────────────────────────────────────────────────────────
def _job(args):
    i, keys, x0, maxiter, xatol, fatol = args
    r = minimize(loss, x0, args=(keys, i), method="Nelder-Mead",
                 options=dict(maxiter=maxiter, maxfev=maxiter, xatol=xatol, fatol=fatol, adaptive=True))
    return i, r.x, float(r.fun)


def coupling_summary(p, fpost=None):
    """Effective coupling strengths (rad/h) before TTX and after washout."""
    eff = dict(K_cc=p["K_cc"], K_cs=p["K_cs"], K_sc=p["eps"] * p["K_cs"], K_ss=p["K_ss"])
    fp = p["f_post"] if fpost is None else fpost
    return dict(pre=eff, post={k: v * fp for k, v in eff.items()})


def fit(slices, models, n_starts, procs):
    for i in slices:
        context(i)
    for name in models:
        keys = MODELS[name]; nf = len(free_keys(keys)); t_ = time.time(); mi = 300 * nf
        rng = np.random.default_rng(3)
        x_start = to_x(START, keys); jobs = []
        for i in slices:
            X0 = [x_start] + [x_start + rng.normal(0, 1.2, nf) for _ in range(n_starts - 1)]
            src = [os.path.join(OUT, f"scn{i}_{m}{TAG}_fit.npy") for m in SEED_FROM.get(name, ())]
            if SPLIT:                                            # split: seed from the default-split fit of this model
                src = [os.path.join(OUT, f"scn{i}_{name}{TAG}_fit.npy")]
            if src and all(os.path.exists(s_) for s_ in src):  # half the starts around the seed models' optimum
                p0 = {**START, **np.load(src[0], allow_pickle=True).item()["params"]}
                for s_ in src[1:]:                               # later sources: only the width factors
                    q_ = np.load(s_, allow_pickle=True).item()["params"]; p0.update({k: q_[k] for k in WS if k in q_})
                if SPLIT and lobeA_side(i) == 1:                 # lobe A of the default split is the RIGHT nucleus
                    for a_, b_ in (("s_cA", "s_cB"), ("s_sA", "s_sB")):
                        p0[a_], p0[b_] = p0[b_], p0[a_]
                x_seed = to_x(p0, keys)
                n_s = n_starts // 2
                fresh = [j for j, k_ in enumerate(free_keys(keys)) if k_ in SEED_FRESH.get(name, ())]
                if fresh:
                    def _draw():
                        x_ = x_seed + rng.normal(0, 0.5, nf)          # couplings: as the generic starts
                        x_[fresh] = x_start[fresh] + rng.normal(0, 1.2, len(fresh)); return x_
                    X0 = [_draw() for _ in range(n_s)] + X0[:n_starts - n_s]
                else:
                    X0 = [x_seed] + [x_seed + rng.normal(0, 0.5, nf) for _ in range(n_s - 1)] + X0[:n_starts - n_s]
                print(f"[fit {name}] SCN{i}: {n_s} starts seeded from " + " + ".join(os.path.basename(s_) for s_ in src),
                      flush=True)
            jobs += [(i, keys, x0, mi, 1e-4, 1e-7) for x0 in X0]
        with Pool(procs) as pool:
            R = pool.map(_job, jobs, chunksize=1)
            best = {}
            for i, x, L in R:
                if i not in best or L < best[i][1]:
                    best[i] = (x, L)
            P = pool.map(_job, [(i, keys, best[i][0], 2 * mi, 1e-5, 1e-8) for i in slices], chunksize=1)
        for i, xb, _ in P:
            L, det = loss(xb, keys, i, detail=True); g = tgload(i); wsh = int(g["wash"])
            if det is None:
                print(f"[fit {name}] SCN{i}: FAILED — every start returned the error loss {L:g} (non-finite simulation "
                      f"or targets); nothing saved", flush=True)
                continue
            cs = lambda q: coupling_summary(q, f_post_eff(q, i, wsh))
            near = [cs(det["params"])] + [cs(from_x(x, keys)) for j, x, Lj in R if j == i and Lj <= (1 + NEAR) * L]
            spread = {ph: {k: [float(min(q[ph][k] for q in near)), float(max(q[ph][k] for q in near))]
                           for k in near[0][ph]} for ph in ("pre", "post")}
            det.update(slice=i, model=name, keys=keys, x=xb, loss=L, n_free=nf, f_post_eff=f_post_eff(det["params"], i, wsh),
                       t_rec_h=t_rec(det["params"], float(g["ttx"]), float(g["wash"])),
                       start_losses=sorted(r[2] for r in R if r[0] == i), coupling=cs(det["params"]),
                       coupling_near=spread, n_near=len(near) - 1)
            np.save(os.path.join(OUTS, f"scn{i}_{name}{TAG}_fit.npy"), det, allow_pickle=True)
            print(f"[fit {name}] SCN{i}: loss {L * 1e3:.3f}e-3 | RMSE " +
                  "/".join(f"{v:.3f}" for v in det["rmse_e"]) + f" (cA/sA/cB/sB) slice {det['rmse_g']:.3f} | phase "
                  f"{det['phase_term'] * 1e3:.2f}e-3 | t_rec − t_wash {det['t_rec_h'] - float(g['wash']):.0f} h | " +
                  ", ".join(f"{k}={v:.3g}" for k, v in det["params"].items()), flush=True)
            cs = det["coupling"]
            for ph in ("pre", "post"):
                print(f"      {ph:4s} coupling (rad/h): " + ", ".join(
                    f"{k} {cs[ph][k]:.3g} [{spread[ph][k][0]:.3g}–{spread[ph][k][1]:.3g}]" for k in cs[ph]) +
                    f"  ({len(near) - 1} starts within {NEAR:.0%} of the polished optimum)", flush=True)
        print(f"[fit {name}] done in {time.time() - t_:.0f} s", flush=True)


def figure(slices, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from prl_style import set_prl_style, PNAS_DOUBLE
    set_prl_style("pnas")
    fig, ax = plt.subplots(4, len(slices), figsize=(PNAS_DOUBLE, 6.4), sharex="col", squeeze=False,
                           gridspec_kw=dict(hspace=0.15, wspace=0.3, left=0.07, right=0.99, top=0.95, bottom=0.07))
    col = dict(core="#08519c", shell="#e6550d")
    ls = dict(base="-", tr="--", trl="-", px=":", pxtr="-.", wr="-", wrr=":", wrn="--", wrw="-", wrwt="--", wrl=":", wrwth=":")
    for k, i in enumerate(slices):
        g, tg, model, prep, z0, ti = context(i)
        td = np.arange(int(g["T"])) / 24
        for r_ in range(4):
            ax[r_, k].axvspan(g["ttx"] / 24, g["wash"] / 24, color="0.9", lw=0)
        for L in (0, 1):
            for e, nm in ((2 * L, "core"), (2 * L + 1, "shell")):
                ax[L, k].plot(td, tg["R"][e], color=col[nm], lw=0.7, alpha=0.6)
            dd = np.angle(tg["Z"][2 * L + 1] * np.conj(tg["Z"][2 * L])) * CPD
            ax[3, k].plot(td, dd, color=("#1b7837", "#762a83")[L], lw=0.7, alpha=0.6)
        ax[2, k].plot(td, g["R"], color="k", lw=0.7, alpha=0.6)
        for name in models:
            fp = os.path.join(OUTS, f"scn{i}_{name}{TAG}_fit.npy")
            if not os.path.exists(fp):
                continue
            r = np.load(fp, allow_pickle=True).item(); tt = r["ti"] / 24
            Re, Rg = observables(r["params"], i, r["Ze"], r["Z"])                 # the fitted observable (finite-N if fn)
            for L in (0, 1):
                for e, nm in ((2 * L, "core"), (2 * L + 1, "shell")):
                    ax[L, k].plot(tt, Re[:, e], color=col[nm], lw=1.2, ls=ls.get(name, "-"))
                ax[3, k].plot(tt, np.angle(r["Ze"][:, 2 * L + 1] * np.conj(r["Ze"][:, 2 * L])) * CPD,
                              color=("#1b7837", "#762a83")[L], lw=1.2, ls=ls.get(name, "-"))
            ax[2, k].plot(tt, Rg, color="#c0392b", lw=1.2, ls=ls.get(name, "-"), label=name)
        ax[0, k].set_title(f"SCN{i}", fontweight="bold")
        for r_ in range(3):
            ax[r_, k].set_ylim(0, 1.02)
        ax[3, k].set_ylim(-6, 6); ax[3, k].axhline(0, color="0.6", lw=0.5); ax[3, k].set_xlabel("time (days)")
    ax[0, 0].set_ylabel("lobe A R"); ax[1, 0].set_ylabel("lobe B R"); ax[2, 0].set_ylabel("slice R")
    ax[3, 0].set_ylabel("shell − core (h)"); ax[2, 0].legend(frameon=False, fontsize=5.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUTS, f"scn_coreshell4_fits{TAG}" + ("" if set(models) <= {"base", "tr"} else "_" + "-".join(models)) + f".{ext}"), dpi=250)


if __name__ == "__main__":
    arg = lambda k, d_, t=str: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d_
    slices = arg("--slices", [1, 2, 3, 4, 5], lambda s_: [int(v) for v in s_.split(",")])
    models = arg("--models", ["base", "tr"], lambda s_: s_.split(","))
    if "ceil" in sys.argv:                          # cache the synthetic phases (once, before parallel split jobs)
        for i in slices:
            synthetic_phases(i)
    if "targets" in sys.argv:
        for i in slices:
            build_targets(i)
    if "time" in sys.argv:
        i = slices[0]; context(i); x = to_x(START, MODELS["base"]); t_ = time.time()
        for _ in range(5):
            L = loss(x, MODELS["base"], i)
        print(f"[time] SCN{i}: {(time.time() - t_) / 5 * 1e3:.1f} ms per loss evaluation (M = "
              f"{context(i)[2]['Om'].size}); start loss {L:.4g}")
    if "fit" in sys.argv:
        fit(slices, models, arg("--starts", 32, int), arg("--procs", os.cpu_count(), int))
    if "loglik" in sys.argv:
        loglik_stage(slices, models)
    if "figure" in sys.argv:
        figure(slices, models)
