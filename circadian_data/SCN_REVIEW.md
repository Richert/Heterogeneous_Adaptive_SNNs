# SCN analyses and modelling: review before integration into the LMMF paper (PNAS)

*2026-11-17. Scope: everything in `circadian_data/` to date. Each item lists what was done, how solid it is, and
what a referee would ask. The last two sections propose how the material fits a PNAS LMMF paper and list the
remaining work.*

---

## 1. Data

- Abel et al. 2016 (PNAS 113:4512). PER2::LUC imaging of 5 bilateral SCN explants from 7-day-old mice. After
  14 d in culture: 2.5 µM TTX for 6 d, washout, then 8–12 d of recording. The `full_time_trajectories` set has
  228–373 cells per slice tracked through all three epochs.
- Only author-smoothed, rescaled traces are available, not raw photon counts.
- Abel et al. report that about 40 % of cells lose observable rhythmicity under TTX. **Our analyses keep only cells
  that stay rhythmic under TTX**, because ω_i cannot be defined otherwise. The distributions are therefore those of
  the robustly rhythmic subpopulation. This must be stated; it may bias the frequency spread, in either direction.
- The two lobes are the **left and right SCN**, not core and shell. Image orientation is unknown, so dorsal–ventral
  cannot be assigned.
- SCN5 is set aside as an outlier in the dynamical fits, but it is kept in the mixture-only, bifurcation and
  entrainment analyses. **This needs one consistent rule for the paper.**

**Verdict:** a solid, public data set. The cell selection and the SCN5 rule are the only presentation issues.

## 2. Preprocessing and fit targets

- **Pipeline** (`scn_epoch_processing`, `scn_targets`):
  - each epoch is processed separately: polynomial baseline, then scalar normalisation;
  - local-threshold peaks, refined to sub-hour precision;
  - phase interpolated linearly between peaks, with cycle counting across gaps.
- **Validation** (`scn_pipeline_validation`): synthetic traces with known phases, built from each cell's own trend,
  envelope and noise.
  - The legacy global Hilbert pipeline delays abrupt drops by about 1 d and creates spurious dips, including
    SCN4's apparent TTX dip.
  - Epoch-wise Hilbert pins phases at the epoch edges.
  - The epoch-peak method has no edge artefact, but it spreads a change over about ±1 cycle and saturates at
    R ≈ 0.93–0.97.
- **Measurement ceiling c(t):** the R of perfectly synchronised synthetic traces after the same pipeline. Its noise
  scale is calibrated so that c ≥ R in the coupled epochs. Under TTX it falls to 0.83 (SCN2/3) and 0.93 (SCN1).
  The model is always compared as c(t)|Z(t)|.
- **Mask:** ±24 h around TTX application and washout.
- **Ruled out:**
  - slow frequency drift under TTX (`scn_ttx_frequency_drift`, against an AR(1) null);
  - phase jumps at TTX application: the spread equals a mid-TTX control (`scn_ttx_phase_reset`);
  - lobes drifting apart: 2–4 % of the coherence loss (`scn_lobe_phase`).

**Verdict:** strong, and a selling point for PNAS: R(t) is a validated observable with an explicit measurement
model. Referee risks:
- The ceiling calibration is a one-parameter fudge. Show its sensitivity: results with s = 1 vs the calibrated s.
- The ±24 h mask hides the fastest dynamics (the first-day lobe transient and the onset of resynchronisation),
  which are exactly what the more complex model ingredients explain. The paper should say this.

## 3. Intrinsic frequencies

- ω_i is the least-squares phase slope over the TTX epoch, excluding its first 24 h.
- Per-cell measurement error from the ground-truth synthetics is **0.010–0.025 c/d**.
- The mixtures use the fitter of the revised LMMF paper: CvM loss, warm start, noise-floor cap, λ = 1e-5.
  - Pooled noise-floor fits: SCN1 M = 2 (0.91 and 1.01 c/d), SCN3 M = 2, SCN5 M = 2; SCN2 and SCN4 M = 1.
  - The no-floor fits have more components.

**Three open problems, in decreasing severity:**

1. **The widths are of the same order as the measurement error.** The fitted component widths are
   Δ ≈ 0.005 rad/h ≈ 0.02 c/d (SCN1), which is the same size as the per-cell measurement error. A Lorentzian fitted
   to noisy ω_i estimates the *convolution* of the intrinsic distribution with the error distribution. The mean
   field therefore over-states the intrinsic heterogeneity, and so over-states K_c and the inferred couplings.
   - The empirical reference already uses h = 0.1 × error to avoid double counting.
   - The proper treatment, "option 2" (fit with the measurement error convolved in, i.e. deconvolve the widths),
     is still TODO.
   - **This is the first thing a PNAS referee in the field would raise.** For a Lorentzian error kernel the
     deconvolution is exact and trivial (Δ_intrinsic = Δ_fit − h). For a Gaussian error it is approximately so.
2. **"Intrinsic" frequencies are measured with residual coupling present.** The winning model has a TTX-insensitive
   coupling K_loc (0.007–0.025 rad/h), and K_s recovers partly under TTX. With coupling present the measured slopes
   are pulled toward each other. The TTX distribution is then a *lower* bound on the intrinsic spread, which partly
   offsets point 1.
   - **Self-consistency test:** simulate the fitted network model under TTX, re-estimate the slopes, and compare
     them with the ω_i it was given.
   - This is cheap (seconds to minutes) and would turn a vulnerability into a result.
3. **Spatial structure (new, today; `scn_radial_frequency.py`).** Frequency correlates with distance from the lobe
   centroid:
   - **Peripheral cells are faster.** The signed Spearman ρ > 0 in 8/10 lobes. Pooled: ρ = 0.13, p = 4e-7;
     outer − inner tercile = +0.018 c/d (about 27 min shorter period), p_perm = 1e-4.
   - The periphery also has a larger spread (pooled ρ = 0.18, p = 3e-12).
   - In the bimodal slices the **fast cluster is enriched at the periphery**: fraction in the inner vs outer
     tercile is 0.18 → 0.60 (SCN1 lobe B), 0.17 → 0.36 and 0.02 → 0.29 (SCN3).

   **Caveats:**
   - Peripheral cells may have lower SNR, which would explain the larger spread, though not obviously a signed
     shift.
   - The radius from the centroid is a crude stand-in for shell vs core.

   **Implications:**
   - The two frequency clusters may be partly *anatomical* populations, roughly core and shell.
   - This weakens the claim in the literature assessment that our internal-desynchronisation mechanism is
     "frequency-only and distinct from the anatomical one". It could instead *connect* the two.
   - Recalled, not yet verified: earlier reports of regional period differences within the SCN (shorter dorsal
     periods). Check before citing.

## 4. Dynamical model and fits (`scn_model_fit`, winning setup C)

- **Model:** LMMF per lobe plus:
  - homeostatic TTX-sensitive coupling K_s(t), from a rate controller on the tissue TTX level u(t);
  - TTX-linked Cauchy noise γ u(t);
  - a lobe-specific first-day transient;
  - a TTX-insensitive lobe-local coupling K_loc;
  - a phase lag α_s.

  That is 12 parameters per slice. The fits use staged nested Nelder–Mead on about 80 cores.
- **Fit quality, RMSE of R(t), minimal → C:**

  | Slice | Minimal | C |
  |---|---|---|
  | SCN1 | 0.095 | 0.019 |
  | SCN2 | 0.097 | 0.021 |
  | SCN3 | 0.034 | 0.024 |
  | SCN4 | 0.026 | 0.026 |

  C captures the desynchronisation rates, including which lobe is faster, and the post-washout plateau.
  Resynchronisation is still 6–23 h late. SCN2's early recovery under TTX and SCN4's weak dephasing are not
  captured.
- **Weaknesses:**
  - 12 parameters against about one independent sample per day per curve.
  - Several parameters at bounds; the controller always chooses a complete block.
  - SCN4 is degenerate; K_pre is only a lower bound.
  - No profile likelihoods yet. The identifiable parametrisation exists (`hr-`), but the refit is not done.
- **Mechanism plausibility:** a partial recovery of coupling under TTX plus a rebound at washout.
  - Supported only indirectly (slide 8 of the deck): TTX-resistant Ca²⁺ oscillations in SCN neurons, intrinsic
    plasticity after 2 d of TTX, firing-rate homeostasis.
  - There is no direct evidence for recovered spiking in SCN under days of TTX.
  - Abel et al.'s Fig. 1C shows no recovery of peak-time correlation under TTX.

**Verdict:** good enough as a *vehicle*: it gives realistic coupling trajectories against which the frequency
distribution can be tested. It is not strong enough as a mechanistic claim for a main-text PNAS result. Present it
as a phenomenological coupling model, with the homeostatic interpretation as a hypothesis, and put details in the SI.

## 5. Level of detail of the distribution: the frozen comparison (`scn_main_figure`, `scn_supp_figure`)

- **Design:** fit the dynamics once with the empirical distribution (one narrow Lorentzian per cell), then freeze
  them. Swap in three mixtures (no floor, noise floor, single Lorentzian) without refitting.
- **Results:**
  - The error relative to the reference grows with the CvM distance: error ∝ D^0.48 (r = 0.88).
  - The ranking no floor < floor < single holds in every slice.
  - SCN1 RMSE vs data: empirical 0.026, no floor 0.026, floor 0.034, single 0.075.
  - Single Lorentzians fail where the distribution is multimodal (SCN1/3).
- **Mixture-only tests** (`scn_bifurcation_mixtures`, global K only, no fit):
  - coarser distributions inflate the coupling inferred from the plateaus: K_pre/K_c = 9.9 / 17.7 / 28.1 for
    no floor / floor / single in SCN1;
  - frequencies alone over-predict the dephasing rate in SCN1;
  - SCN2 lobe B dephases beyond its frequencies;
  - with a constant K_post, SCN1 resynchronises too slowly (t½ model 40 h vs data 13 h), which motivates the
    rebound.

**Verdict:** this is **the result that belongs in the LMMF paper**. It is the empirical counterpart of the paper's
continuity argument (Z_M → Z as ρ_M → ρ): distribution error maps monotonically onto dynamical error *in real
data*. Issues:
- Point 3.1 applies: the "empirical" reference inherits the measurement error.
- n = 4 slices. Present per-slice points, not a fitted exponent with a p-value.

## 6. Bifurcation structure (`scn_pycobi_bifurcation`, `scn_bif_ramp_figure`)

- **Model:** the minimal model (pooled mixtures, global K, α = 0, no noise). Synchrony onset at K_c is a
  supercritical Hopf in the lab frame (pitchfork in the co-rotating frame).
- **SCN1, noise-floor mixture:**
  - K_c = 0.018;
  - Hopf at 0.0235;
  - stable limit cycle (cluster beating) up to a homoclinic at about 0.0353;
  - folds at 0.0353 / 0.0368, with bistability.

  The single Lorentzian has K_c = 0.025 and none of this.
- **SCN3:** a limit-cycle window between Hopfs at 0.029 and 0.043 for the pooled noise-floor fit. **The per-lobe
  M = 4 fit has none, so this is fit-sensitive.**
- **SCN2 and SCN4:** M = 1, so the two models are identical.

**Concerns:**
1. **Noise is ignored.** The fits need γ ≈ 0.002–0.007 rad/h of phase noise. Under OA, Cauchy noise adds to every
   width (Δ_m → Δ_m + γ), which would roughly double SCN1's cluster widths.
   - **Does the limit-cycle window survive Δ_m + γ?**
   - If not, the beating prediction is irrelevant for real slices.
   - This is a cheap PyCoBi run per slice and should be done before any claim.
2. The interesting window (K ≈ 1.3–2 K_c) lies far below the estimated intact coupling (K_post ≈ 3.6 K_c,
   K_pre ≈ 10–18 K_c). The relevance argument has to be "weakened networks" (ageing, VIP-receptor block, recovery
   after TTX). Note that the fitted K_s(t) passes through this window during washout recovery, which gives a
   natural link.
3. Point 3.1 again: deconvolved widths would shift K_c and possibly widen the limit-cycle window.

## 7. Entrainment (`scn_entrainment`, `scn_arnold_tongue`, `scn_entrainment_examples`)

- 30 × 30 coherence maps over (f_d, F) at K_c, K_mid and K_post per slice, with PyCoBi tongue edges (folds and
  tori, kept where the entrained cycle changes stability).
- **At K_post** the tongues are almost independent of the mixture.
- **At K_mid in SCN1** they differ: there are partial-entrainment tongues of single clusters. In the example, the
  1.01 c/d cluster locks at f_d = 1.08, F = 0.07 while the 0.91 cluster drifts.
- **Caveats:**
  - All cells receive the same light; in vivo only retinorecipient (core) cells do.
  - F is uncalibrated.
  - Explants are not light-responsive.
  - The forced bimodal OA system has apparently not been analysed (limited literature search).

## 8. Jet lag (`scn_jetlag`)

- The east–west asymmetry, the "long way round" for 8 h east above about 2 K_c, and a re-entrainment time nearly
  flat in K are all known from Lu et al. 2016 (OA, single Lorentzian).
- **New:**
  - in bimodal SCN1 the two clusters re-entrain in opposite directions (coherence dip to about 0.25);
  - eastward re-entrainment slows with K (SCN2: 7 → 12 d), i.e. coupling buys coherence, not speed.
- In view of point 3.3, the cluster split may map onto core vs shell. That is an interesting connection to the
  ventral/dorsal resetting literature.

## 9. Positioning (from `writeup/scn_literature_assessment`)

- **Not new:** the forced-Kuramoto bifurcation structure (Childs & Strogatz 2008), bimodal limit cycles (Martens
  et al. 2009) and the jet-lag phenomenology (Lu et al. 2016).
- **New:**
  - a data-driven mean field, with mixtures fitted per slice and couplings inferred from TTX/washout;
  - a quantitative statement of *when the distribution's detail matters* (intermediate coupling);
  - slice-specific predictions.

  OA-based human circadian models (Hannay, Booth & Forger 2018/19) use one Lorentzian. Our result says when that
  is adequate (intact SCN) and when not (weakened SCN).

---

## 10. Proposal: how the SCN work enters a PNAS LMMF paper

PNAS research article: Significance statement (≤ 120 words), about 4,500 words of main text with 4–6 figures, and
an SI. The current letter is method-first, with the Allen PV/pyramidal QIF applications in an appendix.
For PNAS, the SCN data could be the **flagship application**. It is the only data set where the LMMF is tested
against measured *dynamics*, not just used to make predictions.

**Proposed main-text arc:**

1. **Method** (the current Fig. 1 plus the continuity result): mixtures with a noise floor; ρ_M → ρ ⇒ Z_M → Z.
2. **Benchmarks:** Skardal / rational distributions (Fig. 2) and the unimodal/bimodal network figures (the new
   PNAS figures).
3. **SCN, part 1: distribution detail predicts measured coherence dynamics.**
   - New main figure:
     - (a) data overview, R(t) through TTX;
     - (b) intrinsic frequencies and mixtures, SCN1 vs SCN2;
     - (c) frozen comparison, error vs CvM distance;
     - (d) inferred couplings by distribution detail.

     These are the existing `scn_main_figure` panels, restyled for PNAS.
   - The fitted coupling model is described briefly; details in the SI.
4. **SCN, part 2: what the mean field predicts.** Bifurcation in K, limit-cycle window, tongues, and the
   jet-lag cluster split. Uses the existing `scn_bif_entrain_figure` plus one jet-lag panel; SCN1 bimodal vs SCN2
   unimodal.
5. **Neural heterogeneity** (Allen PV/pyramidal QIF): shortened, or moved to the SI, to keep the paper focused.
   **This is the main structural decision.**
6. **Discussion:** when a single Lorentzian is enough; weakened networks; the core/shell link (point 3.3).

## 11. Work list before writing

Ordered by how much a referee would care. "Run" marks items that need compute; estimates are for this machine.

| # | Item | Why | Effort |
|---|---|---|---|
| 1 | Measurement-error deconvolution of the mixtures (option 2). Redo the frozen comparison and K_c | Point 3.1, the obvious referee objection | Code ~1 h. Run: mixtures seconds; frozen re-evaluation minutes; a re-fit of the empirical reference is a server run |
| 2 | Self-consistency of the TTX frequencies: simulate the fitted model under TTX and re-estimate the slopes | Point 3.2 | Minutes |
| 3 | Limit-cycle window with noise (Δ_m + γ), SCN1/SCN3 | Point 6.1; decides whether the beating prediction survives | PyCoBi, ~10 min per slice, run sequentially |
| 4 | Sensitivity to the ceiling calibration (s = 1 vs calibrated) | Point 2 | Re-evaluation minutes; refit is a server run |
| 5 | Profile likelihoods of the C fits (`hr-` family) | Point 4; only needed if the dynamics stay in the main text | Server |
| 6 | Radial frequency: SNR control (partial correlation given SNR); orientation-free core proxy (e.g. distance to the Abel hub centre) | Point 3.3 | Minutes |
| 7 | One rule for SCN5 (include everywhere, or exclude everywhere with a stated reason) | Consistency | Decision |
| 8 | PNAS restyle of the SCN figures (`pnas` preset, 17.8 cm) | Submission | After 1–3 |
| 9 | Verify the literature items marked "URL only" in the assessment, and the regional-period citation | Citations | Reading |

---

## 12. Robustness checks, risks 1–3 (2026-11-17, `scn_robustness.py`; outputs in `circadian_data/robustness/`)

### Risk 1: measurement error vs mixture widths (`deconv`)

The per-cell error h (median |ω_est − ω_true| from the synthetic traces, i.e. the half-width of a Cauchy error) is
0.016 / 0.025 / 0.023 / 0.010 c/d for SCN1–4. **It is as large as almost every fitted component width.**

- **Deconvolving collapses the widths.** Subtracting h from the noise-floor widths drives most of them to ≈ 0:
  - SCN1 widths go from 0.018/0.023/0.020/0.014 c/d to 0.002/0.008/0.004/0.0;
  - K_c drops to ≈ 0 in SCN1–3, because a zero-width component synchronises at any K.
- **h is probably overestimated in places.** SCN2 lobe A has an *observed* width of 0.015 c/d, smaller than
  h = 0.025. That is impossible for a Cauchy error of that size, so the synthetic noise model overestimates the error
  there, or the error is not Cauchy-like.
- **What is robust and what is not:**
  - The component *centres and weights* are robust: SCN1's cluster separation of about 0.1 c/d is far larger than h.
  - The *widths*, and with them K_c, are **not identifiable** from these data.
- **Coupling-free dephasing from the measured state** (κ_d, 1/day, lobe A | B):

  | Slice | Data | Measured ω | Floor | Floor, deconvolved |
  |---|---|---|---|---|
  | SCN1 | 0.23 \| 0.15 | 0.34 \| 0.25 | 0.40 \| 0.33 | 0.31 \| 0.23 |
  | SCN2 | 0.11 \| 0.55 | 0.07 \| 0.07 | — | — |
  | SCN3 | 0.43 \| 0.30 | 0.31 \| 0.20 | — | — |
  | SCN4 | 0.08 \| 0.06 | 0.05 \| 0.02 | — | — |

  The frequencies over-predict dephasing in SCN1 but under-predict it in SCN2–4. There is no single direction.
- **Frozen at the empirical C fit, deconvolved mixtures are worse** in SCN1–3 (e.g. SCN1 slice RMSE 0.053 vs 0.020
  floor). That is expected: the dynamics were fitted to the broadened distribution. A **refit with `floor-dc`** (server)
  is needed before concluding anything; the kinds are registered in `scn_model_fit` (`--kinds floor-dc,single-dc`).

### Risk 2: are the TTX slopes intrinsic? (`selfcons`; microscopic model C, empirical fit, 3 seeds)

| Slice | Full model ρ_S | Full model scale ratio | Coupling only ρ_S | Coupling only scale ratio | Noise only ρ_S | Noise only scale ratio | Noise only med \|s − ω\| |
|---|---|---|---|---|---|---|---|
| SCN1 | 0.49 | 1.10 | 0.92 | 0.14 | 0.55 | 1.40 | 0.042 c/d |
| SCN2 | 0.40 | 2.31 | −0.35 | 0.04 | 0.46 | 2.93 | — |
| SCN3 | 0.68 | 0.89 | 0.99 | 0.51 | 0.74 | 1.19 | — |
| SCN4 | 0.00 | 0.99 | 0.44 | 0.16 | 0.30 | 2.83 | — |

ρ_S is the Spearman correlation of the TTX-window phase slopes with the intrinsic ω. The scale ratio is the Cauchy
scale of the slopes divided by that of ω.

- **Coupling only:** the fitted coupling under TTX compresses the slope spread to 4–50 %. The cells partly lock,
  because K_s recovers (SCN1: ρ_ttx · K_pre ≈ 0.08 rad/h, about 4.6 K_c) and K_loc ≈ 0.035 rad/h.
- **Noise only:** Cauchy noise of scale γ gives each slope an error of scale γ, *independent of the window length*,
  because Cauchy increments do not average out. In OA, this noise is *mathematically identical* to extra Lorentzian
  frequency heterogeneity. The fitted γ (SCN1 empirical fit: 0.011 rad/h = 0.043 c/d) is as large as the whole
  observed frequency spread.
- **Verdict: model C is not self-consistent with using the TTX slopes as intrinsic frequencies.** If the model were
  true, the measured slopes would be only moderately related to the intrinsic ω (ρ_S 0.0–0.7). The γ term
  double-counts heterogeneity that the measured slopes already contain.

### Risk 3: does the limit-cycle window survive noise? (`lcnoise`; minimal model, pooled mixture, Δ_m → Δ_m + g)

At g = 0 the classification reproduces the PyCoBi window (SCN1 0.022–0.035 vs Hopf 0.0235 to homoclinic 0.0353).

- **SCN1, observed widths:** the window survives up to g ≈ 0.011 c/d and is gone at ≥ 0.015. The fitted noise is
  γ = 0.021 c/d under TTX (floor C fit) and γ u_res = 0.013 c/d after washout: **at both levels the window is gone.**
- **SCN1, deconvolved widths:** the window survives up to g ≈ 0.027 c/d, so it is present at both noise levels.
- **SCN3, observed widths:** a window only at g = 0. **Deconvolved:** a window up to g ≈ 0.008; the fitted γ of
  0.0085 c/d is borderline.
- **Verdict:** the limit-cycle (beating) prediction is **conditional** on the widths and the noise level, which are
  exactly the quantities risk 1 shows to be unidentified. Present observed widths (upper bound on heterogeneity) and
  deconvolved widths (lower bound) as a *bracket*. Claim the window only where it exists across the bracket.

### Consequences

- **Survives:**
  - The frozen comparison as a statement about the *measured* distribution, since its reference is the measured
    distribution.
  - The SCN1 (bimodal) vs SCN2 (unimodal) contrast in centres and weights.
- **Must be re-done or re-framed:**
  - Any quantitative K_c, limit-cycle window or near-K_c tongue.
  - The mechanistic reading of model C: the partial recovery of K_s under TTX and γ trade off against each other and
    against the broadened frequency spread.
- **Next steps:**
  - (a) A data-driven error estimate: split-half slopes per cell (first vs second half of the TTX window), with no
    synthetic noise model.
  - (b) A self-consistent noise treatment: either drop γ under TTX (the measured widths already contain the noise
    broadening), or fit the intrinsic distribution so that the model *generates* the observed slope distribution.
  - (c) A server refit of C with `floor-dc`, to test whether the K_s recovery and K_loc survive.

## 13. Premise tests for a revised frequency inference (2026-11-17, `scn_frequency_inference_tests.py`; outputs in `freq_inference/`)

### T1: phase diffusion vs peak-timing error, from the TTX peak intervals

Method: mean-free moments of the interval differences, so no synthetic noise model is involved.
- Under TTX the interval jitter is almost entirely **non-accumulating** peak-timing error:
  σ_m = 2.7 / 4.7 / 4.4 / 1.4 / 1.6 h for SCN1–5.
- Phase diffusion σ_D is not detectable (≈ 0) except in SCN4 (1.4 h).
- In the coupled epochs there are too few consecutive cycles to estimate it.
- **Caveat:** spurious extra peaks in the low-amplitude TTX traces would also inflate σ_m.

What this means for the per-cell frequencies:
- The per-cell frequency SE (median 0.03–0.09 c/d) is **as large as or larger than the observed spread** (half-IQR
  0.014–0.076 c/d).
- Two estimators of the same cells' frequencies (endpoints vs least squares) agree only with ρ = 0.48–0.81.
- **Per-cell TTX frequencies are imprecise, but unbiased.**
- Deconvolving with each cell's own Gaussian SE (Voigt maximum likelihood, M = 1) leaves **finite widths**:

  | Slice | Observed width (c/d) | Deconvolved width (c/d) |
  |---|---|---|
  | SCN1 | 0.040 | 0.017 |
  | SCN2 | 0.040 | 0.025 |
  | SCN3 | 0.068 | 0.040 |
  | SCN4 | 0.018 | 0.004 |
  | SCN5 | 0.012 | 0.001 |

  The M = 2 deconvolutions are unstable: outlier components appear near 0.6 c/d.
- **Because the noise does not accumulate, the population dephasing under TTX measures the true frequency spread.**
  For a Lorentzian, κ_d = Δ: SCN1 0.215/d gives 0.034 c/d, SCN3 0.50/d gives 0.080 c/d, SCN4 0.07/d gives 0.011 c/d.
  These lie between the observed and the deconvolved per-cell widths. So R(t) under TTX should constrain the
  *widths*, and the per-cell slopes the *centres and shape*.

### T2: the locked-state premise (ω_i vs the relative phase when coupled)

- In SCN1–3, faster cells lead before TTX and after washout:

  | Slice | ρ(φ_pre, ω̂) | ρ(φ_post, ω̂) |
  |---|---|---|
  | SCN1 | 0.29 | 0.33 |
  | SCN2 | 0.21 | 0.35 |
  | SCN3 | 0.13 | 0.17 |

  All are significant. The correlations are attenuated by the noisy ω̂.
- SCN4 and SCN5 show no relation.
- The relative phase before TTX predicts the one after washout: ρ = 0.30–0.64.
- The implied coupling K = 1/(slope·R) is about 0.2–1.3 rad/h. These are upper bounds, because of the attenuation.
- **Verdict:** the premise holds, but per cell it is too noisy to sharpen ω_i much. Its use is as a population-level
  constraint on K.

### T3: core vs shell (inner vs outer tercile of the distance from the lobe centroid)

- **In all 5 slices the outer tercile:**
  - **leads in phase** before TTX and after washout, by +0.3 to +1.9 h;
  - **dephases 1.5–6× faster** under TTX: κ_d is 0.36 vs 0.15 (SCN1) and 0.80 vs 0.24 (SCN2);
  - reaches a much lower minimum R;
  - is less coherent even when coupled.
- In SCN3 the outer cells drift steadily ahead of the inner ones under TTX, which means they are faster.
- **Caveats:**
  - There is no ceiling correction per tercile. Lower SNR at the edge would lower R but would not produce a mean
    phase lead.
  - The radius is only a stand-in for core vs shell.
- **Verdict:** strong support for a two-ensemble (core/shell) model. The core is coherent, slower and probably more
  strongly or residually coupled; the shell is faster and broader, and probably weakly coupled.

## 14. Two-ensemble (core/shell) model, first fits (2026-11-18, `scn_coreshell_targets.py`, `scn_coreshell_model.py`; outputs in `coreshell/`)

### Targets and checks

- Core = inner half of each lobe, shell = outer half; lobes pooled.
- **The ceilings of core and shell are equal**, so the shell's lower coherence is real.
  - When coupled: 0.96–0.99 for both.
  - Under TTX: equal.
  - After washout the shell lies below its ceiling (SCN1: 0.81 vs 0.97).
- **Abel's MIC networks agree with the split.**
  - Degree vs radius: ρ = −0.23 to −0.42 in all slices.
  - Core cells have 1.1–4× the shell's degree.
  - Unconnected cells: 30–71 % of the shell vs 21–40 % of the core.
  - Only 82–132 cells per slice could be matched by position.

### First fits

- Amplitude-linked noise is included: D₀ (A_pre/A_e(t))².
- The measured single-cell amplitudes fall to 10–30 % of pre-TTX under TTX. SCN4 drops as much as SCN1 but barely desynchronises.
- **The directed model beats the symmetric one** in SCN1, SCN3 and SCN4 (loss 6.3 → 1.1, 3.5 → 1.8, 2.8 → 1.6 ×1e-3). There is no gain in SCN2 and SCN5.
- **Slice RMSE** (data vs model):

  | | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
  |---|---|---|---|---|---|
  | Directed core/shell | 0.024 | 0.077 | 0.033 | 0.021 | 0.031 |
  | Model C (for comparison) | 0.019 | 0.021 | 0.024 | 0.026 | — |

- SCN3 strongly favours the directed structure: K_cc = 1.6, K_cs = 0.018, ε = 0.03. In words, a strongly coupled core with a weakly driven shell. Its core–shell phase excursion is partly captured.

### Problems

1. **Resynchronisation after washout is too slow** (SCN2, SCN3). ρ_post goes to its bound of 3 with τ = 0.5 h, so the fit wants a rebound, as model C had.
2. **Block vs noise is not identifiable in SCN1.** The fit keeps full coupling under TTX (ρ_ttx = 1) and desynchronises through amplitude noise alone; after washout the coupling decays to 5 %. That is biologically implausible.
3. Many parameters sit at their bounds: K_cc = 2, K_g = 0.3, ρ_post = 3.
4. The shell's steady phase drift ahead of the core under TTX in SCN1 (to +6 h) is not reproduced.

## 15. Core/shell fits with the user's coupling time course (server scan, 2026-11-18)

- **Coupling time course:** block at t_ttx → linear recovery ramp from t_rec → washout level → relaxation to the
  post-washout level.
- **D₀ scan** (shared D₀, directed model), total loss:

  | D₀ | 2e-4 | 5e-4 | 1e-3 |
  |---|---|---|---|
  | Total loss (×1e-3) | 11.2 | 9.7 | 8.2 |

  The best D₀ (1e-3) is at the edge of the scan. SCN2 drives the trend; SCN1 is best at 5e-4.
- **Slice RMSE at D₀ = 1e-3:**

  | | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
  |---|---|---|---|---|---|
  | Directed | 0.023 | 0.030 | 0.024 | 0.022 | 0.015 |
  | Model C | 0.019 | 0.021 | 0.024 | 0.026 | — |

- **The directed model beats the symmetric one in every slice**: loss 6.3 → 1.0, 8.2 → 3.5, 2.1 → 0.85,
  3.6 → 1.4 and 2.2 → 1.5 (×1e-3). The symmetric model cannot separate core and shell (RMSE ≈ 0.1 in SCN1/2).
- **The asymmetry is in the input: the core receives stronger coupling than the shell.**

  | | SCN1 | SCN2 | SCN3 |
  |---|---|---|---|
  | K_cc (rad/h) | 0.18 | 2.6 | 0.032 |
  | K_cs (rad/h) | 0.064 | 0.41 | 0.009 |

  The shell's output factor ε sits at 1 in SCN1–4, so a weak shell output is not supported.
- **SCN2's early recovery is captured.** The ramp starts 107 h before washout, from a complete block. SCN3's starts
  54 h before washout, with a strong rebound (f_wash 7.9, f_post 2.6).
- **Open problems:**
  1. SCN1 still has no block at D₀ = 1e-3 (f_ttx = 1). At 5e-4 it has a partial block (f_ttx = 0.47) and a slightly
     lower loss.
  2. SCN1's shell drifting ahead under TTX (to +6 h) is not reproduced. A drift from the core–shell frequency
     difference requires a block, so the Δψ term (weight 1e-3, only where both R > 0.3) is too weak to arbitrate
     between block and noise.
  3. Several parameters sit at their bounds: ε, K_g → 0, and the width factors s_c and s_s at 0.05 or 2 in
     SCN2/4/5.
  4. The implied noise is large: D₀·q reaches about 0.1 rad/h under TTX (q ≈ 100 in SCN1). This contrasts with the
     undetectable accumulating phase diffusion in the interval test (§13, T1), and it would make the TTX dephasing
     noise-dominated rather than set by the frequency distribution.

## 16. Phase term weighted by sampling error, ε = 1 (local, D₀ = 1e-3, 16 starts, 2026-11-18)

**SCN1 now has a block, but at a cost in coherence fit.**
- The TTX block is now partial (f_ttx = 0.11; before, f_ttx = 1).
- The coupling *declines further* during TTX: the ramp runs from 0.11 down to f_wash = 0.027, starting
  108 h before washout. After washout it jumps to 0.6.
- A strong TTX-insensitive local coupling (K_g = 0.19) keeps each ensemble internally coherent. With the core–shell
  coupling blocked, core and shell then drift apart, and the shell runs ahead (model +2 h; data up to +6 h).
- The coherence fit worsens: slice RMSE 0.023 → 0.039, and the shell after washout is too high (0.90 vs 0.81).
- Both width factors are at their upper bound of 2.

**The other slices:**
- SCN2 is unchanged.
- SCN3 is similar. Its phase term (2.5e-3) is now dominated by the phase wrap near the coherence minimum.
- SCN4 and SCN5 are fitted well, but with degenerate width factors (s = 0.05) and K_g at its bounds.

**Identifiability:**
- τ_post sits at its lower bound (0.5 h) in SCN1, SCN2 and SCN4. The ±24 h mask around washout hides how fast
  coupling recovers.
- With 16 starts, the best loss is reproduced less consistently than with 32 (SCN5: 1.8 vs 2.5 ×1e-3 before the
  polish).

## 17. Server fits, width factors in [0.02, 4], τ_post = 2 h, 32 starts (2026-11-18)

**Total loss:** 11.6e-3 at D₀ = 5e-4 vs 14.7e-3 at 2e-3. The 1e-3 run on the server was not done; the existing
1e-3 files are the old local setup.

**At D₀ = 5e-4:**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|---|
| Slice RMSE | 0.025 | 0.019 | 0.026 | 0.025 | 0.029 |

The starts agree (the top three are within 0.01e-3 in SCN1–4).

**SCN1 now tells a coherent story:**
- complete TTX block (f_ttx at its lower bound);
- a TTX-insensitive local coupling (K_g = 0.13) keeps each ensemble coherent;
- core and shell drift apart: model +2.8 h, data up to +6 h, with phase term 0.25e-3;
- a strong rebound at washout (f_wash at its bound of 10, i.e. 0.5 rad/h), relaxing to 0.47 × K_pre.

**SCN2:** a complete block, recovery starting under TTX, and the core receiving more than the shell
(K_cc = 2.6 vs K_cs = 0.77).

**The width factors run to opposite bounds:**
- core → 0.02 in SCN1, SCN4 and SCN5 (SCN3 at 2e-3);
- shell → 4 in SCN1, SCN2, SCN4 and SCN5.

So the core–shell difference under TTX is explained by a near-zero core width and a much broader shell, instead of
by the slope-derived mixtures or by coupling. The input asymmetry K_cc > K_cs is now inconsistent across slices: in
SCN1 0.050 vs 0.049, in SCN5 0.59 vs 0.67. Widths and coupling trade off against each other.

**Artefact:** SCN5 shows a spike at washout, where the rebound reaches its bound of 10 with τ_post = 2 h. It lies
behind the mask.

**Proposal:**
- Share one width factor between the ensembles, so that the core–shell frequency differences come from the data.
- Give each ensemble its own local coupling, K_g,c and K_g,s.
- Cap f_wash.

## 18. dirg: shared width factor, ensemble-specific local coupling, rebound cap 5 (server, 2026-11-18)

**Total loss:** 10.78e-3 at D₀ = 2.5e-4 and 11.36e-3 at 5e-4, against 11.60e-3 for dir at 5e-4 with the same number
of parameters. The starts are consistent.

**Slice RMSE at D₀ = 2.5e-4:**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|---|
| Slice RMSE | 0.024 | 0.012 | 0.027 | 0.025 | 0.027 |

SCN1's core–shell drift is reproduced up to +3 h.

**The input asymmetry is now consistent: the core receives more TTX-sensitive coupling than the shell in SCN1–4.**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|---|
| K_cc / K_cs (rad/h) | 0.37 / 0.068 | 2.5 / 1.34 | 0.049 / 0.014 | 2.55 / 0.25 | 0.67 / 0.76 |
| Ratio | 5.4× | 1.9× | 3.4× | 10× | ≈ 1 |

**Local (TTX-insensitive) coupling is larger in the core** in SCN1, SCN2, SCN4 and SCN5:

| | SCN1 | SCN2 | SCN4 | SCN5 |
|---|---|---|---|---|
| K_g,c / K_g,s (rad/h) | 0.11 / 0.065 | 0.045 / 0 | 0.21 / 0.12 | 0.085 / 0 |

SCN3 is reversed (0.005 vs 0.018).

**The width factor exceeds 1:** s = 3.5 (SCN1), 4 (SCN2, at its bound), 1.0 (SCN3), 1.2 (SCN4), 1.3 (SCN5).
- The model needs more dephasing than the slope-derived widths give.
- This rises as D₀ falls, so noise and width share one dephasing budget.
- In SCN1, s = 3.5 widens each cluster to about 0.07 c/d against a separation of 0.09 c/d. That is close to the point
  where the mixture stops being bimodal, which matters for the bimodal story.
- Peak-timing error makes the measured slope spread *larger* than the intrinsic one, so s > 1 cannot be measurement
  error. It points to extra dephasing that the model is missing, or to the fast drop after TTX application being
  absorbed into the widths.

## 19. dirg at D₀ = 1e-4 and 0 (server, 2026-11-18)

**Total loss** (×1e-3):

| D₀ | 5e-4 | 2.5e-4 | 1e-4 | 0 |
|---|---|---|---|---|
| Total loss | 11.36 | 10.78 | **10.56** | 10.94 |

**The amplitude noise barely matters.** D₀ = 0 is within 4 % of the best value, so the noise term can be dropped.

**The width factor goes to its bound** (s = 4) in SCN1 and SCN2 at D₀ ≤ 1e-4.
- In SCN1 that widens each cluster to a half-width of about 0.076 c/d, against a separation of 0.094 c/d.
- For equal Lorentzians the mixture is bimodal only if the separation exceeds 2γ/√3 ≈ 0.088, so SCN1's bimodality is
  effectively gone.

**Robust across D₀:**
- TTX blocks the coupling completely (f_ttx at its lower bound) in SCN1–3.
- SCN1 and SCN3 show a strong rebound at washout (f_wash at the cap of 5).
- The core receives more coupling than the shell in SCN1, SCN3 and SCN4 (about 3.5–11×).

**Not robust:**
- SCN2's coupling asymmetry (1.9× at 2.5e-4, 0.84× at 0).
- The core-vs-shell local coupling in SCN3 and SCN4, which flips sign.
- SCN1's u_rec stays at its start value of 0.8 at every D₀, so the recovery onset is not identifiable there.
- SCN3's phase term (≈ 2.2e-3) stays the largest single error: the model does not follow the phase wrap at the
  coherence minimum.

## 20. Intrinsic-frequency figure, step 1 of the revised plan (2026-11-25, `scn_frequency_figure.py`)

Figures: `writeup/scn_frequency_inference_{epoch,wavelet}.{png,pdf,json}`.

**Method.**
- Per-cell frequencies come from regressing peak times on cycle number. Their SE comes from the residual scatter,
  shrunk towards the slice pool.
- Phase prediction uses one minimal Kuramoto model throughout:
  - for TTX, integrated from the measured phases at the midpoint of the condition;
  - for pre and post, at its locked fixed point.
- The synthetic validation feeds known frequencies through the same pipeline.
- The wavelet peaks follow Abel et al.: a level-4 db8 detail (16–32 h band) and plain band maxima. A prominence
  threshold rejected real TTX peaks because the whole-trace band leaks into the TTX edges.

**Epoch method:**
- **Coupled conditions:** the frequency spread equals the SE (pre: spread 0.002–0.014 vs SE 0.006–0.018 c/d; post:
  0.005–0.008 vs 0.004–0.006), so the cells are locked and the spread is measurement error.
- **TTX:**

  | | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
  |---|---|---|---|---|---|
  | Spread (c/d) | 0.040 | 0.090 | 0.085 | 0.020 | 0.013 |
  | Median SE (c/d) | 0.031 | 0.051 | 0.047 | 0.024 | 0.018 |

  An intrinsic spread is resolvable in SCN1–3; in SCN4–5 it is indistinguishable from the error.
- **Validation:** the TTX SEs are calibrated in the core (robust z-SD 1.0–1.16; estimated vs true ρ = 0.74; median
  error 0.017 c/d), but there are heavy tails: 1–22 % of cells have |z| > 3, i.e. cycle slips. SCN1's true bimodal
  distribution is recovered.
- **Phase prediction is weak:**
  - In the coupled conditions, frequencies from the same condition explain a little of the locked pattern (diagonal
    0.05–0.33).
  - TTX frequencies explain 0.06–0.10 of the pre and post patterns in SCN1/2.
  - The TTX diagonal is negative everywhere. Frequencies from half of the TTX window (2–3 cycles) are too noisy
    relative to the spread, so this is not evidence for unstable frequencies.

**Wavelet method:**
- The TTX distributions are broader (SCN1 spread 0.094) and distorted. The synthetic test shows spurious mass at
  0.8–0.9 c/d for SCN1.
- The SEs are mis-calibrated in pre and post (robust z-SD up to 3.5): the smoothing correlates the timing errors.
- **The epoch method is the better frequency estimator.**

**Implication for step 2:** the error model needs a heavy-tailed (outlier) component.

## 21. Step 2: deconvolving noise-floor fit, first run (2026-11-25, `scn_deconvolution.py`; outputs in `deconvolution/`)

**Error model**, calibrated on the synthetic validation:

| | Gaussian scale c | Outlier fraction π_o | Outlier scale σ_o (c/d) |
|---|---|---|---|
| Epoch | 0.98 | 0.10 | 0.23 |
| Wavelet | 1.14 | 0.12 | 0.10 |

**Synthetic recovery, epoch method** (true M recovered, naive vs deconvolved):
- Bimodal: 100 % vs 100 %. Smallest width 0.018 vs 0.004, true 0.012: the naive fit overestimates the width and the
  deconvolved fit underestimates it.
- Broad unimodal: 67 % vs 67 %. Width 0.039 vs 0.020, true 0.025.
- Narrow unimodal: 50 % vs 33 %. The deconvolved fit overcounts with zero-width components.

**Synthetic recovery, wavelet method:** the deconvolved fit fails, with D above the floor and spurious zero-width
components. The independent-Gaussian error model is wrong for wavelet peaks, whose timing errors are correlated.

**Data, epoch method:**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|---|
| Naive M* | 2 | 2 | 2 | 1 | 2 |
| Deconvolved M* | 1 | 2 | 2 | 1 | 2 |
| Deconvolved M* = 1 in bootstrap | 57 % | — | — | — | — |

- **SCN1:** after deconvolution, M* = 1 is preferred (γ = 0.020 c/d), so SCN1's bimodality is MARGINAL given the
  errors.
- **SCN2/3:** the second component sits at 0.56–0.64 c/d (≈ 40 h). That looks like cycle-slip artefacts (a missed
  peak not counted) rather than biology, and the outlier model does not absorb them.
- **SCN4:** deconvolved width 0.003.
- **SCN5:** the deconvolved fit is degenerate (zero-width components).

**Conclusions:**
1. Deconvolving widths smaller than the error is ill-posed. The fit then drives widths to zero and adds components,
   so it needs regularisation, e.g. a width prior or a profile likelihood with intervals.
2. The error model should be calibrated per slice. Slices differ in SNR.
3. Cycle slips must be handled at the source: a missed-peak check, or rejecting cells with an implausible TTX period.
4. Use the wavelet method only with a correlated-error model, or report it naive.

## 22. Cycle-slip handling + naive noise-floor fits with bootstrap (2026-11-25)

**Cycle-slip handling.** Cycles are now counted against a slice-wide reference period, extra peaks are dropped, and
cells with out-of-band periods are excluded. The ≈0.6 c/d modes are gone. Epoch frequencies now agree with the
original phase-slope estimates (per-cell r = 0.65–0.82); wavelet frequencies do not (r = 0.06–0.50). SCN2 (epoch)
loses 57/261 cells, which have out-of-band periods.

**Naive fits, epoch method** (M*, bootstrap share of M*, B = 50):

| Slice | M* (share) | Centres (c/d) | Widths (c/d) | 95 % CI |
|---|---|---|---|---|
| SCN1 | 2 (100 %) | 0.93 / 0.99 | 0.017 / 0.029 | separation 0.053–0.068 |
| SCN2 | 1 (84 %) | 0.984 | 0.037 | width 0.032–0.043 |
| SCN3 | 2 (98 %) | 0.95 / 1.05 | 0.030 / 0.039 | separation 0.08–0.13 |
| SCN4 | 1 (44 %; M = 2 in 56 %) | 0.968 | 0.019 | width 0.016–0.020 |
| SCN5 | 2 (96 %) | 0.961 / 0.983 | 0.006 / 0.012 | separation 0.016–0.032, overlapping (narrow) |

**Recovery, epoch method (naive):**
- Bimodal: M = 2 in 100 %, widths overestimated (0.020–0.023 vs a true 0.012).
- Broad unimodal: M = 1 in 75 %, width 0.030–0.034 vs a true 0.025.
- Narrow unimodal: M = 1 in 58 %, width about 0.015 vs a true 0.004.

So naive widths are upper bounds, inflated by the per-cell error (≈ 0.015 c/d floor). Modality is reliable for
separations ≳ 0.05 c/d, and spurious second modes appear when the distribution is narrow (SCN4/5).

**Wavelet method:** recovery is poor (broad unimodal → M = 2 in 92 %).

## 23. Core vs shell: frequencies by lobe and position, epoch method (2026-11-25, `scn_coreshell_frequency.py`)

Figure: `writeup/scn_core_shell_frequency.{png,pdf,json}`.

**Method.**
- Position = radial rank within the lobe.
- Location test = Mann–Whitney z of the lobe-centred TTX frequencies, shell vs core, scanned over the threshold q*.
- 2000 within-lobe permutations, maximum over thresholds (scan-corrected).

**Shell faster: pooled max z = 7.2 at q* = 0.35, scan-corrected p = 0.0065.**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|---|
| z at q* | +1.9 | −0.2 | +2.5 | +3.3 | −0.2 |
| Core / shell median (c/d) | 0.962 / 0.976 | — | 0.966 / 1.002 | 0.963 / 0.973 | — |

q* = 0.35 is near the low edge of the scanned grid (0.30–0.70), so the core boundary may be even more central.

**The measurement error does not depend on position:** median SE in core vs shell is 0.026 vs 0.025 (SCN1) and
0.034 vs 0.035 (SCN3). So the shell's larger spread is INTRINSIC. Error-corrected spread, core / shell (c/d):

| SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|
| 0.037 / 0.056 | 0.022 / 0.050 | 0.053 / 0.085 | 0 / 0.012 | 0 / 0.004 |

**Lobes do not differ systematically:** median difference |ΔA−B| ≤ 0.015 c/d; p < 0.05 only in SCN4 (0.033).

**Modality lives in the shell.**

| | Core M* (support) | Shell M* (support) | Shell centres (c/d) |
|---|---|---|---|
| SCN1 | 1 (60 %) | 2 (100 %) | 0.927 / 0.995 |
| SCN3 | 1 (77 %) | 2 (100 %) | 0.949 / 1.053 |
| SCN2 | 1 | 1 | — |
| SCN4 | 1 | 1 | — |
| SCN5 | 1 | 2 (73 %; narrow, overlapping, likely spurious) | — |

**Interpretation:** a slow, homogeneous core (≈ 0.96 c/d) and a faster, broader shell. In the bimodal slices the shell
contains a slow cluster aligned with the core plus a fast cluster (≈ 1.0–1.05 c/d). SCN4/5 are homogeneous throughout.

## 24. Mirror-symmetric core/shell geometry (2026-11-25, `scn_coreshell_geometry.py`; `writeup/scn_core_shell_geometry.*`)

Literature basis: each nucleus has its own ventral(-lateral) core and a dorsomedial shell, and the two nuclei are
mirror images. Hence per-lobe but mirror-symmetric models. Score = 10-fold CV R² of a two-group step function, with
1000 within-lobe permutations.

**10-fold CV R²:**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 | Pooled Σ (p) |
|---|---|---|---|---|---|---|
| Centred radial | −0.01 | −0.02 | 0.00 | 0.02 | 0.01 | 0.006 (0.025) |
| Mirror planar | 0.12 (p .001) | −0.03 (ns) | 0.025 (p .03) | 0.14 (p .001) | 0.03 (p .02) | 0.29 (0.001) |
| Mirror offset radial | 0.08 | — | 0.025 | 0.175 | 0.027 | 0.27 (0.001) |

**The planar model is the parsimonious winner.** The centred radial model explains essentially nothing out of sample.

**What the split finds:** a minority group at one end of the axis, 20–25 % of cells (45 % in SCN5), that is faster by
0.03–0.05 c/d.
- In SCN1, SCN4 and SCN5 this group lies within 14–25° of the axis perpendicular to the inter-lobe line, i.e. the
  dorsoventral axis if the lobes sit side by side. In SCN3 it is at 60°; SCN2 is not significant.
- **In all five slices the fast group has the lower MIC degree:**

  | | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
  |---|---|---|---|---|---|
  | Fast group | 5.6 | 1.5 | 0.5 | 3.3 | 2.2 |
  | Rest | 7.3 | 4.1 | 4.2 | 5.4 | 9.3 |

  So the fast group is SHELL-like (sparsely connected) and the rest contains the hubs. This agrees with the shorter
  period of isolated dorsal SCN (Noguchi et al. 2004, via Leise et al.).

**Labelling (fixed):** shell = the faster group, MIC-confirmed. After relabelling the core is bimodal in SCN1 (0.927 / 0.981), SCN3 and SCN4 (spread small),
and the shell is unimodal and fast (SCN1 1.018, SCN3 1.038, SCN4 0.997 c/d).

**Modality:** SCN1 and SCN3 bimodality persists in the slow majority (0.93 / 0.98 and 0.95 / 1.05), so the fast mode
is only partly spatially segregated.

**R² is modest.** Per-cell error variance is about half of the observed variance, so the attainable R² is ≲ 0.5.

## 25. Four-ensemble model, first server fits (2026-11-25, `scn_coreshell4.py`; outputs in `coreshell4/`)

**Setup:** fixed per-ensemble naive mixtures (planar mirror split); literature-constrained coupling; one TTX
multiplier; no noise and no width factors. Models: base (9 parameters) and tr (+ TTX-onset transient, 11).
Total loss: base 37.6e-3, tr 33.9e-3. The starts agree.

**Slice RMSE:**

| | SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|---|
| base | 0.053 | 0.058 | 0.044 | 0.023 | 0.027 |
| tr | 0.037 | 0.036 | 0.040 | 0.039 | 0.022 |
| Model C (with free noise and lobe transient) | 0.019 | 0.021 | 0.024 | 0.026 | — |

The four-ensemble numbers also include core and shell R per lobe.

**What works (base, frequencies alone):**
- **TTX block:** complete in SCN1–3 (f_ttx at its lower bound); 1 % residual in SCN4/5.
- **Shell–core drift under TTX** in SCN1/2/3 (shell drifting ahead to +6 h) is reproduced from the measured
  core/shell frequency difference alone.
- **The post-washout shell lead** of +2–4 h (SCN1/3) is reproduced.
- **The small TTX dips of SCN4/5** follow from their narrow distributions.

**Coupling hierarchy:** K_cc ≫ K_cs. The core→shell coupling is WEAK: 0.013–0.035 rad/h in SCN1–3.
- This is required by the 2–4 h shell lead: φ ≈ Δω / (K_cs R) with Δω ≈ 0.016 rad/h.
- It conflicts with the "dense core→shell projection" of the literature, unless the projection is anatomically dense
  but weak in effective phase coupling.
- K_ss > K_cs in SCN1–3.
- ε is inconsistent: at its bound of 0.3 in SCN3–5, 0 in SCN2, 0.08 in SCN1.

**Problems:**
1. The fast early TTX drop in SCN1/2 cores is missed by base; tr needs g_tr = 0.02–0.03 rad/h with τ = 5–24 h there,
   and none in SCN3.
2. The shell targets are noisy (21–52 cells per lobe), so shell RMSE is 0.04–0.15.
3. SCN4/5 coupling levels are not identifiable (homogeneous): parameters at bounds and a washout spike in SCN4.
4. f_wash sits at its cap (5) in SCN1–3, i.e. a strong rebound.

## 26. Four-ensemble model v2 (cell-count-weighted errors, ε ≤ 1; server, 2026-11-25)

**Total loss** (×1e-3; not comparable with v1, because the weighting changed): base 24.4, tr 20.0.

**Slice RMSE, tr:**

| SCN1 | SCN2 | SCN3 | SCN4 | SCN5 |
|---|---|---|---|---|
| 0.022 | 0.033 | 0.032 | 0.026 | 0.025 |

That is close to model C.

**Couplings** (rad/h; range = starts within 5 % of the best loss):

| | Model | Pre-TTX K_cc | Pre-TTX K_cs | Pre-TTX K_ss | Post-washout K_cc | Post-washout K_cs | Post-washout K_ss |
|---|---|---|---|---|---|---|---|
| SCN1 | base | 0.157 [0.14–0.16] | 0.031 | 0.056 | 0.109 | 0.022 | 0.039 |
| SCN1 | tr | 0.272 [0.27–0.29] | 0.037 | 0.086 | 0.162 | 0.022 | 0.051 |
| SCN2 | base | 0.18 [0.12–0.18] | 0.015 | 0.033 | 0.211 [0.19–0.26] | 0.018 | 0.038 |
| SCN2 | tr | 0.45 [0.37–0.78] | 0.026 | 0.086 | 0.242 [0.21–0.25] | 0.014 | 0.046 |
| SCN3 | base | 0.735 | 0.015 | 0.159 | 0.88 | 0.018 | 0.19 |
| SCN3 | tr | 1.64 [1.53–1.68] | 0.016 | 0.20 | 1.97 | 0.019 | 0.24 |

**Robust:**
- Core → shell is WEAK, 0.015–0.037 rad/h, and stable across starts and models.
- K_sc = 0 in SCN1/2 (ε → 0).
- TTX blocks completely (f_ttx < 0.03).

**Model-dependent:** K_cc changes by 1.7–2.4× between base and tr. Before TTX the core sits at its measurement ceiling,
so K_cc is constrained mainly from below. Post-washout K_cc is better constrained in SCN1/2.

**Unidentifiable:**
- SCN4/5 (homogeneous): degenerate solutions, e.g. SCN4 cores coupled only through the shells (K_cs = K_sc = 2.75,
  K_cc ≈ 0); SCN5 has its post-washout level at the bound.
- ε at its bound of 1 in SCN3–5 (irrelevant for SCN3, where K_cs is tiny).

**Artefacts:** spikes at washout where f_wash sits at its cap of 5 with τ_post = 2 h (SCN3/5). They lie behind the
mask.

## 27. Downstream dynamics of the four-ensemble network (2026-11-25, `scn_coreshell4_dynamics.py`; `coreshell4/dynamics_{tr,base}/`)

**Reference:** the post-washout coupling of the tr fits (base = sensitivity); x = κ/κ_c (overall coupling scale
relative to the incoherence threshold). SCN4/5 use the median structure and x of SCN1–3.

**x_post:**

| | SCN1 | SCN2 | SCN3 | SCN4/5 |
|---|---|---|---|---|
| tr | 7.8 | 12.8 | 76 | 12.8 |
| base | 5.2 | 11.2 | 34 | 11.2 |

**Two transitions as the coupling scale increases:**
1. At x ≈ 1 the cores synchronise.
2. Far above it, the shells lock to the cores (x ≈ 4–60). In between is a broad window where the shells beat relative
   to the cores (R oscillates).

**The fitted networks sit at the upper edge of that window:**
- SCN1: tr inside (window up to 8.1, x_post 7.75); base inside (5.37 vs 5.22).
- SCN2 and SCN3 are just past it: SCN2 10.3 vs 12.8; SCN3 60 vs 76.
- So the intact SCN is close to the shell-locking transition. That fits the weak, lagging shell coherence after
  washout.

**Entrainment, with light to the cores only:**
- At x_post, "cores locked, shells drifting" covers 19–30 % of the (f_d, F) grid against 6–18 % for "all locked".
- Near threshold (x = 1.2), all locked covers 48–60 %.
- This is a model counterpart of the forced desynchrony of ventral vs dorsal SCN under non-24-h light cycles
  (de la Iglesia et al. 2004, recalled — verify).

**Jet lag:** shells re-entrain more slowly than cores and can take the other direction (SCN4). The re-entrainment
times are NOT reliable yet: the hourly phase error ripples by about ±1 h (sub-daily modulation), so the 1-h criterion
fails. Use daily-averaged phases. The SCN1 base fits never meet the criterion (shell beating).

**Robust between tr and base:** the two-transition structure, x_post near shell locking, and the entrainment classes.

**Jet lag, fixed (daily-averaged phases):**

Re-entrainment with the tr couplings (days, west 4–8 h / east 4–12 h):

| | Cores | Shells |
|---|---|---|
| West | 4–13 | 8–18 (SCN5 up to 56) |
| East | 5–17 | 9–41 |

- Shells re-entrain 3–20 d after the cores.
- The SCN5 shell (median coupling, weakly locked) is slowest.
- Shells can take the other direction (SCN4, SCN5 at +8 h).
- The coherence dip is largest for eastward shifts (R_min 0.59–0.73 at +8 h in SCN1/3/4).

**base sensitivity:** close to tr except SCN1. There x_post = 5.2 lies inside the beating window, the shells never
settle (≈ 55 d, R_min 0.68 for every shift), so the SCN1 jet-lag results hinge on where x_post sits relative to the
shell-locking edge → PyCoBi validation (step 2).

## 28. PyCoBi validation of the shell-locking transition (2026-11-25, `scn_coreshell4_pycobi.py`; `coreshell4/pycobi/`)

**Method:** time rescaled by 100, to work around the PyRates Fortran line-wrap bug with scientific literals.

**The locked branch ends in a FOLD (LP) at the shell-locking transition**, at the edge of the sweep's beating window:

| | tr fold | tr x_post | tr x_post / fold | base fold | base x_post | base x_post / fold |
|---|---|---|---|---|---|---|
| SCN1 | 8.31 | 7.75 | 0.93 (just unlocked) | 5.46 | 5.22 | 0.96 (unlocked) |
| SCN2 | 10.43 | 12.83 | 1.23 | none | 11.19 | — |
| SCN3 | 60.4 | 76.3 | 1.26 | 27.6 | 34.0 | 1.23 |

- In SCN2 with base there is no fold: the shells lock gradually, without a bifurcation.
- **Fold type:** in SCN1 base, the stable limit cycle (shell beating) continued from the low-coupling Hopf points
  reaches the fold with diverging period (up to 2·10⁴ h). So the transition is a saddle-node on an invariant circle
  (SNIC)-like locking: below it the shells drift relative to the cores, with a beat period → ∞ at the fold.

**Conclusion:** the fitted intact networks sit within 7–26 % of the shell-locking SNIC, on either side (SCN1 just
below it, SCN3 above it; SCN2 depends on the model).
- Near the fold the beat period is weeks, which is indistinguishable from locking within the ~1-week post-washout
  recording.
- Shell locking, shell lead, re-entrainment and partial entrainment are therefore all sensitive to coupling changes
  of order 10–25 %.

**SNIC check (`scn_coreshell4_snic.py`; `coreshell4/pycobi/snic_scaling.*`):** below every fold, the shell–core beat
period scales as d^(−0.49…−0.50) (d = 1 − x/x_f, over 0.3–20 %; periods 500 h → 4–7·10³ h).
- Cases: SCN1 tr and base (lobe A), SCN2 tr (lobe A), SCN3 tr and base (the LOBE-B shell unlocks; the lobe-A shell
  stays locked).
- **The shell-locking transition is a saddle-node on an invariant circle in all cases.**

## 29. Envelope / baseline as a coupling proxy: diagnostic (2026-11-30, `scn_coupling_proxy.py`; `coupling_proxy/`)

**Proxy:** per-cell relative envelope A/B (noise-corrected, normalised to pre-TTX), median per four-ensemble group,
compared with the fitted ρ(t) (v2 tr / base).

**Correlation of log P with log ρ:** 0.77–0.95, but it is dominated by the step at TTX application, so it is a weak
test.

**What the proxy shows:**
- **Under TTX:** P drops to 0.2–0.4 (SCN1–3), not to the fitted ρ_ttx ≈ 0.003–0.03. Either the mapping is strongly
  nonlinear (ρ ≈ P^β with β ≈ 3), or there is a coupling-independent amplitude floor (uncoupled cells keep some
  rhythm).
- **No recovery under TTX:** P is flat or slowly declining in SCN1–3. That contradicts the fitted ramp in coupling,
  which starts 1–4 days before washout.
- **No rebound at washout:** P steps back up without overshoot, against the fitted f_wash = 5. The washout window is
  masked, and medium changes affect it.
- **Post-washout levels match tr:**

  | | SCN1 | SCN2 | SCN3 |
  |---|---|---|---|
  | Proxy P | 0.53–0.73 | 0.50–0.70 | 1.15–1.35 |
  | tr f_post | 0.60 | 0.53 | 1.20 |

- **SCN4:** shell P collapses to 0.05–0.09 against 0.24 in the core, so the shells lose rhythmicity more under TTX.
- **Noise correction changes little.** The baseline B/B_pre drops to 0.4–0.6 under TTX and steps back at washout.
  Those steps are medium-change-contaminated, so B is not usable across epochs.

**Implication:** the proxy supports the block and the post-washout coupling levels. It does NOT support the fitted
recovery ramp or the rebound, which carried the resynchronisation timing in the fits.

**Next test:** a proxy-driven fit, ρ(t) = (P(t)/P_pre)^β with β shared across slices (optionally an amplitude floor
P_0). It tests whether the resynchronisation timing can be explained without the ramp and rebound.

## 30. Proxy-driven coupling fits (2026-11-30, server; `scn_coreshell4.py` models px / pxtr / pxtr_b*; `coreshell4/`)

**Model:** ρ(t) = max((P(t+lag) − P0)/(1 − P0), 1e-4)^β, where P is the slice-median relative envelope from §29. The
proxy replaces the parametric TTX / ramp / rebound / post time course. pxtr adds the TTX-onset transient.
pxtr_b{1.5,2,3,4,6} fix one shared β.

**Total loss (×10⁻³, v2 weights):**

| tr | base | px | pxtr | b1.5 | b2 | b3 | b4 | b6 |
|---|---|---|---|---|---|---|---|---|
| 16.7 | 20.6 | 22.5 | 20.7 | 25.6 | 27.2 | 31.7 | 54.9 | 352 |

Per slice, pxtr vs tr: SCN1 7.0 vs 3.5 · SCN2 6.1 vs 7.3 · SCN3 4.4 vs 3.1 · SCN4 3.2 vs 2.7.

**Free pxtr parameters:**

| | β | P0 | lag (h) |
|---|---|---|---|
| SCN1 | 0.30 | 0.23 | 24 |
| SCN2 | 4.1 | 0 | 48 (at bound) |
| SCN3 | 0.73 | 0.5 (at bound) | 26 |
| SCN4 | 2.2 | 0 | 8 |

**Coupling multiplier ρ, median over the TTX epoch → post-washout:**

| | pxtr | tr |
|---|---|---|
| SCN1 | 0.063 → 0.87 | 0.028 → 0.60 |
| SCN2 | 0.0009 → 0.11 (pre K_cc 4.2, so absolute post K_cc ≈ 0.47) | 0.026 → 0.53 |
| SCN3 | 0.0013 → 1.0 | 0.0028 → 1.2 |

**Reading:**
1. With no ramp or rebound, the proxy reproduces the slice-R decline and the resynchronisation timing in SCN1–3.
   SCN2 is even slightly better than tr. Neither the ramp nor the rebound is needed. The timing comes from a lag of
   about 1 day: the envelope trails the coupling by ~24–26 h (SCN1, 3), consistent with single-cell amplitude
   relaxation.
2. The proxy loses mainly in lobe and core/shell detail: SCN1 shell resynchronisation is too slow, SCN2 post-washout
   lobe R is ~0.85 against ~0.95, and SCN3 R drifts late because P declines.
3. The envelope-to-coupling mapping is not universal. Free β spans 0.3–4.1, P0 and lag hit their bounds, and the
   shared-β profile rises monotonically from 1.5 upward, so it is not a calibrated readout across slices.
4. Robust across all models: post-washout K_cs is weak (0.015–0.15 rad/h), and the post-washout absolute coupling
   level agrees.
5. SCN4 stays degenerate (K_cc → 0, K_cs carries the coupling).

## 31. Lobe asymmetry of shell desynchronisation under TTX (2026-11-30, `scn_lobe_dephasing.py`; `coreshell4/lobe_dephasing/`)

**Question:** in SCN1 and SCN3, the shells of lobe A and B desynchronise differently under TTX. Is that set by
frequencies or by residual coupling, and does it justify a lobe-specific coupling parameter?

**Late-TTX shell R, lobe A / lobe B** (last 2 days before washout):

| | data | tr fit | ρ = 0 during TTX | linear drift of measured cells |
|---|---|---|---|---|
| SCN1 | 0.14 / 0.61 | 0.34 / 0.40 | 0.31 / 0.36 | 0.24 / 0.46 |
| SCN2 | 0.37 / 0.13 | 0.27 / 0.25 | 0.23 / 0.22 | 0.41 / 0.24 |
| SCN3 | 0.32 / 0.09 | 0.23 / 0.21 | 0.23 / 0.20 | 0.29 / 0.07 |

1. **The OA model cannot produce lobe asymmetry.** Each shell is one Lorentzian, and the fitted widths are nearly equal
   across lobes:

   | | SCN1 | SCN2 | SCN3 |
   |---|---|---|---|
   | period half-width, lobe A / B (h) | 0.66 / 0.57 | 0.73 / 0.73 | 1.05 / 1.11 |

   Residual TTX coupling is irrelevant: the fit and the ρ = 0 run are almost identical.
2. **Linear drift of the measured cells gets the direction right in all three slices.** This uses the measured phase
   at TTX onset plus the measured TTX frequency, with no coupling. It is partly circular, because the TTX frequencies
   are slopes of those same phases. Still, it shows that uncoupled drift of these particular cells is enough.
3. **Where the asymmetry comes from.** Two finite-sample sources:
   - The frequency sample itself (SCN2: from synchrony, A 0.42 vs B 0.24).
   - Which cells happen to lead or lag at TTX onset (SCN1, SCN3).

   The measured arrangement is typical under within-shell shuffling of frequencies (percentile of TTX-mean R: SCN1 B
   7 %, all others 15–87 %). The phase–frequency correlation at onset is weak (|r| ≤ 0.14).
4. **Lobe-specific TTX-coupling scan** (coupling into one lobe scaled by s):
   - SCN1 shell B RMSE falls 0.20 → 0.05 at s = 8.
   - SCN2 and SCN3 prefer stronger coupling in lobe A instead.

   A lobe parameter would therefore absorb finite-N realisations. The only candidate for genuine residual coupling is
   SCN1 shell B (mid-TTX bump; data 0.61 vs linear drift 0.43 late).

**Conclusion:** with n = 21–48 cells per shell, the lobe asymmetry under TTX is a finite-size effect of the
frequency sample and phase arrangement. It is not evidence for lobe-specific coupling.

**Proposed next step:** a finite-N predictive band. Simulate the fitted model microscopically with the actual cell
counts and frequencies sampled from the mixtures, and check whether the data lie inside the distribution of shell R(t)
and lobe asymmetries. Optionally, add a finite-N variance term to the ensemble errors in the loss.

## 32. Finite-N predictive band, and a correction to §31 (2026-11-30, `scn_finite_n_band.py`; `coreshell4/finite_n/`)

**Method:** the tr v2 fit simulated microscopically with the real cell counts, 1000 realisations. Frequencies are drawn
from the fitted mixtures, initial phases from the OA state, and the onset damping is implemented as fixed Cauchy phase
drifts per cell. Observables are ceiling-scaled.

**Percentile of the data's TTX-mean R within the realisations:**

| | core A | shell A | core B | shell B | late shell asymmetry A − B |
|---|---|---|---|---|---|
| SCN1 | 6 | 7 | 99 | 97 | 0 |
| SCN2 | 99 | 81 | 10 | 3 | 91 |
| SCN3 | 11 | 79 | 99 | 21 | 97 |

Slice R lies inside the 5–95 % band for 81–98 % of the TTX window.

**Correction to §31:** shells alone are roughly consistent with finite N, but the cores are not. They have 80–190
cells, so their bands are narrow, and one lobe's core sits at the 99th percentile in every slice. In SCN1 and SCN2 the
whole lobe deviates, core and shell in the same direction:
- SCN1: lobe B more coherent than the model, lobe A less.
- SCN2: lobe A more coherent, lobe B less.

That is a real lobe asymmetry, not a finite-size effect. The slice-level fit hides it by splitting the decline evenly
across lobes.

**Where it comes from:**
- **SCN1:** with ρ = 0 the model is symmetric (TTX-mean cores 0.39 / 0.40, against data 0.41 / 0.58), so the
  frequencies do not explain it. Under TTX, core coupling K_cc ρ ≈ 0.008 rad/h is comparable to the frequency spread.
  A lobe-specific TTX coupling scale (A ×0.25, B ×4) lowers the TTX-window ensemble RMSE from 0.140 to 0.100 and fixes
  the cores (0.41 / 0.63).
- **SCN2:** the mixtures are already asymmetric (core half-width A 0.62 h, B 1.21 h; ρ = 0 cores 0.37 / 0.24). Scaling
  A ×4, B ×0.25 gives 0.134 → 0.109 and fixes the cores, but not shell B.
- **SCN3:** the pattern is crossed (core B and shell A high), so lobe scaling barely helps (0.098 → 0.093).

**Implication:** one lobe-specific TTX block parameter is justified by SCN1 (and partly SCN2). It cannot explain SCN3.
The scan optimum sits at the grid edges (0.25, 4).

## 33. Lobe-specific TTX block, model trl (2026-11-30, server; `scn_coreshell4.py --models trl`)

**Model:** trl = tr + λ, with f_ttx,A = f_ttx/√λ and f_ttx,B = f_ttx·√λ. 32 starts per slice.

**Loss (×10⁻³), tr → trl:**

| | SCN1 | SCN2 | SCN3 | Total |
|---|---|---|---|---|
| Loss | 3.54 → 2.48 | 7.34 → 5.70 | 3.14 → 2.24 | 14.0 → 10.4 (−26 %) |

**Fitted λ and resulting residual coupling under TTX (lobe A / lobe B):**

| | λ | f_ttx,A / f_ttx,B | Least-blocked lobe |
|---|---|---|---|
| SCN1 | 7.9 | 0.010 / 0.080 | B |
| SCN2 | 0.13 | 0.137 / 0.017 | A |
| SCN3 | 100 (at bound) | 0.0003 / 0.033 | B |

The less-blocked lobe in every slice matches the core percentiles of §32. The best starts agree (SCN1 and SCN3 within
0.1 %).

**RMSE, tr → trl:**
- Cores improve most:
  - SCN1: core A 0.044 → 0.031, core B 0.081 → 0.055.
  - SCN2: core A 0.072 → 0.028.
  - SCN3: core B 0.062 → 0.036.
- Shells change little; SCN3 shell A gets slightly worse.
- Still missing: the SCN1 shell-B bump, and the SCN3 shell-B dip to about 0.05 (finite-N; §31–32).

**Post-washout coupling:** unchanged in SCN1 and SCN2. In SCN3 the pre-TTX K_cc drops from 1.64 to 0.71 (post-washout
K_cc 1.97 → 0.86), which would shift the downstream x_post / κ_c of SCN3.

**Envelope proxy per lobe** (§29): it shows no matching lobe asymmetry under TTX:

| | Proxy under TTX, cA / sA / cB / sB |
|---|---|
| SCN1 | 0.20 / 0.21 / 0.21 / 0.21 |
| SCN2 | 0.23 / 0.31 / 0.19 / 0.22 |
| SCN3 | 0.32 / 0.38 / 0.36 / 0.30 |

So per-lobe proxies cannot replace λ in the px models.

## 34. Washout reset, the pre-washout "recovery" artefact, v3 targets and single-cell coupling inference (2026-12-01)

Scripts: `scn_washout_reset.py` (outputs `washout_reset/`), `scn_coupling_inference.py` (`coupling_inference/`),
`scn_epoch_processing.epoch_peak_phase`, `scn_targets.build_v3`, `scn_coreshell4.py --v3` (models `wr`, `wrr`).

**Washout resets every cell within one cycle** (`scn_washout_reset`). Each cell's first post-washout peak was compared
with its TTX rhythm extrapolated to washout:

| | SCN1 | SCN2 | SCN3 | SCN4 |
|---|---|---|---|---|
| Coherence of 1st post-washout peak, predicted (no reset) / observed | 0.16 / 0.94 | 0.27 / 0.92 | 0.32 / 0.95 | 0.65 / 0.96 |
| Slope observed ~ predicted latency | 0.04 | 0.08 | 0.06 | −0.02 |
| Common latency vs predicted population mean phase (h) | 8.1 vs 2.9 | 5.3 vs 4.5 | 10.0 vs 11.5 | 16.4 vs 16.1 |
| Shell − core latency, peaks 1 → 5 (h) | −0.9 → −3.7 | −1.0 → −2.2 | −0.8 → −3.4 | +0.4 → +0.1 |
| Peak-time IQR, peak 1 → peaks 3–5 (h) | 1.3 → 3 | 0.9 → 2.5 | 1.7 → 1.7 | 0.9 → 1.8 |

- All cells, cores and shells, collapse onto the population's own mean phase (SCN2–4; SCN1 off by 5 h), so the reset
  is internal coupling, not an external handling cue. The raw traces show a luciferin/medium jump at washout, but no
  handling events during TTX.
- The collapse overshoots: dispersion and shell lead then re-develop over days (Abel 2016: pre-TTX order restored by
  ~day 7; Taylor 2017: dorsal period settles ~30 h after ventral).
- Shell drift vs free drift from the measured core–shell Δf: 0.71/1.45, 0.32/0.93, 0.67/1.64 h/day (SCN1–3) → κ/Δω =
  0.86, 1.51, 1.03 from dφ/dt = Δω(1 − r sin φ); SCN4 locked. Same order as the PyCoBi x_post/fold (0.93, 1.23, 1.26).
- Single-cell amplitude (peak-to-trough / cycle mean, cycle-resolved) does NOT lag the reset uniformly: SCN1 0.32 → 0.73
  of pre-TTX over 6 cycles, SCN2 0.53 → 0.70 in 2–3 cycles, SCN3 2.2 at cycle 1. A 1/A phase sensitivity therefore
  cannot be the general reset mechanism (it would weaken SCN3's coupling exactly at washout).

**The coherence rise during late TTX is an artefact.** `peak_phase` interpolated each cell's phase from its last TTX peak
(median 25–41 h before washout) to its first post-washout peak, smearing the real collapse back into TTX. Slice R in
the last 24 h before washout:

| | SCN1 | SCN2 | SCN3 | SCN4 |
|---|---|---|---|---|
| Default (v2) targets, −24 → 0 h | 0.15 → 0.78 | 0.42 → 0.88 | 0.30 → 0.84 | 0.83 → 0.92 |
| Non-crossing phases (v3), −24 → −12 h | 0.26 → 0.25 | 0.07 → 0.16 | 0.15 → 0.23 | 0.75 → 0.75 |

The rise starts up to 48 h before washout, outside the ±24 h mask. It is what the recovery ramp (`u_rec`) and the
rebound at its cap (`f_wash` = 5) were fitting. Only SCN3 keeps a small genuine rise (free drift of its bimodal
frequencies gives 0.12 → 0.33).

**v3 targets** (`scn_targets.build_v3`): phases never cross a treatment change (within-epoch interpolation, ≤ 1 period
forward extrapolation); same cells, ω_i and ceiling noise scale as v2. Mask: ±24 h around TTX application unchanged;
around washout only hours with < 80 % phase coverage (16, 60, 26, 26 h in SCN1–4). Mid-TTX R unchanged except SCN2
(≤ 0.16; v2 interpolated phases over multi-day peak gaps). Not yet built or fitted.

**Model `wr`** (`scn_coreshell4.py`, 11 parameters as tr): no ramp, no rebound (ρ = 1 | f_ttx | → f_post, τ = 2 h), a
transient slice-wide coupling K_w e^{−(t − t_wash)/τ_w} on the slice mean field (reaches shells, which the ×5 rebound
of the weak K_cs could not), and the onset transient. `wrr` = tr + K_w, τ_w. To be compared with tr on v3 targets.

**Single-cell coupling inference** (`scn_coupling_inference`): per inter-peak interval, 2π/T_k − ω_i regressed on the
interval-averaged drive Im(S e^{−iθ_i}) of the leave-one-out core and shell mean fields, per time bin and receiver
group, OLS and IV (lag-2 regressors), bootstrap over cells. Validated on microscopic simulations of the tr fits with
the measured peak-timing noise (σ = 0.2–0.5 h coupled, 1.1–1.4 h under TTX) and static per-cell offsets (0.75 h,
the bound from the first post-washout peak IQR).
- **TTX:** residual coupling into the cores is ≈ 0 where the estimator has power (Σ, IV, TTX days 3–4: SCN1 −0.017
  [−0.034, 0.000], SCN2 −0.040 [−0.10, 0.002], SCN4 0.000 [−0.037, 0.026] rad/h; synthetic recovers 0.008 truth).
  Upper bound ~0.02–0.03 rad/h: model-free support for a near-complete block.
- **Coupled states:** the estimator saturates. It tracks K when weak (synthetic SCN1 0.12 for truth 0.16) but returns
  ≈ 0.02 for SCN3's truth of 2.0, because tightly locked cells carry little frequency-driven phase variation. Data
  post-washout Σ into cores: 0.017–0.029 (SCN1), 0.008–0.024 (SCN2), 0.019–0.020 (SCN3), 0.002–0.025 (SCN4), i.e.
  ~5× below what the tr fits produce through the same estimator in SCN1/2. Ambiguous between ~5× weaker and much
  stronger coupling; needs a calibration curve (estimator output vs coupling scale) per slice, with the post-washout
  dispersion re-growth deciding between the two branches.
- **Calibration** (`calib`; all couplings of the tr fit scaled by x ∈ [0.03, 10], 3 seeds, 0.75 h offsets, adaptive
  step K·dt ≤ 0.25; `coupling_inference/calibration.png`). Post-washout observables, data vs where the model matches:

  | | data R / IQR (h) / Σ̂ (IV) | x matching R | x matching IQR | model Σ̂ there |
  |---|---|---|---|---|
  | SCN1 | 0.87 / 2.7 / 0.018 | ≈ 0.8 | ≈ 0.6 | 0.05–0.08 |
  | SCN2 | 0.88 / 2.5 / 0.011 | ≈ 1.1 | ≈ 0.3 | 0.09–0.13 |
  | SCN3 | 0.90 / 2.2 / 0.017 | ≈ 0.9–1.5 | none (model IQR ≤ 1.9 for x ≥ 0.07) | ≈ 0 (saturated) |
  | SCN4 | 0.91 / 1.8 / 0.005 | ≈ 0.8–1 | ≈ 0.8 | 0.04 |

  1. **The fitted post-washout coupling level is roughly right:** R and dispersion, which the fit did not target at the
     single-cell level, both point to x ≈ 0.3–1.5 (SCN1/2/4).
  2. **The single-cell frequency–phase relation is 4–10× weaker than the model implies at that coupling** (SCN1, 2, 4;
     SCN3 saturated, uninformative). Each cell's TTX frequency predicts its coupled-state phase only weakly. Candidates:
     (a) coupling heterogeneity across cells (45 % of cells have no functional connection, mostly shell; Abel 2016):
     the regression is dominated by weakly coupled cells with large phase offsets, while R reflects the well-connected
     majority; (b) single-cell frequencies not persistent between TTX and the coupled state (period instability, TTX
     effects on period), which matters for identities but not for the distribution the LMMF uses.
     **Test of (a), negative** (`degree`; core receivers, core-field drive only, post-washout, MIC-matched cells,
     slice-demeaned, bootstrap over cells): pooled IV +0.007 [−0.007, 0.021] (126 unconnected cells) vs +0.005
     [−0.005, 0.015] (179 connected); difference [−0.021, 0.016]; no slice differs. Connected cells are as unresponsive
     as unconnected ones, so degree heterogeneity does not explain the weak relation. Remaining readings: (b), or
     relative phases in the coupled state organised by spatial/local coupling (the dorsal–ventral phase wave, restored
     over days after the reset; Taylor 2017) rather than by each cell's frequency against the ensemble mean field. Either
     way the mean field captures the population observables (R, dispersion, coupling level within ~2×) but not the
     single-cell phase map.
  3. SCN3's coupled cells are more dispersed (IQR 2.2 h) than the model at any coupling that keeps R ≈ 0.9 (≤ 1.9 h).
  4. SCN4's strong-coupling end is irregular because its fit is degenerate (cores linked only through the shells).
  5. **Spatial check, decisive** (`spatial`; each cell's phase relative to its own ensemble's leave-one-out mean field,
     circular mean pre-TTX and post-washout days 2–5; predictors demeaned within ensembles). The within-ensemble
     phase map follows POSITION along the core→shell axis, not frequency:

     | | ρ(phase, TTX freq.) pre / post | ρ(phase, axis → shell) pre / post | R² axis pre / post | phase SD (h) pre / post |
     |---|---|---|---|---|
     | SCN1 | 0.00 / +0.06 | +0.62 / +0.43 | 0.34 / 0.16 | 0.69 / 1.54 |
     | SCN2 | −0.05 / +0.03 | +0.27 / +0.29 | 0.06 / 0.07 | 0.72 / 1.65 |
     | SCN3 | −0.03 / +0.03 | +0.29 / +0.61 | 0.06 / 0.31 | 1.54 / 1.18 |
     | SCN4 | +0.01 / −0.04 | −0.27 / −0.41 | 0.08 / 0.09 | 0.63 / 1.63 |

     Pooled: ρ freq ≈ 0 (p 0.3–0.6), ρ axis +0.26 (p ~1e-18) before and after. R² of frequency ≤ 0.4 % everywhere.
     Cells nearer the shell lead within their ensemble in SCN1–3 (a phase wave along the ~dorsoventral axis, Taylor
     2017 / Yamaguchi 2003); SCN4 (offset-radial split, homogeneous) is reversed. The map persists only partly across
     TTX (ρ pre→post 0.16–0.34). The earlier slice-level phase–frequency correlation (§13 T2, ρ 0.13–0.29) is
     therefore entirely between ensembles (the faster shell leads).
     **Consequence:** the four-ensemble decomposition is the right level for the LMMF. Between ensembles, frequency
     differences plus weak core→shell coupling explain the shell lead and its slow growth after the reset. Within
     ensembles, the frequency distribution sets the dephasing under TTX and the synchronisation level, but the locked
     phase pattern is spatial (local/gradient coupling), which global coupling cannot represent. The paper should
     claim distribution-level, not cell-level, correspondence.
- The washout collapse itself is invisible to the within-epoch design (it happens in the interval that crosses
  washout); `wr` and `scn_washout_reset` cover it.
- Side finding: the tr fit puts SCN1's first post-washout peak at +0.6 h vs +8.1 h in the data (absolute phase is only
  weakly constrained by the collective-frequency term).

## 35. Fits on the v3 targets: tr vs wr vs wrr (2026-12-02, server; `scn_coreshell4.py --v3 --models tr,wr,wrr`)

The first server run produced no fits: with v3 targets, small shells lack phases for some masked hours, every loss was
non-finite and the save step crashed (fixed in a01747a: the loss mask also requires the four ensemble targets).

**Loss (×10⁻³; v3 targets and mask, not comparable with v2):**

| | SCN1 | SCN2 | SCN3 | SCN4 | Total |
|---|---|---|---|---|---|
| tr (11 p.) | 4.46 | 4.58 | 3.71 | 3.44 | 16.19 |
| wr (11 p.) | 3.93 | 4.60 | 3.37 | 3.45 | 15.35 (−5 %) |
| wrr (13 p.) | 3.76 | 4.30 | 3.14 | 3.43 | 14.64 (−10 %) |

The best starts agree to ≤ 1 % (SCN2 wrr: 2 %).

**Readings:**
1. **Without the interpolation artefact, the recovery ramp and the capped rebound are not needed.** wr (block → f_post,
   plus a slice-wide washout transient) beats tr in SCN1 (−12 %) and SCN3 (−9 %) at equal parameter count and ties in
   SCN2/4. tr on v3 still uses a short ramp into a rebound at the cap (SCN1, SCN3: f_wash = 5, ramp from 10–22 h before
   washout), i.e. its only way to make a strong transient; it raises the model R before washout inside the masked gap,
   where the v3 data keep falling. wrr gains 4.6 % over wr with two more parameters by the same device. **wr is the
   preferred model.**
2. **The washout transient is a near-instantaneous reset:** K_w = 1.1 / 3.3 / 2.6 rad/h with τ_w = 3 / 1 / 1 h (SCN1–3;
   τ_w at its lower bound in SCN2/3). The data constrain only its effect (all ensembles coherent and aligned by the
   first unmasked hour, +7–17 h), not its shape.
3. **Post-washout shell lead:** wr reproduces its slow growth after the reset (SCN1 lobe A +0.2 → +3.0 h vs data
   +0.7 → +2.5 h over 12–72 h; SCN3 −0.2/+0.3 → +2.4/+3.2 vs +0.4/+1.1 → +2.2/+3.2). tr keeps SCN1 lobe B fixed at +2.1 h
   and starts SCN3 lobe A at −1.5 h.
4. **Couplings (wr, post-washout, rad/h; range over starts within 5 %):**

   | | K_cc | K_cs | K_ss |
   |---|---|---|---|
   | SCN1 | 0.19 [0.17–0.21] | 0.021 [0.013–0.021] | 0.095 [0.08–0.13] |
   | SCN2 | 0.23 [0.22–0.24] | 0.018 [0.001–0.018] | 0.049 [0.04–0.05] |
   | SCN3 | 5.3 [0.5–5.3], unidentified (core at ceiling) | 0.019 [0.013–0.020] | 0.45 [0.24–0.50] |
   | SCN4 | degenerate (K_cs = K_sc = 0.087, K_cc ≈ 0) | | |

   Weak core→shell coupling (0.018–0.021 rad/h) is robust across slices, models and target versions.
5. **TTX block:** f_ttx at its bound 1e-4 in SCN2/3; SCN1 0.043 (K_cc f_ttx ≈ 0.013 rad/h), within the single-cell
   bound of ≤ 0.02–0.03 rad/h (§34).
6. **Still open:** the onset transient g_tr is still used in SCN1 (0.018, τ 20 h) and SCN2 (0.008, τ 38 h), and might
   be a measurement effect of the amplitude collapse. SCN3's K_cc and SCN4's structure are unidentified.

**Next:** downstream analyses (shell-locking SNIC distance, entrainment, jet lag) with the wr couplings. Compare the
model's distance to the SNIC with the data-based κ/Δω from the post-washout shell drift (0.86 / 1.51 / 1.03 for
SCN1–3, §34) as a held-out check.

## 36. Dorsoventral orientation from Abel et al. 2016, Fig. S6; SCN1–3 focus (2026-12-02, `scn_orientation.py`; `orientation/`)

**Problem:** the data set has no orientation metadata, and the slices are stored at different rotations. The
core/shell labels so far were purely functional: shell = the faster side of the frequency-searched split, checked
against MIC degree.

**Method.** Abel et al. 2016 Fig. S6B (PMC4843423) shows all five MIC node-degree maps with "the third ventricle
oriented at the top of each network", i.e. dorsal up.
- Our ttx_wash cells, coloured by MIC degree (README thresholds), are rotated in 2° steps, with and without mirroring.
- Each candidate is grid-correlated with the digitised panel (8×8 grid; cell density + mean degree).
- **Rotation alone wins in every slice:** r = 0.82–0.95 for density and 0.93–0.97 for degree. The best mirrored
  candidates score 1.02–1.43, against 1.76–1.90.
- The dorsal direction lies within 1–7° of the axis perpendicular to the inter-lobe line, as anatomy requires.
- `scn_orientation.display(i)` returns the transform into Abel's display frame (dorsal up).

**Where the frequency-defined shell lies:**

| | Shell direction (0° dorsal, +90° medial) | Shell cells in the dorsal half | TTX f vs dorsal coordinate | Dorsal − ventral third (c/d) |
|---|---|---|---|---|
| SCN1 | +17° | 99 % | ρ +0.33 (p 5e-11) | +0.041 |
| SCN2 | +46° | 86 % | ρ +0.25 (p 2e-4) | +0.042 |
| SCN3 | +32° | 98 % | ρ +0.11 (p 0.05) | +0.042 |
| SCN4 | −171° (ventral) | 0 % | ρ −0.30 | −0.021 |
| SCN5 | +171° (ventral) | 5 % | ρ −0.33 | −0.016 |

- **SCN1–3:** the fast, sparsely connected group is the anatomical dorsomedial shell. Along the pre-specified
  anatomical axis, the dorsal third is faster by about 0.04 c/d (≈ 1 h of period). Taylor et al. 2017 report 0.6 h.
- **SCN2:** significant on the anatomical axis, although its searched split was not (p = 0.46).
- **SCN4/5:** the fast group is the ventral edge. That group is also sparse in MIC, so the earlier MIC check passed
  there for the wrong anatomical reason.
- **MIC hubs** sit in the middle third in every slice (Abel's "central SCN"), not in a clean ventral core.
- Taylor et al. 2017 (PMC5483321) used P15 mice with k-means + VIP-defined regions; Abel used P7. They are probably
  NOT the same recordings.

**Decisions (user, 2026-12-02):**
1. Concentrate on SCN1–3.
2. Fig. 4B is drawn in Abel's display frame, dorsal up, with axis labels "ventral → dorsal" and
   "lateral ← midline → lateral". The manuscript caption is updated.

## 37. Per-ensemble dephasing factors: models wrn and wrw (2026-12-02, server; `scn_coreshell4.py --v3 --models wrn,wrw`, SCN1–3)

**Models:**
- `wrn` = wr fitted to the finite-N observable c_e √(|Z_e|² + (1 − |Z_e|²)/n_e).
- `wrw` = wrn + one factor s_e ∈ [0.05, 3] per ensemble on that ensemble's component widths. Under TTX the ensembles
  are uncoupled, so s_e Δ_e sets each ensemble's decay rate.
- 32 starts per slice, half of them seeded from the wr fit.

**Loss (×10⁻³):**

| | SCN1 | SCN2 | SCN3 | Total |
|---|---|---|---|---|
| wr (11) | 3.93 | 4.60 | 3.37 | 11.89 |
| wrn (11) | 3.85 | 4.78 | 3.27 | 11.90 |
| **wrw (15)** | **1.89** | **3.54** | **2.77** | **8.20 (−31 %)** |

**Ensemble RMSE, wrn → wrw (cA / sA / cB / sB):**
- SCN1: 0.048/0.100/0.082/0.130 → 0.034/0.051/0.045/0.047
- SCN2: 0.047/0.054/0.044/0.127 → 0.024/0.039/0.024/0.074
- SCN3: 0.046/0.068/0.047/0.078 → 0.040/0.045/0.035/0.076

The slice RMSE and the phase term are unchanged.

**Fitted factors (cA / sA / cB / sB):**

| | s_e | Pattern |
|---|---|---|
| SCN1 | **3.0 (bound)** / **2.49** / 1.41 / 1.00 | whole lobe A dephases faster |
| SCN2 | 1.10 / 1.26 / **1.90** / **3.0 (bound)** | whole lobe B dephases faster |
| SCN3 | 1.11 / **0.64** / **0.77** / 1.01 | crossed: shell A and core B narrower |

**TTX coherence is now captured per ensemble.** Mean R over the last 2 TTX days, data / wr / wrw:

| | core A | shell A | core B | shell B |
|---|---|---|---|---|
| SCN1 | .35/.37/.31 | .16/.34/.22 | .44/.39/.47 | .56/.41/.60 |
| SCN2 | .38/.28/.36 | .40/.29/.37 | .04/.13/.09 | .04/.27/.19 |
| SCN3 | .12/.12/.13 | .40/.22/.36 | .29/.24/.31 | .18/.19/.22 |

- The lobe-specific core/shell orderings are reproduced in all three slices, including SCN3's crossing.
- The remaining miss is SCN2 shell B. Its 21 cells sit below the finite-N floor (data 0.04–0.07 vs about 0.19 · c).

**Readings:**
1. **s_e > 1 is the rule, not the exception.**
   - Six of twelve factors exceed 1, and two sit at the bound. Only SCN3 shell A (0.64) and core B (0.77) fall below
     1, inside the deconvolution range [1 − h/Δ, 1].
   - So the TTX dephasing is mostly FASTER than even the error-inflated measured frequency spread allows. The factor
     is an effective dephasing rate, not a frequency width. Under OA, Cauchy phase noise adds to the width, so the
     dynamics are equivalent.
   - The excess is lobe-wide (SCN1 lobe A, SCN2 lobe B). It matches the less-blocked lobes of trl (§33), but explains
     the asymmetry as extra dephasing in one lobe rather than residual coupling in the other. It also covers SCN3's
     crossed pattern, which trl could not.
2. **SCN1 still uses residual TTX coupling.** f_ttx = 0.038 with K_cc = 0.75 gives 0.028 rad/h. That is at the upper
   end of the single-cell bound (≤ 0.02–0.03, §34). It holds lobe B together while lobe A's large factors overcome it.
   SCN2/3: f_ttx = 1e-4.
3. **The onset transient drops out in SCN2** (g_tr → 1e-5) and halves in SCN1 (0.018 → 0.011).
4. **Couplings:**
   - K_cs is robust again: 0.021 / 0.018 / 0.014 rad/h post-washout.
   - Within-ensemble couplings scale with the factors. Post-washout K_cc is 0.19 → 0.45 (SCN1) and 0.23 → 0.39
     (SCN2); K_ss is 0.084 → 0.21 and 0.046 → 0.118.
   - SCN3 K_cc is now 0.49, but the near-optimum range is still [0.42, 5.3].
5. **The post-washout shell lead is unchanged** (wrw ≈ wr within 0.3 h at +24–96 h). The washout story of §34–35
   stands.

**Open:**
1. What is the excess dephasing in SCN1 lobe A and SCN2 lobe B? Phase diffusion, per-cell frequency drift during TTX,
   or measurement noise beyond the ceiling? Test per ensemble from the TTX peak intervals (§13 T1 method) and from
   first- vs second-half TTX frequencies.
2. The downstream analyses need the effective widths (s_e Δ_m) and the new couplings.

## 38. What is the excess TTX dephasing of wrw? (2026-12-02, `scn_dephasing_check.py`; `coreshell4/dephasing_check/`)

**Data:** epoch-wise TTX peaks of the target cells, window [t_ttx + 24 h, t_wash), 500 cell bootstraps (90 % CIs).
Excess needed by wrw: (s_e − 1) Δ_e = +0.046 / +0.041 c/d (SCN1 core / shell A) and +0.045 / +0.061 c/d (SCN2
core / shell B).

**(a) Phase diffusion: excluded where it matters.** Accumulating interval jitter σ_D (§13 T1 moments) is 0 almost
everywhere. Converted to an equivalent width Δ_D = D_θ · 24/2π:

| Ensemble | Δ_D (90 % upper bound) | Needed excess |
|---|---|---|
| SCN1 lobe A | ≤ 0.013 c/d | ≈ 0.04 c/d |
| SCN2 core B | σ_D CI [0, 0] | 0.045 c/d |
| SCN2 shell B | σ_D = 3.4 h, Δ_D = 0.062 [0.007, 0.14] c/d | 0.061 c/d |

SCN2 shell B (21 cells) is the only ensemble where diffusion could account for the excess.

**(c) Measurement noise beyond the ceiling: not consistent.** Peak-timing error σ_m:
- SCN1: lobe A 2.4 h vs lobe B 3.3 h. The excess lobe is the LESS noisy one.
- SCN2: lobe B 5.9 h vs lobe A 3.6 h (core B 7.4 h; P = 0.96). The excess lobe is noisier, so measurement noise can
  contribute in SCN2.

**(b) Frequency widths (the user's point).** The cross-half covariance of each cell's frequency in the two TTX halves
is free of measurement error (the halves share no peak). It gives the stable frequency spread:

| | Lobe A SD | Lobe B SD | A − B variance, P(≤ 0) |
|---|---|---|---|
| SCN1 | 0.027 [0.017, 0.036] c/d | 0.013 [−0.019, 0.029] c/d | P = 0.11 |
| SCN2 | ≈ 0 c/d | **0.044 [0.020, 0.060] c/d** | P = 0.98 |
| SCN3 | 0.031 c/d | 0.021 c/d | P = 0.26 (wrw's pattern is not lobe-wide there) |

- In both slices with lobe-wide excess, **the excess lobe has the larger error-free frequency spread**: SCN2 clearly,
  SCN1 suggestively.
- The naive mixture widths rank the lobes the other way. The period estimates carry lobe-dependent timing error, which
  hides the true lobe difference.
- So the factors at least partly ARE frequency widths, as the user suspected.

**Frequency pulling by an incomplete block** predicts that the spread grows from the first to the second TTX half.
There is no sign of that in the excess lobes:
- Raw variance change, SCN1 lobe A: −2e-4 (c/d)², CI including 0.
- SCN2 lobe B: +1.2e-3, CI including 0. The only significant increase is in SCN2's non-excess lobe A (+1.6e-3).

The test is weak: half-window frequencies over about 2.5 cycles are dominated by timing error (r(H1, H2) =
0.05–0.55), and a growing σ_m would bias it.

**Caveat on magnitude.** A Gaussian with the stable variance predicts only modest dephasing over the last 3.5 TTX
days: R ratio 0.83 for SCN1 lobe A, against data 0.74 (core) and 0.28 (shell). So part of the excess comes from
frequency changes that are slower than cycle-to-cycle (invisible to σ_D) but not stable across halves. SCN1 lobe A also
slows as a whole by 0.036 c/d between halves, against 0.010 in lobe B (P = 0.97).

**Proposed test of "factors = widths":** pass a microscopic simulation of the wrw fit (intrinsic widths s_e Δ, fitted
coupling, finite N) through the same peak pipeline with the measured timing noise. Check whether it reproduces each
lobe's measured period spread and cross-half covariance.

## 39. Are the wrw factors frequency widths? Microscopic test (2026-12-02, `scn_wrw_micro_check.py`; `coreshell4/dephasing_check/wrw_micro_check.json`)

**Method:**
- Simulator: `scn_coupling_inference.simulate_cells`, now taking the width factors and per-ensemble timing noise.
- Real cell counts; intrinsic Lorentzian widths s_e Δ_e; the fitted coupling, including SCN1's residual TTX coupling
  and hence its frequency pulling.
- Peak times carry the data's TTX σ_m per ensemble.
- 20 realisations per slice, for wrw and for the control wrn (s_e = 1).
- Same statistics as §38 on [t_ttx + 24 h, t_wash):
  - measured spread hIQR = half-IQR of the full-window frequencies, the quantity the naive widths are fitted to;
  - stable spread sd_x (cross-half covariance);
  - σ_m and σ_D.
- Runtime 45 s.

**Measured TTX frequency spread hIQR (c/d): data | wrn sim median (data percentile) | wrw sim median (percentile):**

| | s_e | Data | wrn | wrw |
|---|---|---|---|---|
| SCN1 core A | 3.0 | 0.040 | 0.038 (60 %) | 0.051 (5 %) |
| SCN1 shell A | 2.49 | 0.034 | 0.045 (5 %) | **0.080 (0 %)** |
| SCN1 lobe A | | 0.042 | 0.045 (45 %) | **0.058 (0 %)** |
| SCN1 lobe B | | 0.035 | 0.047 (0 %) | 0.046 (0 %) |
| SCN2 core B | 1.9 | 0.186 | 0.157 (100 %) | 0.172 (65 %) |
| SCN2 shell B | 3.0 | 0.032 | 0.034 (30 %) | **0.076 (0 %)** |
| SCN3 lobe A | | 0.111 | 0.104 (80 %) | 0.102 (80 %) |
| SCN3 lobe B | | 0.060 | 0.068 (10 %) | 0.064 (40 %) |

Stable spread sd_x, SCN1 lobe A: data 0.027 vs wrn 0.038 (5 %) and wrw 0.052 (0 %).

**Readings:**
1. **The large factors are NOT static intrinsic widths.** With widths 2.5–3× the measured ones, the cells' measured
   TTX frequencies would spread 0.058 (SCN1 lobe A) and 0.076 c/d (SCN2 shell B). The data show 0.042 and 0.032,
   outside all 20 realisations.
   - This includes the frequency pulling of SCN1's fitted residual coupling (0.028 rad/h).
   - Pulling cannot rescue the reading in principle either. Coupling strong enough to compress the time-averaged
     frequencies also slows the dephasing (OA decay rate Δ − K/2), but the data need FAST dephasing with a NARROW
     measured spread.
2. **The moderate factors are consistent with widths:**
   - SCN2 core B (1.9): its measured spread is dominated by 7.4 h timing noise, so the test cannot discriminate.
   - SCN3 (0.64–1.11): wrw's percentiles are 30–80 %.
3. **Even s_e = 1 over-predicts the measured spread** in SCN1 lobe B and SCN2 lobe A. The naive widths already contain
   the timing error, which the simulation adds a second time. So the intrinsic widths consistent with the period sample
   are at or below the naive widths, as §22 implied.
4. **σ_D calibration.** Without any phase noise, the simulations still give σ_D medians of 1–5 h. The estimator is
   positively biased by clipping and the GAP filter. The data's σ_D = 0 lies at the 0th percentile, which strengthens
   §38's exclusion of cycle-to-cycle phase diffusion.

**What the excess dephasing must be:** a dephasing that leaves no lasting per-cell frequency difference over the TTX
window and no cycle-to-cycle accumulation. The natural candidate is SLOW frequency wandering, with a correlation time
of about a day or longer:
- it averages out of the window-mean frequency;
- it is invisible to the lag-1/2 interval moments, because consecutive periods change together;
- it still accumulates phase spread.

It is lobe-wide in SCN1 (lobe A, which also slows as a whole by 0.036 c/d) and SCN2 (lobe B). Under OA it acts like
extra width only approximately: slow wandering dephases ∝ t² at first, then ∝ t.

**Consequences for the model and paper:**
- The factors s_e > 1 should be described as an effective, TTX-specific dephasing rate, not as intrinsic frequency
  widths.
- The coupled-state analyses (post-washout coupling, the SNIC distance) should use the measured (naive) widths. One
  option is to apply s_e only during TTX.
- A wrw variant with the factors active only under TTX would test whether the coupled epochs need them at all.

**Direct test of slow wandering:** residuals of each cell's TTX phase from its linear fit. Static frequencies plus
timing noise give unstructured residuals; slow wandering gives residuals autocorrelated over days that grow with the
window. Compare per lobe, including their contribution to the coherence decay.

## 40. TTX-only factors (model wrwt) and slow frequency wandering (2026-12-02; `scn_coreshell4.py --models wrwt`, `scn_wandering_check.py`)

**wrwt** = wrw with the factors active only for t_ttx ≤ t < t_wash. It is seeded from the wrw fit; smoke test: the
factors are inactive outside TTX (pre-TTX |ΔZ| = 0). It is a server run; results are pending.

**Slow wandering test** (`dephasing_check/wandering_check.json`):
- Per cell, peak times in [t_ttx + 24 h, t_wash) (≥ 4 peaks) are fitted by a line and by a quadratic in the cycle
  index.
- Statistics per group: curvature share q of the linear residual sum of squares, mean curvature c̄ (a common drift,
  which does not dephase), and across-cell curvature SD sd_c (heterogeneous bending, which dephases).
- Null: 20 microscopic realisations with STATIC frequencies (wrn) and iid timing noise σ_q, estimated from the
  quadratic-fit residuals (0.9–2.3 h).
- The interval-moment σ_m of §38 is 2–15× too large for the observed residual scatter, so peak-timing errors are not
  iid. It is unsuitable as a null.

**Results:**

| | Lobe A sd_c (null) | Lobe B sd_c (null) | q range across all groups (null) |
|---|---|---|---|
| SCN1 | 0.73 (0.44) | 0.74 (0.46) | |
| SCN2 | 0.57 (0.34) | 0.69 (0.56) | |
| SCN3 | 0.96 (0.48) | 0.80 (0.50) | |
| All | | | 0.31–0.67 (0.30–0.50) |

- **Every cell's period wanders.** Curvature exceeds the static-frequency null in almost every group of every slice
  (80–100th percentile; sd_c 1.2–2× the null).
- **It is NOT lobe-specific.** The excess lobes (SCN1 A, SCN2 B) are no more curved than the others.
- **It barely dephases within the window.** The excess curvature variance implies end-of-window timing deviations of
  about 1 h, i.e. a coherence factor of 0.97–1.00. wrw's large factors need about 0.5 (SCN1 shell A: data 0.16 vs
  0.34 with s = 1).
- **Common drifts:**

  | | Lobe A c̄ (h/cycle²) | Lobe B c̄ (h/cycle²) |
  |---|---|---|
  | SCN1 | +0.20 (periods lengthening) | +0.10 |
  | SCN2 | +0.12 | −0.12 |

  These shift the lobes against each other but do not dephase within a lobe.

**Synthesis of §38–40.** The large factors (SCN1 lobe A, SCN2 shell B) are not static widths (§39), not cycle-to-cycle
diffusion (§38) and not slow wandering (this section).

What remains:
1. **SCN1 is a lobe-B effect.** Lobe B stays MORE coherent than its own measured frequencies predict:
   - §31: shell B data 0.61 vs linear drift of its cells 0.46;
   - §32: core B at the 99th percentile of the finite-N band.

   Lobe A decays about as its measured frequencies and onset arrangement predict (shell A: linear drift 0.24 vs data
   0.14; finite N, n = 48). wrw expresses this as residual coupling under TTX (f_ttx K_cc = 0.028 rad/h, acting on
   both lobes) plus large lobe-A factors that let lobe A escape it. That is the trl picture of §33 (lobe B less
   blocked) in another parametrisation.
2. **SCN2 lobe B** has a genuinely larger stable frequency spread (§38: cross-half SD 0.044 vs ≈ 0 c/d) and much
   larger peak-timing noise (σ_m 5.9 vs 3.6 h). Shell B (21 cells) sits below the finite-N floor and alone shows
   interval diffusion.
3. **SCN3's moderate factors are consistent with frequency widths** (§39).

**Consequences:**
- Use the measured widths outside TTX (wrwt).
- For the paper, call the TTX factors an effective TTX dephasing. For SCN1 the physically more direct description is
  a lobe-specific block, which can be tested as model wrl = wrn + λ (12 parameters) against wrw/wrwt.

## 41. wrwt vs wrl: TTX-only dephasing factors win (2026-12-02, server; `--models wrwt,wrl`, SCN1–3)

**Loss (×10⁻³):**

| | SCN1 | SCN2 | SCN3 | Total |
|---|---|---|---|---|
| wrn (11) | 3.85 | 4.78 | 3.27 | 11.90 |
| wrl (12) | 2.71 | 3.83 | 3.11 | 9.65 |
| **wrwt (15)** | **2.05** | **3.53** | **2.79** | **8.37** |
| wrw (15) | 1.89 | 3.54 | 2.77 | 8.20 |

**1. wrwt ≈ wrw: the coupled epochs do not need the factors.**
- Restricting the factors to TTX costs 2 % in total (SCN1 +8.5 %, SCN2 −0.4 %, SCN3 +0.9 %).
- The factors stay where they were:

  | | cA | sA | cB | sB |
  |---|---|---|---|---|
  | SCN1 | 3.0 | 2.44 | 1.37 | 0.89 |
  | SCN2 | 1.02 | 1.04 | 2.28 | 3.0 |
  | SCN3 | 1.11 | 0.62 | 0.77 | 1.07 |

- The TTX ensemble patterns match wrw. Last 2 TTX days, data / wrwt:
  - SCN1 shell A .16/.21, shell B .56/.60;
  - SCN2 shell A .40/.41;
  - SCN3 shell A .40/.36.
- **The post-washout couplings return to the wr/wrn values:**
  - SCN1: K_cc 0.24 (wrn 0.19, wrw 0.45); K_ss 0.095 (wrn 0.084, wrw 0.21).
  - SCN2: K_cc 0.225 (wrn 0.23, wrw 0.39); K_ss 0.048.
  - SCN3: K_cc 0.54 [0.43, 5.3]; K_ss 0.22.
  - K_cs = 0.020 / 0.018 / 0.014, unchanged.

  So the inflated within-ensemble couplings of wrw were an artefact of applying the TTX factors to the coupled
  epochs.
- SCN1 keeps residual core coupling under TTX: f_ttx K_cc = 0.028 rad/h.

**2. wrl (lobe-specific block) is not enough.**
- It recovers part of SCN1 (−30 % vs wrn; λ = 2.6, lobe B less blocked) but is worse than wrwt everywhere
  (+32 % / +9 % / +11 %).
- It misses the shells: SCN1 shell A .30 vs data .16; SCN3 shell A .26 vs .40. It cannot produce SCN3's crossing.
- λ runs to the bounds in SCN2 (0.01) and SCN3 (100).
- It needs residual core coupling of 0.040 rad/h (SCN1 lobe B) and 0.059 rad/h (SCN2 lobe A). That is above the
  single-cell bound of 0.02–0.03 rad/h, although that bound may be low by up to 4–10× (§34 calibration).
- **The lobe asymmetries are not a lobe-wide block effect alone. They need ensemble-specific TTX dephasing.**

**Decision proposal:** wrwt becomes the SCN model.
- Measured distributions and the fitted couplings govern the coupled epochs. Downstream (post-washout couplings, SNIC
  distance, entrainment, jet lag) therefore uses the measured widths.
- The TTX epoch has one effective dephasing rate per ensemble. Its origin is not resolved (§38–40): not static widths,
  diffusion or slow wandering for the large factors; SCN1 lobe B is partly held by residual coupling.

**Next:**
1. Rerun the downstream analyses with the wrwt couplings for SCN1–3.
2. Compare with the data-based κ/Δω (§34).
3. Regenerate Fig. 4 (SCN1–3, wrwt).

## 42. Downstream analyses with wrwt, and the drift comparison (2026-12-03; dynamics, PyCoBi, SNIC; `coreshell4/dynamics_wrwt/`, `pycobi/*wrwt*`)

**Network:** the post-washout wrwt couplings with the measured widths (SCN1–3, v3).

| | x_post | Shell-locking fold x_f (PyCoBi) | x_post / x_f | Beat-period slope below the fold |
|---|---|---|---|---|
| SCN1 | 11.32 | 12.77 | **0.886** (below; lobe-A shell beats) | −0.487 |
| SCN2 | 11.93 | 8.02 (second LP at 8.45) | **1.487** (locked) | n/a¹ |
| SCN3 | 21.10 | 19.79 | **1.066** (just above; lobe-B shell) | −0.503 |

¹ SCN2: between the two folds and below them, a lower locked branch coexists. The synchronised start of the SNIC
script lands there, so it measures no beat. PyCoBi's stable limit cycle from the Hopf point at x = 4.56 reaches the
fold at 8.02 with period → 2·10⁴ h, which is SNIC-like.

**Comparison with the data-based κ/Δω from the post-washout shell drift (§34; Adler inversion, model-light):**

| | Data κ/Δω | wrwt x_post / x_f | tr v2 (§28) |
|---|---|---|---|
| SCN1 | 0.86 | 0.886 | 0.93 |
| SCN2 | 1.51 | 1.487 | 1.23 |
| SCN3 | 1.03 | 1.066 | 1.26 |

- All three slices agree within 1.5–3.5 % (tr v2: 8–22 %), with the same ordering SCN1 < SCN3 < SCN2.
- The model puts SCN1 just below shell locking, SCN3 at the threshold and SCN2 well inside the locked regime, as the
  data's drift rates say.
- **Caveat: this is not fully held out.** The fit's phase term includes the post-washout shell lead, whose growth
  rate is what the data estimate inverts. The agreement shows that the full LMMF (measured mixtures, fitted structure)
  and the two-oscillator Adler reading of the drift are mutually consistent. A held-out version would refit wrwt
  without the post-washout phase term (or without post-washout data after the first day) and then predict the drift.
- SCN3's post-washout K_cc is still poorly bounded (near-optimum range 0.43–5.3 rad/h), so its x_post/x_f is less
  certain than the table suggests.

**Entrainment and jet lag** (light to the cores only) are qualitatively as with tr (§27):
- At x_post: all ensembles locked on 8–17 % of the (f_d, F) grid, cores only on 20–25 %.
- Re-entrainment is slower after advances (east) than delays, and the shells lag the cores by 3–8 days.
- SCN3 after +8 h: core 26 d / shell 30 d (tr: 11 / 18). It sits just above the shell-locking SNIC, so it is the most
  sensitive slice.

## 43. Held-out test: wrwt without the post-washout phase term (model wrwth) (2026-12-03, server + PyCoBi)

**Setup:**
- wrwth = wrwt fitted without the post-washout core–shell phase term, so the shell drift behind the data's κ/Δω
  (§34) is NOT fitted.
- 48 starts: half reuse wrwt's TTX and washout-kick parameters with ALL couplings drawn fresh around START, half
  generic.
- Then PyCoBi on the post-washout network (`pycobi/scn<i>_wrwth.npy`).

| | Data κ/Δω | wrwt (phase fitted) | **wrwth (held out)** | wrwth post-washout K_cc / K_cs / K_ss (rad/h) |
|---|---|---|---|---|
| SCN1 | 0.86 | 0.886 | **0.742** (fold 13.1, x_post 9.7) | 0.203 / 0.0173 / 0.089 (wrwt 0.237 / 0.0204 / 0.095) |
| SCN2 | 1.51 | 1.487 | **no fold** (x_post 278) | 5.25 / 0.235 / 0.0008 (degenerate) |
| SCN3 | 1.03 | 1.066 | **1.133** (fold 14.8, x_post 16.7) | 0.431 / 0.0145 / 0.238 (wrwt 0.544 / 0.0142 / 0.22) |

**SCN1 and SCN3: the regime is predicted correctly and the distance to within 10–14 %.**
- SCN1 is predicted below shell locking: 0.74 vs 0.86. Its predicted lead grows faster than observed (≈ 4.7 vs 3 h by
  day 15).
- SCN3 is predicted just above it: 1.13 vs 1.03.
- The ordering SCN1 < SCN3 holds.
- The couplings move little from wrwt: K_cs −15 % and +2 %. The post-washout coherence, the pre-TTX state and the
  shared f_post already pin the structure.
- The fits are less reproducible than wrwt: 3 and 5 starts within 5 % of the optimum, against 6 and 16.

**SCN2: not identified without the post-washout phase.** The optimum is degenerate:
- f_post = 8.3 (post-washout coupling 8× the pre-TTX coupling), K_ss → 0, g_tr at its bound;
- only 1 start lies within 5 % of the optimum, and every ensemble RMSE is worse than wrwt's;
- it trades the post-washout structure for a better pre-TTX phase term (0.42 vs 1.50 × 10⁻³). With one multiplier
  f_post linking pre-TTX and post-washout coupling, SCN2's pre-TTX shell lead and its post-washout lead pull the
  structure in different directions.

The shells come out locked (consistent with the data's 1.51), but with a lead of about 0 instead of the observed
1.5–2.5 h. So the SCN2 prediction fails quantitatively.

**For the paper:**
1. With the post-washout drift fitted (wrwt), the model reproduces the data's κ/Δω within 3.5 %.
2. Predicted from coherence and pre-TTX data alone, it gets the locking regime of SCN1 and SCN3 right and their
   distance to the SNIC within about 15 %.
3. SCN2 needs the post-washout phase to identify its post-washout coupling.

Phrase (1) as consistency and (2) as the held-out prediction, with SCN2 as the stated limitation.
