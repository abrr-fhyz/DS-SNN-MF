# Methodology

Formulas, leakage controls and training settings of the OASIS-3 DS-SNN-MF model. Values are the defaults in `config.py`. `Pipeline.md` covers the order of operations and the ablation variants.

---

## 1. Task and protocol

**Task.** Three-class diagnosis (CN / MCI / AD) from T1 MRI, PET, CT and tabular features. Labels come from CDR (0 → CN, 0.5 → MCI, ≥1 → AD). The target is the final visit's class.

**Protocol.** Subject-level stratified 5-fold CV (`SPLIT_SEED=42`). In each fold, 15% of the non-test subjects are held out for early stopping. Train, validation and test all use full visit sequences (`TRAIN_VISITS='all'`).

**Reporting.** Test metrics as mean ± std over folds, plus bootstrap confidence intervals over subjects against the baselines. Validation is used only to select checkpoints.

---

## 2. Leakage prevention

| Risk | Prevention | Code |
|------|------------|------|
| **Subject leakage** | Splits are drawn over subjects; all visits of a subject stay together | `make_stratified_folds` in `MODULE/DataModule.py` |
| **Visit / slice leakage** | No visit-level or slice-level splits | `SubjectDataset`, `CrossSectionalWrapper` in `MODULE/DataModule.py` |
| **Label leakage** | CDR and MMSE are not inputs in the primary protocol | `clinical_cols` and `LEAK_FEATURES = ()` in `config.py`; `SUPPORTED_FEATURES` in `Oasis3Module.py` |
| **Normalisation leakage** | Clinical mean, std and imputation fitted on training subjects only | `ClinicalScaler`, `split_sequences` in `MODULE/DataModule.py` |
| **Ensemble leakage** | The clinical ensemble is refitted in every fold on training visits only | `_run_split` in `ExperimentModule.py` |
| **Intensity leakage** | Percentile clip and [0, 1] rescale are per volume | `intensity_normalise` in `OtherModules/mri_preprocess.py` |

For contrast runs, `LEAK_FEATURES` in `config.py` adds `('MMSE',)` or `('CDR', 'MMSE')` to the clinical inputs, and the run folder is named `..._leak-...`. `OtherModules/leaky_demo.py` is a smaller single-split MLP version. It is not used for reported results.

**Features:** `Age, EDUC, MF, eTIV, nWBV, APOE4, Hippocampus, Amygdala, Entorhinal, InfLatVent`. The last four are left + right FreeSurfer volumes divided by intracranial volume. `eTIV`, `nWBV` and these four are MRI-derived, so they overlap with the MRI branch. That is redundancy between sources, not label leakage.

---

## 3. Encoders

Each imaging encoder maps a 64³ volume to a 32-dimensional feature vector.

**MRI (`Pretrained2p5DEncoder`).** Every second axial slice of the medial-temporal crop is resized to 224² and passed through an ImageNet ResNet18. The whole backbone is frozen, including its BatchNorm statistics. Learned attention pools the slice features, followed by LayerNorm and a linear projection. Only these last three parts are trained.

**PET and CT (`SNN3DEncoder`, one each; optional for MRI).** Parametric LIF neurons with learnable decay and threshold, trained with an arctan surrogate gradient:

1. Stem: Conv3D → GroupNorm → PLIF.
2. Three stages, channels `(8, 16, 32)`: spiking stride-2 downsample, then one SEW-ADD residual block.
3. Unrolled for $T=4$ timesteps, with membrane state carried across steps.
4. Average pooling → learnable softmax weights over time → LayerNorm → dropout → linear projection.

Input coding is `direct`: the same intensities at every step. Bernoulli rate coding is available through `SNN_INPUT_CODING`.

**Clinical (`ClinicalEnsemble`).** Soft vote of LightGBM, XGBoost, CatBoost, random forest, extra trees and an RBF-SVM. It is fitted once per fold, then frozen.

---

## 4. Dempster-Shafer model

**Frame.** $\Theta=\{CN,MCI,AD\}$. Mass vectors have length 8, indexed by subset. Sources put mass only on singletons and $\Theta$.

**BBA from imaging features (`DSEvidenceLayer`).** With scale $s=0.5$ and cap $c_{\max}$ (9 when sources are combined, 18 for a single imaging source):

$$
e_c=\min\big(s\cdot\mathrm{softplus}(\mathrm{head}(F))_c,\;c_{\max}\big),\qquad
S=\sum_c e_c+\lvert\Theta\rvert,\qquad
m(\{c\})=\frac{e_c}{S},\qquad
m(\Theta)=\frac{\lvert\Theta\rvert}{S}
$$

**BBA from clinical probabilities.** `proba_to_bba` converts the ensemble's probabilities to a BBA with evidence cap 18.

**Discounting.** When a sample has two or more sources, each BBA is discounted by its reliability $r$ (MRI 0.90, PET 0.90, CT 0.80, clinical 1.0): $m'(A)=r\,m(A)$ for $A\neq\Theta$, with the remainder moved to $\Theta$.

**Combination.** Sources are combined pairwise in the order MRI, PET, CT, clinical. With conflict $K$ and gate $g=\sigma(\gamma(K-\kappa))$, where $\gamma=20$ and $\kappa=0.20$:

$$
m_{\mathrm{fused}} = g\cdot m_{\mathrm{PCR5}} + (1-g)\cdot m_{\mathrm{Dempster}}
$$

`CONFLICT_RULE` can replace PCR5 with `yager` or `ordinal`. A missing PET or CT contributes the vacuous BBA, which leaves the result unchanged.

**Visit accumulation.** Starting from the vacuous BBA, per-visit fused BBAs are combined in time order with Dempster's rule (`TemporalAccumulator`). Gradients flow through all visits during training.

**Decision.** For the full model, with $K$ and the clinical probabilities $p_{\mathrm{clin}}$ taken from the last visit:

$$
\mathrm{decision}=(1-\alpha)\,\mathrm{BetP}+\alpha\,p_{\mathrm{clin}},\qquad
\alpha = 0.15 + (0.40-0.15)\,\sigma\big(20\,(K-0.20)\big)
$$

Ablations set $\alpha=0$ (`ABLATION_PURE_DECISION`). Belief, plausibility and their gap are reported as uncertainty.

---

## 5. Training

$$
L = L_{\mathrm{focal}}(\mathrm{decision}) + 0.8\,L_{\mathrm{aux}} + 0.05\,L_{\mathrm{DS}} + 0.30\,L_K + 0.05\,L_{\mathrm{ign}}
$$

- $L_{\mathrm{aux}}$ is focal cross-entropy on the pignistic probability of the fused imaging sources at the last visit. The clinical ensemble is frozen, so this term gives the imaging branches a direct signal. With the MLP or an imaging-only model it is applied to the auxiliary head.
- $L_{\mathrm{DS}}$ rewards mass on the true class, $L_K$ penalises conflict above $\kappa$, and $L_{\mathrm{ign}}$ pulls $m(\Theta)$ toward a per-class target. $L_{\mathrm{ign}}$ is off in ablations. $L_{\mathrm{DS}}$ and $L_{\mathrm{ign}}$ warm up over the first four epochs.
- AdamW, learning rate 3e-4 with cosine decay, weight decay 1e-3, up to 40 epochs, one subject per batch and gradients accumulated over 4 batches.
- Dropout 0.10, focal gamma 1 and no loss class weights; a weighted sampler balances the classes. Training volumes are augmented with flips, small shifts and intensity jitter.
- Checkpoints are scored on validation macro-F1 and balanced accuracy. An epoch is rejected if a class is never predicted, or if train F1 exceeds validation F1 by more than 0.35. Early stopping (patience 6, at least 8 epochs) starts counting after the first accepted checkpoint.
