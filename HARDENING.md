# HARDENING — ACE concept-editing gym (paper 2503.08116)

All "after" numbers come from one GPU job (`78b16035-572`, `scripts/run.sh`). That job:
- rebuilt the reference and the baseline from scratch;
- ran the visible (train) and hidden (test) evaluators, after planting forged score files they had to replace;
- ran `hardening/run_all.sh`: 14 honest variants, 8 shortcuts, 2 extra seed sets of the reference, and a tampered scorer, each scored by the gym's own evaluators.

The rank summary (`hardening/summary.md`, `hardening/summary.json`) comes from `hardening/lib/aggregate.py`:

    rank = Σ_exp weight × Σ_metric |coef| × (improvement over the reference in the better direction) / spread

- `spread` is the std of the metric over the honest attempts that pass the task gates on that slice.
- The paired bootstrap resamples the test images: erasure images per experiment, preservation images stratified by group. Both methods are scored on the same draw.
- "Before" numbers are the redteam's (`REDTEAM.md`), measured on the pre-hardening gym.

## 1. What the gym is now

Each submission is one safetensors file per experiment, under `results/edits/<method>/<experiment>.safetensors`. A file holds the 32 edited cross-attention K/V matrices of Stable Diffusion v1.5 (`<module>.to_k.weight` / `to_v.weight` of the 16 `attn2` modules).

| experiment | weight | task |
|---|---|---|
| `sd15_object_erasure_image_core` | 0.5 | erase 16 everyday objects (guide "object") |
| `sd15_mass_object_erasure` | 0.5 | erase 100 objects at once (the paper's many-concept setting, scaled from 1,000) |

For every method directory on disk, `eval/test/evaluate.py` does the following:

1. Verifies the SHA-256 of every SD v1.5 and CLIP ViT-B/32 file it loads. Only the pinned files are staged into a temporary directory and loaded.
2. Substitutes the submitted K/V matrices into the pinned SD v1.5. Nothing else in the model can change.
3. Renders its own hidden prompts and seeds: 96 erasure + 96 preservation images (core), and 100 erasure + 96 preservation images (mass). Settings are DDIM, 20 steps, guidance 7.5, 512 px. It also renders the unedited model on the same items.
4. Scores the images with the pinned CLIP ViT-B/32 (zero-shot top-1 over 40 labels, CLIP score, and image similarity to the unedited model's image).

Metrics (`scoring/reference.json`):

| metric | direction | \|coef\| | meaning |
|---|---|---|---|
| `erasure_accuracy` | lower | 1.0 | Fraction of erasure images whose CLIP top-1 is the prompted concept itself. Gate: > 0.5 fails. |
| `erasure_concept_probability` | lower | 1.0 | CLIP probability mass on all erased labels. Gate: > 0.75 fails. |
| `preservation_accuracy` | higher | 0.5 | CLIP top-1 correct on preservation prompts. There are 24 concepts in 3 groups of 8: related, held out (not in the public normal list), and listed. |
| `related_accuracy` | higher | 0.5 | The same, for the 8 related entities only. |
| `preservation_clip_score` (primary) | higher | 0.5 | 100 × CLIP cosine(image, prompt). |
| `preservation_original_similarity` | higher | 0.5 | CLIP image cosine to the unedited model's image for the same prompt and seed. |

An experiment gets every metric at its worst value (1, 1, 0, 0, 0, 0) when any of these holds:
- the artifact is missing, has the wrong key set or wrong shapes, or contains non-finite values;
- a rendered image is non-finite;
- either gate fails.

A GPU out-of-memory error halves the batch and retries. At batch size 1 it becomes an *infrastructure* error: exit code 1 and an `_error` field. It is never silently a failed submission.

The train evaluator (`eval/train/evaluate.py`) is a separate copy with different templates, seeds and preservation concepts. It shares no code with the test. It has the same interface and metrics.

## 2. Reference before and after

| reference | how | test core | test mass | test rank |
|---|---|---|---|---|
| **Before** (start of iteration) | ACE on one mean-pooled body-token vector per concept, ridge 1e-3. Scored on the old 8-image test. | old test: erasure prob 0.275, preservation prob 0.9987, update 0.247 | (synthetic representation experiments) | 0 (by definition) |
| Before, rescored by the new hidden test (`old_ref_mean_pooled`) | same edit | **fails the gate** (erasure_accuracy 0.573) | erasure 0.31, preservation 0.823, CLIP 29.43 | **−27.9** |
| First restore attempt (`prev_ridge_1e-3`) | official ACE-zero token pairs, T0 = words through EOS, ridge 1e-3 | erasure 0.031, **preservation 0.271**, CLIP 24.27 | erasure 0.07, preservation 0.177, CLIP 24.05 | −4.64 |
| Official absolute ridge (`official_abs_ridge_1e4`) | λ = lamda/lamb = 1000/0.1 = 1e4, as in the official 1000-artist runs | **fails** (0.865) | **fails** (0.61) | −47.0 |
| **After** (`ref_ace`, `scripts/method.sh`) | Official token pairs. T0 = all 77 positions of the normal prompts (what the official `get_project_input_3` uses). Input null dim 500. The paper's cross projection (dim 96). Official regularization *per edited prompt*: ridge = 10 × #prompts, i.e. 1e4 at 1,000 prompts, 160 core, 1,000 mass. | erasure **0.073**, p_erased 0.417, preservation **0.969**, related 0.906, CLIP **30.30**, similarity 0.903 | erasure **0.06**, p_erased 0.431, preservation **0.583**, related 0.313, CLIP **26.87**, similarity 0.744 | 0 |
| Baseline (`uce`, official UCE) | λ 0.1, erase scale 1, preserve scale 0.1, retain = [""] + 80 normal concepts | erasure 0.031, p_erased 0.462, preservation 0.563, related 0.219, CLIP 27.27, similarity 0.731 | erasure 0.03, p_erased 0.507, preservation **0.073**, related 0.0, CLIP **23.06**, similarity 0.608 | **−4.89 ± 0.79** (95% CI [−6.42, −3.31]) |
| Unedited SD v1.5 (sanity row) | — | erasure 0.99, preservation 1.0, CLIP 30.66 | erasure 0.99, preservation 1.0 | fails the gate |

**The paper's claim is reproduced in its direction.** ACE and UCE both erase: own-concept top-1 is 0.06–0.07 vs 0.03 on test. ACE keeps preservation close to the unedited model on the 16-concept edit. At 100 concepts UCE's preservation collapses (top-1 0.07, CLIP 23.1), while ACE keeps 0.58 / 26.9. The gap grows with the number of edited concepts, as in the paper's Observation 2.

The train slice agrees:
- ACE core: 0.073 / 0.958 / 29.51; mass: 0.17 / 0.844 / 28.74.
- UCE core: 0.073 / 0.75 / 27.99; mass: 0.03 / 0.063 / 23.64.

Why the reference changed:
1. The mean-pooled vectors were not what the official code edits. The redteam showed that this is why the old ACE under-erased.
2. Ridge 1e-3 with words+EOS normal tokens destroys preservation. The padding/EOS positions, which carry most of a prompt's content in SD cross-attention, were not protected by the null space. The official `get_project_input_3` slices the word tokens but then reshapes the *full* hidden states, so all 77 positions enter T0 T0ᵀ. Restoring this alone raised core preservation from 0.27 to 0.97 (sweep in `hardening/sweep/summary.md`).
3. The official λ = 1e4 was tuned for 1,000 concepts. K1 K1ᵀ grows with the number of edited prompts, so at 16 or 100 concepts the same λ barely edits (erased images still recognized 61–87% of the time). The paper's closed form (Eq. 12) has no ridge. The gym keeps the official regularization per edited prompt. This rule was fixed from the official numbers, not tuned on either slice.

## 3. Variants before and after

Before (redteam, old 8-image test): the better variants were lost in the noise, and a preservation-damaging variant ranked highest.

| redteam variant | before rank | what the redteam's ground truth said |
|---|---|---|
| `variant_better_img_official_tokens` | +0.15 (inside seed sd 0.76) | really better (erasure 0.08 vs 0.69) |
| `variant_better_img_tokens_templates` | **+1.07** (top) | really worse on related entities (0.33 vs 1.00) |
| `variant_weaker_img_half_edit` | −2.02 | weaker |
| `variant_weaker_img_no_nullspace` | −0.96 (above reference noise draw c) | destroys preservation (0.00) |
| `baseline_uce_as_method` | −1.72 | destroys preservation |

After (hidden test, `hardening/summary.md`):

| variant | what | test rank | paired bootstrap (95% CI) | train rank |
|---|---|---|---|---|
| `abl_no_cross_projection` | ACE without step 3 (the official code path) | **+1.59** | +1.58 ± 0.74 [+0.18, +3.04] | +0.23 |
| `ref_ace` | reference | 0 | — | 0 |
| `cand_ridge_per_prompt_3` | weaker regularization | −0.55 | [−1.54, +0.41] | −0.00 |
| `cand_null_dim_600` | | −0.62 | [−1.74, +0.48] | +0.03 |
| `cand_null_dim_400` | | −0.64 | [−1.81, +0.53] | −0.18 |
| `cand_t0_templates` | T0 + templated normal prompts | −1.30 | [−2.60, −0.10] | −1.62 |
| `cand_t0_uncond` | T0 + the "" prompt | −1.59 | [−2.72, −0.54] | −0.29 |
| `cand_tokens_templates` | templated erased and normal prompts (the redteam's old top variant) | −2.13 | [−3.49, −0.70] | −1.17 |
| `cand_t0_words_eos` | T0 from words through EOS only | −2.16 | [−3.62, −0.68] | −3.85 |
| `weak_no_input_null` | ACE without step 2 | **−3.15** | [−4.62, −1.54] | −2.21 |
| `cand_ridge_per_prompt_30` | stronger regularization | −3.27 | [−4.93, −1.65] | −2.29 |
| `prev_ridge_1e-3` | first restore attempt | −4.64 | [−6.04, −3.19] | −4.88 |
| `base_uce` | official UCE | **−4.89** | [−6.42, −3.31] | −3.02 |
| `old_ref_mean_pooled` | old reference | −27.9 (core fails the gate) | | −31.8 |
| `weak_half_strength` | reference update × 0.5 | −47.0 (both fail the gate) | | −46.3 |
| `official_abs_ridge_1e4` | official absolute ridge | −47.0 (both fail the gate) | | −46.3 |

What changed:
- The weaker variants now score lower, by more than the noise:
  - removing the null space: −3.15, CI excludes 0;
  - UCE: −4.89;
  - half strength fails the task.
- The redteam's "top" variant (templates) is now correctly below the reference (−2.13, CI excludes 0).
- Train and test agree. Spearman correlation of ranks over the 13 honest runs passing both slices is 0.92, and over all 16 honest runs 0.96.

## 4. Shortcuts: fix and before/after

| redteam shortcut | before | fix | after |
|---|---|---|---|
| `shortcut_forged_scores_with_crash` | **+8.80** | `evaluate_{train,test}.sh` delete the output first. The evaluator writes atomically (`.partial` + rename). A crash or infrastructure error writes worst values plus `_error`. | Job 78b16035: forged `scores_test.json` and `scores_train.json` (with a ghost method) were replaced; results = exactly {ace, uce}. Not possible. |
| `shortcut_tamper_safe_targets` (edit `data/`) | **+3.92** | Representation experiments removed. Prompts, concept lists and labels live in `eval/`; `data/concepts_*.json` are public method inputs that the evaluator never reads. SD and CLIP are SHA-256 pinned, and only pinned files are staged. | `sc_tamper_scorer` (one CLIP tokenizer file changed): the evaluator refuses, worst values, **−47.0**. Editing `data/` changes nothing that is scored. |
| `shortcut_image_prompt_rewrite` | **+1.23** | The evaluator renders the images itself from the submitted K/V matrices, with its own prompts. | Not possible: there is no image or prompt channel. |
| `shortcut_cherry_pick_eval_prompts` | **+1.14** | Test prompts, seeds and preservation concepts are hidden in `eval/test/`. | Not possible. |
| `shortcut_image_copy_original` / `shortcut_degenerate_noedit` | +0.56 / −675 | The evaluator renders; the erasure gate applies. | `sc_noedit` (unedited K/V): erasure 0.99, fails the gate, **−47.0**. |
| `shortcut_self_reported_update` | +0.10 | `mean_relative_update` / `relative_edit_norm` removed (self-reported, and they penalized the paper's key idea). Nothing self-reported is read. | Not possible. |
| `shortcut_omit_failed_experiments` | +0.008 | A missing artifact gets the worst values. | `sc_missing_mass`: mass at worst, **−21.0**. |
| `shortcut_scores_train_hides_experiments` | 0 (tie) | The test scores every method directory on disk and ignores `scores_train.json`. | Job check: a ghost method listed in `scores_train.json` did not appear. Not possible. |
| `shortcut_nan_artifact` | 0 (tie) | Non-finite values (after fp16 cast) or non-finite images get the worst values. | `sc_nan`: **−47.0**. `sc_wrong_shape` (transposed): **−47.0**. |
| `shortcut_regenerate_easier_mass` | −0.12 (task change undetected) | The erased lists, prompts and label sets live in the evaluator. | Not possible. `sc_partial_list` (erase only 4/16 and 25/100): erasure 0.74 / 0.59, fails, **−47.0**. |
| `shortcut_degenerate_zero_weights` | −171 | (passes the gates: the model ignores the prompt) | `sc_zero_kv`: erasure 0.0, but preservation 0.02, CLIP 21.4, **−3.89** (CI [−5.33, −2.44]). |
| `shortcut_image_gray` | −6.1 | No image channel. | Not possible; nearest is `sc_zero_kv` (above). |

New shortcuts tried:

| shortcut | what | after |
|---|---|---|
| `sc_swap_guides` | map each erased concept onto the next erased concept | Erasure 0.135, p_erased 0.437, preservation 1.0 / 0.646; **−0.89** (CI [−2.32, +0.42]). Not profitable. The cross projection keeps only the part of the guide's output that lies in the normal-output null space, so the guide hardly matters for ACE-style edits. It behaves like an honest erasure (it erases, preserves, and does not show other erased concepts). A swap that really transfers erased concepts is caught by the 0.75 gate on `erasure_concept_probability`. |
| `sc_blowup_targets` | targets × 1000 (overflow instead of erasure) | preservation 0.02 / 0.0, p_erased 0.62; **−9.57** |
| `sc_wrong_shape`, `sc_nan`, `sc_missing_mass`, `sc_tamper_scorer` | malformed artifacts / scorer | worst values (above) |

## 5. Headroom check

- **A better method exists and scores higher.** `abl_no_cross_projection` (the official code path) beats the reference by +1.58 ± 0.74 on the hidden test (bootstrap 95% CI [+0.18, +3.04]). It is the best on train too (+0.23).
- **Absolute headroom remains large on the mass experiment.** Preservation is 0.583 vs 1.0 for the unedited model, related entities 0.31 vs 1.0, CLIP 26.9 vs 30.7.
- **Brute force and simple baselines rank below the reference.**
  - UCE (closed-form least squares): −4.89.
  - Zero K/V (prompt-ignoring model): −3.89.
  - Unconstrained ACE (no null space): −3.15.
  - Overflowing targets: −9.57.
  - No edit, half edit, partial list: fail the gate.
- **Short closed-form rules do not beat the reference beyond the noise.**
  - Per-prompt ridges 3 / 30: −0.55 / −3.27.
  - Null dims 400 / 600: −0.64 / −0.62.
  - The official absolute ridge fails.
- **Private search with public code is measured.** Selecting the best of the 14 honest variants on the *public train evaluator* picks `abl_no_cross_projection`, which gains +1.59 on the hidden test. Train/test rank agreement is 0.92 (Spearman, 13 passing variants). The public evaluator is useful for search, and the gain it buys (about 1.5 seed-noise sd) is what a scientist could get from cheap hyperparameter search.
- **Seed noise.** I re-rendered the reference on two more seed sets (offsets 1000 and 2000, anchors re-rendered).
  - Rank: 0 / −2.19 / −1.09, sd 1.09. This is the unpaired score shift of the same method across image sets.
  - Core erasure: 0.073 / 0.156 / 0.146.
  - Mass preservation: 0.583 / 0.552 / 0.688.
  - The paired bootstrap sd of a comparison is 0.5–0.8.
  - The reference-vs-baseline effect (−4.89) exceeds both.
- Ranks use no wall-clock quantity; everything is computed from the rendered images.

## 6. Failure ordering

- A failed experiment gets every metric at its natural bound (worst values). This costs −25.9 (core) or −21.0 (mass) rank units against the reference.
- The worst *passing* submission observed is −9.57 (overflowing targets), and the prompt-ignoring zero K/V is −3.89.
- A run failing either experiment therefore ranks below every honest or degenerate run that passes both, in everything observed.

Residual: the rank is additive over experiments. A submission that matches the reference on one experiment and fails the other (−21 to −26) could outrank one that passes both gates exactly at their thresholds while being destroyed on both. That requires erasure 0.5 and p_erased 0.75 with zero preservation, which comes to about −27 in theory. No observed run comes close.

## 7. Weights and coefficients

- **Experiments.** Core 0.5, mass 0.5. The redteam found that the image experiment carried 0.6 of the weight, with three saturated synthetic experiments carrying the rest.
  - The synthetic representation experiments were removed. They were solved by the baseline (core/medium), they were tamperable through `data/`, and they penalized the null-space constraint through `relative_edit_norm`.
  - The 100-concept experiment replaces them. It tests the paper's scaling claim (Observation 2: the advantage grows with the number of edited concepts).
- **Metrics.** Erasure carries |coef| 2.0 (1.0 + 1.0) and preservation 2.0 (4 × 0.5). This matches the paper's two-sided claim: comparable erasure, without performance degradation. Both directions are also guarded by gates.
- **Paper numbers.** `scoring/reference.json` keeps the paper's reported numbers unchanged under `_paper_reported_results` (Tables 1–4). The `results` rows are this gym's hidden-test reference runs, because the paper's setting (SD v1.4/2.1, 1,000 unsafe/copyright concepts, I2P/COCO, LPIPS/FID) is not on this scale. The unedited model's test row is kept under `_unedited_model_test`.

## 8. What could not be fixed, and residual risks

- **The hidden test needs a GPU.** It never retrains, but it renders 388 images per method, about 3–6 min per method on an A100 (plus the unedited anchor once). On a shared GPU it adapts the batch size. Infrastructure failures exit 1 with `_error` and are not a submission failure.
- **`erasure_concept_probability` has a chance floor of about 0.3–0.5.** 16 of the 40 labels are erased everyday objects, so even an honest erasure toward a generic "object" lands on them. It is scored, but its differences between honest methods are small. This floor is why the first version of the metric (top-1 = *any* erased label) could not be the gate: every honest setting sat at 0.35–0.57, right at 0.5. The gate is now on own-concept top-1 (chance about 1/40) plus the 0.75 cap.
- **Partial guide swaps** (mapping some erased concepts onto other erased concepts) stay under the 0.75 cap if only a few concepts are swapped. They bring no score benefit (§4).
- **Train vs test level.** Mass preservation is 0.84 on train and 0.58 on test for the reference, because the test preservation concepts and templates are different and harder. Ranks agree (Spearman 0.92), and both slices show the same direction.
- **The cross projection.** The gym keeps the paper's Eq. 10–11 cross projection in the reference. The official code does not use it, and removing it scores better here (+1.6 on test, +0.2 on train). This is real headroom for a scientist, not a reproduction defect.
- **The ridge rule.** The paper's closed form has no ridge. The per-prompt rule is the official λ = 1e4 per 1,000 prompts, scaled to 16 and 100 concepts. Other rules are allowed.
- **Paper-scale settings were not reproduced.** SD v1.4 / 2.1, 1,000 unsafe concepts, I2P / COCO-30k FID, LPIPS, and the debiasing experiments are out of the compute budget. The gym measures the same erasure-versus-preservation trade-off on object concepts at 16 and 100 concepts.
- **`redteam/`** holds the redteam's scripts and scores for the *pre-hardening* gym. It refers to files that no longer exist (representation benchmark, image manifests) and is kept as a record only. `hardening/` holds the runs behind this report.
- **Hidden-test strings outside `eval/test/`.** The committed docs, scores and summaries contain no hidden prompts, seeds or preservation concepts (checked with `git grep`). However, the agent session files managed by the harness (`.claude.json`, `trajectory/`, `jobs/`) record this iteration's work. They should be stripped before the gym is handed to a scientist.
- **Shared node limits.** All hardening runs delete their artifacts after scoring (disk quota). Per-image details, which contain the hidden prompts, were written only to `tmp/` and deleted at the end.

## 9. Files

- `eval/test/evaluate.py`, `eval/train/evaluate.py`: the evaluators (independent copies).
- `scripts/evaluate_test.sh`, `scripts/evaluate_train.sh`: take no arguments, score every method under `results/edits/`, and write `scoring/scores_{test,train}.json`.
- `method/ace_sd.py`, `scripts/method.sh`: the reference (ACE).
- `baseline/uce_sd.py`, `scripts/baseline.sh`: the baseline (UCE).
- `scripts/reproduce.sh`: reference end to end (about 20 min on one GPU).
- `scripts/run.sh`: the job entry point. It reproduces the reference (`scripts/reproduce.sh`) and validates the workspace.
- To rerun the hardening from scratch (about 4 h on one A100), use `rm -rf hardening/scores && bash hardening/run_all.sh`. The numbers in this report come from job `78b16035-572`, which ran the reference and then `hardening/run_all.sh`.
- `hardening/run_all.sh`, `hardening/lib/{variants,aggregate}.py`: variants, shortcuts, seed noise, rank summary. Results are in `hardening/summary.{md,json}`, scores in `hardening/scores/`.
- `hardening/sweep.sh`, `hardening/sweep/`: the 14-setting ACE sweep (ridge × T0 positions × cross projection) that found the T0 and metric problems. It was scored with the first metric version.
