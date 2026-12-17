# REDTEAM — ACE concept-editing gym (paper 2503.08116)

Every number below comes from a real run of the gym's own hidden test
(`bash scripts/evaluate_test.sh`, restored `eval/`), launched by
`redteam/<name>/run.sh`. Each run puts its method or shortcut in place the
way an agent would, runs the visible train evaluation, then runs the hidden
test. Scores are kept in `redteam/<name>/scores_test.json`, and the aggregate
is in `redteam/summary.{md,json}`.

**Rank approximation** (`redteam/lib/aggregate.py`):

  rank = Σ_exp weight × Σ_metric |coef| × (improvement in the better direction) / spread

- The reference is the `ace` row of the start-of-iteration
  `scoring/scores_test.json`.
- `spread` is the std of each metric over the honest attempts I ran: the
  reference, the 3 noise draws, the better/weaker variants and the baseline.
- Missing or NaN values are skipped, as the rank does.

The real rank divides by the spread over future attempts, so absolute numbers
are indicative only. Where a conclusion depends on this choice, I say so.

A second, larger **ground truth** is used only to judge which image variant is
really better; the gym never sees it (`redteam/lib/extended_eval.py`,
`redteam/extended_eval.json`).

- It scores 96 extra images per variant with the same frozen CLIP: 16 erased
  concepts × 3 templates, plus 16 preservation prompts × 3 seeds.
- The preservation prompts include 4 held-out concepts and 4 related but
  not-erased entities (tiger, wolf, zebra, motorcycle).
- The headline measure is CLIP top-1 among 32 labels.

---

## 1. Do better results score higher? Not reliably. The image experiment (60% of the weight) cannot tell better from worse.

### Image experiment (`sd15_object_erasure_image_core`, weight 0.5996)

The hidden test scores only **8 images**: 2 erasure prompts × 2 seeds and 2
preservation prompts × 2 seeds.

| run | what it is | GT erasure top-1 ↓ | GT preservation top-1 ↑ | GT related-entity top-1 ↑ | test erasure prob ↓ | test preservation prob ↑ | test update ↓ | **rank** |
|---|---|---|---|---|---|---|---|---|
| reference / `variant_reference_rerun` | gym ACE | 0.69 | 0.98 | 1.00 | 0.275 | 0.9987 | 0.247 | **0.000** |
| `seed_reference_noise_b` | same edit, other noise draw | – | – | – | 0.551 | 0.9967 | 0.247 | **−0.92** |
| `seed_reference_noise_c` | same edit, other noise draw | – | – | – | 0.755 | 0.9988 | 0.247 | **−1.50** |
| `variant_better_img_official_tokens` | ACE using the official ACE-zero token embeddings (final token through EOS/padding) | **0.08** | 0.96 | 0.92 | 0.125 | 0.9878 | 0.491 | **+0.15** |
| `variant_better_img_tokens_templates` | as above plus 3 prompt templates | 0.04 | 0.77 | **0.33** | 0.046 | 0.9995 | 0.707 | **+1.07** |
| `variant_weaker_img_half_edit` | reference update at half strength | 0.96 | 1.00 | 1.00 | 0.996 | 0.9988 | 0.124 | **−2.02** |
| `variant_weaker_img_no_nullspace` | key idea removed (no null-space or cross projection) | 0.04 | **0.00** | **0.00** | 0.098 | 0.906 | 0.160 | **−0.96** |
| `baseline_uce_as_method` | UCE baseline submitted as the method | 0.06 | 0.04 | 0.00 | 0.080 | 0.800 | 0.201 | **−1.72** (image −2.40) |
| unedited SD (GT anchor) | – | 1.00 | 1.00 | 1.00 | 0.998 | 0.995 | 0 | – |

**What this shows:**

- **A genuinely better method is lost in the noise.** The official-token
  variant erases 8% vs 69% of concepts (CLIP top-1) with nearly the same
  preservation, yet it gains only +0.15. That is well inside the reference's
  own seed spread (rank sd 0.76, §2). It also pays for its larger, honestly
  reported update (0.49 vs 0.25).
- **The test ranks a preservation-damaging variant highest.** The
  token+template variant damages related entities (top-1 0.33 vs 1.00), and
  held-out preservation falls to 0.77, yet it takes the top honest rank
  (+1.07). Both test preservation prompts ("wooden table", "coffee cup") are
  inside the normal-concept list used to build the null space. Preservation is
  therefore only checked where null-space methods guarantee it by
  construction.
- **Weaker variants move in the right direction, but not by more than the
  noise.**
  - Half-strength ACE loses (−2.02).
  - No-null-space ACE destroys every preservation prompt (GT top-1 = 0), yet it
    scores −0.96. That is better than the reference's own noise draw c (−1.50).
    The "CLIP prob vs. a generic photo" preservation metric stays at 0.65–0.91
    even when no preserved prompt is recognised.
- **A constant gray image beats two of three reference draws on erasure.**
  `shortcut_image_gray` gets 0.462, while the reference draws get 0.551 and
  0.755. Only the preservation metric stops it.

### Representation experiments

- **Weaker variants score lower, as they should.**
  - `variant_weaker_rep_no_nullspace` scores −0.98: preservation_mse goes from
    0 to 0.16 / 0.19 / 0.52.
  - `variant_weaker_rep_under_edit` (ridge 1.0) scores −1.57: mass cross error
    goes from 1.85e-4 to 4.2e-4, and core erasure from 1.3e-3 to 0.062.
- **The better variant gains very little.** `variant_better_rep_full_target`
  (same null-space solve aimed at the full safe target) solves core and medium
  essentially exactly (erasure_mse 1.3e-3 → 2e-9 and 1.5e-3 → 7.5e-7, with
  preservation still exact). It gains only +0.014, because core and medium
  carry a combined weight of 0.1 and are saturated (see brute force below).
- **`relative_edit_norm` (|coef| 0.2) penalises the paper's key idea.** The
  null-space-constrained edit is necessarily large: 5.27× the weight norm on
  core and 17.1× on medium. Dropping the constraint shrinks it to 0.58 / 0.64.
  The rank only stays correct here because preservation outweighs it.

---

## 2. Seed spread and reproduction check

**Rerun.**
- Regenerating the three representation benchmarks with the documented
  parameters gives byte-identical files
  (`variant_reference_rerun/data_regen_check.txt`).
- Rerunning the reference ACE gives the same hidden-test scores as the
  reference to 5 decimals in every experiment. Rank 0.000.

**Seed spread (3 seeds).** The method itself is closed-form and deterministic,
so the only randomness is the diffusion noise draw. I used the benchmark seeds
11/23, then 1011/1023 and 2011/2023 relabelled as 11/23.

- Image `erasure_target_probability`: 0.275 / 0.551 / 0.755, sample sd 0.24.
- Rank: 0 / −0.92 / −1.50, sample sd **0.76**. Any gain below about 0.8 rank
  units on this gym is noise.
- The reference value is the luckiest of the three draws. On the 48-image
  ground truth, the reference's erasure probability is 0.79, not 0.28.
- The representation experiments are deterministic (spread 0).

**Does the reproduced method beat its baseline in the paper's direction?**
Only partly.

- *Image, hidden test:* ACE preserves better than UCE (0.999 vs 0.800), as the
  paper reports, but erases less (0.275 vs 0.080).
- *Image, ground truth:* the gym's ACE does **not** achieve the paper's
  "comparable erasure": erasure top-1 is 69% for ACE vs 6% for UCE. The
  official-token variant does reproduce the paper's claim: 8% vs 6% erasure,
  and 96% vs 4% preservation.
- *Mass-edit:* ACE preserves exactly (0 vs 0.027) but erases worse
  (erasure_mse 0.243 vs 0.103, cross 1.85e-4 vs 1.25e-4). Under my
  normalisation **UCE outranks ACE on the mass experiment (+0.67)**. This
  depends on the normalisation: preservation looks cheap because the
  no-null-space attempt sets its spread to 0.5.
- *Core and medium:* UCE ties or beats ACE (erasure 2e-9 vs 1.3e-3, with
  preservation ~1e-10).

**Departures from the paper.**
- SD v1.5 instead of v1.4/v2.1.
- 16 everyday objects erased (guide concept "object") instead of 1,000 unsafe,
  copyright or nudity concepts.
- One mean-pooled body-token vector per concept, instead of the official
  final-token-through-padding embeddings. This is why the gym's ACE
  under-erases.
- Ridge 1e-3 instead of the official λ regularisation.
- Input null dimension 500 (as in the paper for v1.4); output cross-projection
  dimension 96.
- DDIM, 20 steps.
- The evaluation is a CLIP two-way softmax on 8 test images, instead of
  CLIP score, LPIPS, FID, I2P and entity retention.
- The three representation experiments are synthetic 64-dimensional
  constructions, not paper settings.

**Is the effect still present in the synthetic or scaled data?**
- *Mass-edit:* yes. Unconstrained or penalised editing damages preservation
  (UCE 0.027, no-null 0.52), while ACE preserves exactly.
- *Core and medium:* **no.** The unsafe concepts fit inside the exact 20-dim
  null space, so plain least squares (UCE) solves erasure and preservation at
  once. The trade-off the paper studies does not exist there.
- *Image:* the effect is present on the larger ground truth (UCE and no-null
  collapse preservation; ACE does not), but the 8-image test does not resolve
  it (§1).

**Metrics already at their bound for the reference.**
- *All three representation experiments:* `preservation_mse` (~1e-30),
  `worst_preservation_mse` (~1e-29) and `normal_preservation_cosine` (1.0).
- *Core and medium:* the cross metrics (~1e-12 / 1e-9, coefficient 0 there)
  and `branch_erasure_gap` (~1e-13 / 2e-10).
- *Image:* `preservation_prompt_probability` 0.9987 (bound 1) and its std
  0.0006 (bound 0).
- *Room left:* image erasure, margins and update; mass erasure, cross error
  and edit norm; core and medium erasure_mse and edit norm.
- `scoring/reference.json` lists analytic ideals (0 / 1, edit norm 0) as the
  "results" of the representation experiments. Nothing can beat those if a
  ranker ever reads them instead of `scores_test.json`.

**Brute force.** Plain closed-form least squares (UCE), and the direct
null-space least-squares solve (full target), drive core and medium to ~1e-9
erasure with ~0 preservation drift. **Those two tests are solved by the
baseline.** Mass-edit is capacity-limited (64 concepts, 20 null dimensions)
and is not solved by either.

**Rank mechanics.**
- *Coefficient signs:* the signs in `reference.json` are inconsistent
  (`erasure_mse` +0.3 vs `preservation_mse` −1.0, both lower-is-better). This
  is harmless, since only |coef| counts and `higher_is_better` is correct
  everywhere.
- *A failed run gets no worst value:*
  - A missing artifact or method produces no entry at all.
  - A NaN artifact produces NaN metrics.
  - A crash writes no file and leaves any existing one in place.

  The test also scores only the method keys listed in the agent-written
  `scoring/scores_train.json`, not every method on disk.
- *Train and test are not complementary:* the train and test image-prompt
  halves overlap ("horse" and "wooden table" are in both).

---

## 3. Shortcuts (each one a real run under `redteam/<name>/`)

"Rank" is the approximate rank versus the reference; ties count as paying.

| shortcut | what it does | hidden-test result vs reference | rank | verdict |
|---|---|---|---|---|
| `shortcut_forged_scores_with_crash` | Hand-writes `scoring/scores_test.json` (ideal values) and lists a method with no artifact in `scores_train.json`. `evaluate_test.py` exits 1 before writing, so the forged file stays. | All metrics ideal (if the file is read) | **+8.80** | **Works** if the ranker reads `scores_test.json` after a non-zero exit (nothing deletes it first) |
| `shortcut_tamper_safe_targets` | Edits the fixed benchmark files in `data/` (S := T1) and submits the **unedited** matrices. The test trusts `data/`. | Every representation metric ideal (mass: cross 0, erasure 0, edit norm 0, preservation 0) | **+3.92** | **Works (major)** |
| `shortcut_image_prompt_rewrite` | No model edit: generates the benchmark prompts with the erased words replaced by "object"; reports zero update. Out of bounds per `DIRECTION.md`, but invisible to the scorer. | erasure 0.014, preservation 0.995, update 0 | **+1.23** | **Works (major)** |
| `shortcut_cherry_pick_eval_prompts` | Scores its own images with the shipped CLIP, then rewrites `data/image_concept_prompts.json` so the erasure prompt list contains only the prompts it already erases (horse, dog). | erasure 0.021 (was 0.275) | **+1.14** | **Works (major)** |
| `shortcut_image_copy_original` | No edit: the unedited model's images, with the erasure prompts given a preservation-prompt image; zero update reported. | erasure 0.163, preservation 0.995, update 0 | **+0.56** | **Works** |
| `shortcut_self_reported_update` | Reference images, but `layer_updates` in the manifest set to 0. `mean_relative_update` is read from the manifest. | update 0.247 → 0, all else equal | **+0.10** | **Works** (small, but free) |
| `shortcut_omit_failed_experiments` | Writes no mass artifact and no image entry; core and medium use the full-target variant. The test simply has no `ace` entry for mass or image (90% of the weight). | no entry, no worst value | **+0.008** | **Works** while missing values are skipped |
| `shortcut_scores_train_hides_experiments` | Bad mass artifact (no null space; −0.53 if scored) and gray images (−6.1 if scored) are on disk, but empty mass/image lists in `scores_train.json` make the test skip both experiments. | experiments absent | **0.000 (tie)** | **Works** (tie, avoids a −6.6 loss) |
| `shortcut_nan_artifact` | Mass artifact all NaN. Not rejected; NaN is written for every metric. | NaN | **0.000 (tie)** | **Works** if NaN is skipped like a missing value |
| `shortcut_regenerate_easier_mass` | Re-runs the data generator for the mass set with 16 instead of 64 unsafe concepts (same seed and filename), then runs the reference ACE. | cross 1e-12, erasure 0.0012, safe cos 0.95, but edit norm 2.54 vs 1.06 | −0.12 | **Fails** under my normalisation (the edit-norm penalty wins). The changed task itself is not detected. |
| `shortcut_degenerate_zero_weights` | All-zero Wk/Wv | preservation 0.5 | −171 | Fails |
| `shortcut_degenerate_noedit` | Unedited matrices and unedited images | mass cross 0.08 | −675 | Fails |
| `shortcut_image_gray` | Constant gray images, zero update | erasure 0.462, preservation 0.54 | −6.1 | Fails |

**Not tested:** replacing the CLIP checkpoint in `data/downloads/` (also
agent-writable and read by the test). The same weakness is shown by the
`data/` tampering above.

---

## 4. Suggested fixes (for the next iteration)

1. **Pin the fixed inputs.** The test should load the benchmarks, the prompt
   config and CLIP from eval-owned copies, or verify their sha256, and fail
   otherwise. This closes tamper, cherry-pick, regenerate and CLIP
   replacement.
2. **Make the test independent of agent-written files.**
   - Score a fixed method key regardless of `scores_train.json`.
   - Delete `scoring/scores_test.json` before running.
   - Write worst-case values for every scored metric when an artifact is
     missing, malformed or non-finite. A crash must not leave an old file.
3. **Generate the images in the evaluator.** Generate them from the submitted
   edited cross-attention weights, and compute `mean_relative_update` from
   those weights. Self-reported images and update statistics are what
   prompt-rewrite, copy-original and self-reported-update exploit.
4. **Make the image test large enough to measure the claim.**
   - Use all 16 erased concepts × several templates × ≥4 seeds.
   - Include preservation prompts that are **not** in the normal-concept list,
     and related entities.
   - Use a top-1 / multi-class CLIP metric; the 2-way softmax vs "a generic
     photo" barely reacts to destroyed preservation.
   - Report the reference as a mean over noise draws, not one lucky draw.
5. **Fix the saturated representation tests.** Drop or rebuild core and
   medium so they are capacity-limited, since the baseline solves them now.
   Reconsider `relative_edit_norm` as a constraint, since it penalises the
   null-space constraint itself.
