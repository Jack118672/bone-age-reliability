# Bone age prediction intervals across recorded sex and age

## Research question

For a frozen hand X-ray regression model, do separate calibration sets for the dataset's recorded sex categories reduce the worst category's absolute deviation from 90% interval coverage, and how does that behavior change when only 100, 300, or 1,000 calibration examples are available?

The main comparison uses the **same point predictions** with global versus recorded-sex-specific split conformal intervals. Its primary endpoint considers the distance from the nominal coverage target, because equally poor coverage in both categories can produce a misleadingly small between-category gap. A prespecified calibration-size sweep tests a practical limitation: small calibration groups can produce unstable or very wide intervals. Conformal prediction and bone-age AI already exist; this project is a controlled reproducible evaluation, and makes no claim to invent either technique.

This repository contains implementation and synthetic correctness checks. **No model has been trained or evaluated on real medical data, and no patient-data performance is reported.** A separate GitHub Actions CPU smoke test has executed forward/backward computation, an optimizer update, and checkpoint restoration for both model variants using synthetic tensors and random initialization. See [VALIDATION.md](VALIDATION.md) for the verified run, exact scope and remaining checks; a real-data pilot is still required.

## Dataset and access

Use the official [RSNA Pediatric Bone Age Challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017). It links training images (9.6 GB), training annotations, validation images, and the terms of use. Download the labeled training release and read its attribution terms. Do not assume the original challenge validation or test labels are available. This study makes its own held-out partitions from the labeled training release.

The expected annotation columns are `id`, `boneage` (months), and `male` (`true/false` or `0/1`). Images are named `<id>.png`. An optional verified `patient_id` column can be added from an authorized source mapping. The standard CSV does **not** establish patient identity. The recorded binary field does not describe gender identity, ethnicity, or other demographic groups.

## Frozen protocol

1. Validate labels, require every image to exist, decode every image, and hash decoded grayscale pixels. Conflicting duplicate labels stop preparation.
2. Join known patient IDs and exact-image duplicates into connected groups. Keep one representative per group: the first image ID in lexical order. This choice is independent of age and model error. Save all excluded records. This avoids counting known repeated records as independent calibration observations.
3. Split representatives into approximately 65% training, 15% validation, 10% calibration, and 10% test. Preparation tries stratification by recorded sex and fixed bone-age band; sparse strata trigger a recorded unstratified fallback. Group rounding can slightly change the percentages.
4. Train the model using training images only. Compute target mean, target standard deviation, and median baselines only from the training split. Select the checkpoint by validation MAE. Keep calibration and test labels out of model selection.
5. Freeze the point model. Estimate interval radii only from calibration residuals. Evaluate both prespecified interval methods on the same test examples.
6. Run the predeclared calibration-size analysis. Repeat each available size 20 times using a fixed seed. Treat this as a diagnostic; do not select a preferred model, interval method, or sample size from the test results.

Without verified patient IDs, these are **deduplicated image splits**, and unknown repeated patients remain possible. Exact-image hashing cannot detect different images of the same person or all near-duplicates. Even when IDs are supplied, their source mapping must be verified. This limitation affects the independence assumptions behind uncertainty intervals and bootstrap estimates.

## Installation

Use Python 3.11 or newer. Install a matching PyTorch/torchvision pair for your CPU or GPU using the [official PyTorch installer](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
python test_project.py
python research.py --help
```

The initial authoring environment lacked PyTorch and torchvision: seven tests passed and one optional neural test was skipped, as preserved in [validation_report.json](validation_report.json). Subsequent [GitHub Actions run 46186984060](https://github.com/Jack118672/bone-age-reliability/actions/runs/46186984060), on 28 November 2026 at commit `9bd379918e625b6825ba31d94e9e2c2178bd2aad`, reproduced the seven-pass/one-skip numerical result and passed all five JavaScript tests. Its separate CPU job passed the one neural smoke test, including both image-only and image-plus-sex subcases, with no skips and `REQUIRE_NEURAL_TESTS=1`. That job used Python 3.11.18, PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu. This verifies limited synthetic CPU execution; pretrained initialization, GPU execution, real-data training/evaluation and the complete notebook workflow remain unverified.

## Run the main experiment

Run commands from this folder. Use an actual dataset directory in place of the paths below.

```bash
python research.py prepare --csv /path/to/boneage-training-dataset.csv --images /path/to/boneage-training-dataset --out prepared
python research.py train --manifest prepared/manifest.csv --out runs/sex_17 --seed 17
python research.py predict --manifest prepared/manifest.csv --checkpoint runs/sex_17/best.pt --split cal --out predictions/sex_cal.csv
python research.py calibrate --predictions predictions/sex_cal.csv --out predictions/sex_calibration.json
python research.py predict --manifest prepared/manifest.csv --checkpoint runs/sex_17/best.pt --split test --out predictions/sex_test.csv
python research.py evaluate --predictions predictions/sex_test.csv --calibration predictions/sex_calibration.json --out results/sex_17
python plot_results.py --results results/sex_17
python research.py calibration-sweep --cal-predictions predictions/sex_cal.csv --test-predictions predictions/sex_test.csv --out results/calibration_sweep
```

The default model is ImageNet-pretrained ResNet18, a 16-feature embedding of the recorded sex field, and a regression head. Images are converted to grayscale while retaining input precision, scaled to their own intensity range, padded to a square, resized to 224 pixels, and repeated across three channels. The pipeline uses fixed ImageNet input normalization. Target normalization uses training data only. Training augmentation uses modest rotation, translation, brightness, and contrast changes. Validation, calibration, and test preprocessing are deterministic.

Defaults: 20 maximum epochs, batch size 16, AdamW learning rate 0.0001, weight decay 0.0001, Smooth L1 loss, and validation-based early stopping after five nonimproving epochs. These are starting settings, not optimized performance claims. A GPU is recommended. No fixed runtime or memory promise is made. For a larger resolution experiment, set `--size 384` before training and keep that choice fixed across the comparison.

Use `--random-init` for a download-free model execution check. It changes the initialization and should not silently replace the pretrained main experiment. Use `--device cpu` if needed. If data access, memory, or download errors occur, resolve them before interpreting model output.

For an image-only ablation, add `--image-only` and use a new run directory, then repeat the calibration and prediction sequence for that checkpoint. The three prespecified training seeds are 17, 29, and 43. Repeat the complete sequence for each seed, using the **same** prepared manifest and distinct prediction/calibration/output filenames. Report all prespecified seeds; never report only the best test result.

## Interval calculation and interpretation

For each calibration example, calculate the absolute difference between its true bone age and the model's prediction. With `n` calibration residuals and target miscoverage `alpha`, use sorted residual number `ceil((n + 1) * (1 - alpha))`, counting from one. If that rank exceeds `n`, the radius is infinite. The default `alpha=0.10` requests 90% coverage.

The global method uses all calibration residuals. The recorded-sex-specific method calculates the same quantile separately for values 0 and 1. Its calibration subset sizes are reported. A missing category produces an infinite interval, not a guessed finite result. Groups with fewer than 30 calibration examples are marked unstable for reporting even if their quantile is finite.

Predictions are clipped to nonnegative months before calibration. Intervals are also intersected with the known nonnegative outcome range. Under exchangeability, global calibration supports marginal coverage; sex-conditioned calibration supports coverage within each recorded sex category. These statements do not guarantee coverage within every bone-age band, for each patient, or after changes in population or imaging conditions. The unknown-patient issue above must accompany any formal interpretation. A nominal 90% level does not mean the observed test percentage must equal exactly 90%.

## Outcomes to report

The primary endpoint is the **maximum across recorded-sex categories of the absolute difference between empirical test coverage and the nominal coverage target**. At the default target of 90%, if both categories achieve only 50% coverage, the between-category gap is zero but the primary endpoint is 40 percentage points. Smaller values indicate closer agreement with the target in the worst category. The paired primary contrast is sex-conditioned minus global calibration, so a negative difference favors sex-conditioned calibration for this endpoint. The code derives the target as `1 - alpha`, including when a nondefault alpha is used.

Keep the absolute between-sex coverage gap as a secondary descriptive outcome. Interpret both outcomes alongside overall coverage, each category's coverage, and mean interval width. Equal coverage can still be inadequate, and very wide intervals can be unhelpful. This endpoint measures calibration behavior, not a complete definition of fairness.

Also report point-prediction MAE and signed error in months; positive signed error means overestimation. Compare MAE with the training-set overall median and recorded-sex-specific median baselines. Summarize performance by recorded sex, fixed bone-age bands `[0,60)`, `[60,120)`, `[120,180)`, and `180+` months, and their intersections. The age bands refer to **reference bone age**, not chronological age. Counts remain visible, but numerical subgroup results are suppressed when fewer than 30 test examples are present. Thirty is a reporting rule, not proof of sufficient statistical power.

The bootstrap resamples the same test representatives for both methods and baselines. It produces 95% percentile intervals for the primary worst-category coverage deviation and its paired difference, along with MAE, paired MAE differences, and secondary between-category gaps. These intervals quantify test-sample variation conditional on the fitted model and calibration set; they do not include training or calibration uncertainty. Maximum/absolute-deviation bootstrap intervals are descriptive and can behave poorly near zero or where groups tie. Report sparse groups and uncertainty instead of calling one method universally fairer.

## Calibration-size diagnostic

`calibration-sweep` samples 100, 300, and 1,000 examples from the frozen calibration pool without replacement per repeat. Sizes larger than the available pool are explicitly skipped. Each repeat applies both methods to the same frozen test predictions. Output includes subgroup calibration counts and stability flags.

Use `sweep.csv` to plot coverage, width, and the primary worst-category coverage deviation against calibration size, showing the spread across repeats. Repeats overlap, so they are not independent trials and should not be used as a sample of 20 independent experiments for a significance test. This sweep describes calibration sensitivity; it cannot establish generalization to another hospital.

## Optional prespecified image stress test

After fixing the model and calibration artifact, `predict --shift blur` applies Gaussian blur with radius 1.0 at the model input size; `--shift downsample` reduces each image to one-quarter width and height and resizes it back. Evaluate these new prediction files using the **original** calibration artifact. Use the same cases as the unmodified test set. Do not retune on these results.

These are controlled synthetic image changes. They are not validated simulations of particular scanners, low radiation dose, or clinical acquisition artifacts. Nominal conformal coverage is not promised under the shift. This extension is exploratory and should be separate from the main claim.

## Files produced

| Stage | Outputs |
| --- | --- |
| Prepare | Frozen `manifest.csv`, `audit.json`, `excluded_records.csv`, `split_counts.csv` |
| Train | Validation-selected `best.pt`, `history.csv`, `run_metadata.json` |
| Predict | Prediction CSV with model and manifest hashes, baseline predictions, and shift label |
| Calibrate | Calibration JSON with global/sex radii, counts, and analysis-unit IDs |
| Evaluate | `metrics.json`, `subgroups.csv`, `interval_predictions.csv` |
| Plot | `predicted_vs_reference.png`, `coverage_by_sex.png` |
| Sweep | `sweep.csv`, `sweep_protocol.json` |

Model/manifest provenance must match between calibration and evaluation. Overlap of calibration and test IDs or analysis groups is rejected. Existing primary artifacts are protected from accidental overwrite. The code cannot stop a researcher from repeatedly inspecting the test set and changing their study; preserving the frozen protocol remains part of the research method.

## Practical limitations and next steps

This is a research analysis, not a diagnostic tool or a way to determine a child's health. Bone-age labels are expert estimates with uncertainty; the data do not establish an underlying growth disorder. Missing chronology, demographics, and institution metadata limit the questions this dataset can answer. A mentor should review the cohort definition, patient-mapping uncertainty, research requirements, and claims before a competition or manuscript submission.

First run the synthetic tests. Then obtain and audit the data, run a short train/validation pilot, finalize hyperparameters using validation only, and freeze the final protocol before test prediction. Real measurements, uncertainty intervals, figures, and a discussion of unsuccessful results belong in the completed research report. Do not fill those sections with the synthetic test numbers.

## Sources

- RSNA. [Pediatric Bone Age Challenge and official data access](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017).
- Angelopoulos AN, Bates S. [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511). 2021, revised 2022. Explains finite-sample calibration and its assumptions.
- PyTorch. [ResNet18 model and ImageNet weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- PyTorch. [Installation selector](https://pytorch.org/get-started/locally/).

Access checked November 28, 2026. Data licenses, downloads, and software versions should be checked again when running the study.
