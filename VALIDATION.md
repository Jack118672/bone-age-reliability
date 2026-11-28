# Validation record

Verified on 28 November 2026 from completed GitHub Actions jobs and their logs. The [Research checks workflow](https://github.com/Jack118672/bone-age-reliability/actions/workflows/checks.yml) records checks for each published commit.

## Verified published run

The [successful run 46186984060](https://github.com/Jack118672/bone-age-reliability/actions/runs/46186984060) tested commit [`9bd379918e625b6825ba31d94e9e2c2178bd2aad`](https://github.com/Jack118672/bone-age-reliability/commit/9bd379918e625b6825ba31d94e9e2c2178bd2aad). Both jobs completed successfully. These results apply to that commit; later changes require their own passing run.

| Check | Observed result | Evidence |
| --- | --- | --- |
| Original Python numerical suite | 7 passed; 1 optional neural test explicitly skipped | [Numerical and website job](https://github.com/Jack118672/bone-age-reliability/actions/runs/46186984060/job/141109038599) |
| Separate CPU neural smoke suite | 1 test passed, no skips; both model variants exercised; 5.275 seconds | [CPU model and input job](https://github.com/Jack118672/bone-age-reliability/actions/runs/46186984060/job/141109038269) |
| JavaScript demonstration suite | 5 passed, no skips | [Numerical and website job](https://github.com/Jack118672/bone-age-reliability/actions/runs/46186984060/job/141109038599) |
| Python compilation | Passed | Numerical and website job |
| Static site and notebook checks | One HTML page, local assets and anchors, and notebook code-cell syntax passed | Numerical and website job |

The numerical job intentionally installs the lightweight dependencies, so `test_neural_one_batch` in `test_project.py` was skipped there. That skip remains part of the record. Neural execution was verified separately by `test_cpu_optimizer_step_and_checkpoint_roundtrip` in `test_neural_smoke.py`. It ran under `REQUIRE_NEURAL_TESTS=1`, which fails if torch or torchvision is missing.

The CPU smoke test covers both the image-only and image-plus-recorded-sex model variants. Each uses a random-initialized ResNet18 and synthetic 64-pixel tensors. The test checks the output shape, finite loss and gradients, a backward pass and optimizer update, then checkpoint saving and restoration with identical evaluation predictions. The two variants are subcases of one unittest test, not two separately counted tests. No pretrained weights or patient images were downloaded.

## Environment recorded in the CPU job

| Component | Observed version |
| --- | --- |
| Operating system | Ubuntu 26.04.1 LTS |
| Python | CPython 3.11.18 |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| NumPy | 2.4.6 |
| pandas | 3.1.1 |
| Pillow | 12.3.0 |
| scikit-learn | 1.9.1 |
| SciPy | 1.17.1 |
| Matplotlib | 3.11.2 |

These versions come from the setup and `pip freeze` output in the linked CPU job. The shared workflow also installed pydicom 3.0.2, but the bone-age smoke test does not use or validate DICOM decoding. This record describes the tested environment, not every dependency combination permitted by the requirements files.

## Historical authoring record

The unchanged [validation_report.json](validation_report.json) records the initial authoring checks: **7 numerical tests passed and 1 neural test was skipped** because PyTorch and torchvision were unavailable. It also records the original compilation and synthetic command-line checks. Its statement that neural training was not executed refers to that earlier environment. The subsequent GitHub Actions run above adds actual CPU neural execution on synthetic tensors; it does not establish training on the medical dataset.

The notebook remains unexecuted, with syntax-checked code cells and no saved execution outputs. Passing the standalone smoke test does not establish that the notebook has completed its research workflow.

## What these checks do not establish

No real medical dataset has been used to train or evaluate a model for this project. Synthetic fixtures and a CPU optimizer step check software behavior only. They do not measure patient-data accuracy, subgroup coverage, fairness, generalization, or clinical utility. A real-data pilot and the complete frozen research experiment remain necessary.

The CPU test used random initialization and did not download pretrained weights. ImageNet download and pretrained initialization, GPU execution, the full image-augmentation and training loop, decoding and auditing the actual medical dataset, and the complete notebook/CLI study remain unverified by this run. No pretrained checkpoint is bundled. Preserve exact package versions and data-release checksums when those checks are completed in the study environment.
