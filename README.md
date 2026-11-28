# Bone Age Reliability

**How reliable is an age prediction when its uncertainty is part of the answer?**

[Explore the interactive website](https://jack118672.github.io/bone-age-reliability/) · [Read the protocol](RESEARCH_PROTOCOL.md) · [Open the notebook](Run_Bone_Age.ipynb)

[![Research checks](https://github.com/Jack118672/bone-age-reliability/actions/workflows/checks.yml/badge.svg)](https://github.com/Jack118672/bone-age-reliability/actions/workflows/checks.yml)

A reproducible research project about split conformal prediction for pediatric bone-age regression. It compares pooled calibration with calibration within the dataset's recorded sex categories, using the same frozen point predictions. A prespecified sample-size study examines what happens when calibration data are scarce.

**Current status:** research software, protocol, and an interactive synthetic demonstration. No RSNA patient-data experiment, trained checkpoint, or clinical performance result is included. The website's generated examples explain the method; they are not medical predictions.

## Explore the project

| Resource | What it contains |
| --- | --- |
| [Website and interactive lab](https://jack118672.github.io/bone-age-reliability/) | Adjustable synthetic calibration experiment, interval displays, subgroup metrics, and explanations |
| [Research protocol](RESEARCH_PROTOCOL.md) | Cohort definition, leakage checks, model recipe, primary endpoint, assumptions, and analysis commands |
| [Run_Bone_Age.ipynb](Run_Bone_Age.ipynb) | A guided prepare → train → calibrate → evaluate workflow with editable dataset paths |
| [Validation record](VALIDATION.md) | What has been checked and what still requires real data |
| [Source tests](test_project.py) | Statistical, split-integrity, provenance, and input-validation checks |

## The experiment

The point model is an ImageNet-initialized ResNet18 with a recorded-sex embedding; an image-only ablation is available. Both interval methods use the same selected checkpoint and the same held-out predictions. Training, validation, calibration, and test each have a separate job.

**Primary endpoint:** the largest absolute difference between nominal coverage and empirical coverage across the recorded sex groups. The paired contrast is groupwise minus pooled deviation; a negative value favors groupwise calibration for that endpoint. Between-group coverage difference is secondary because two groups can have equally inadequate coverage.

Report coverage together with interval width, sample counts, MAE, and signed error. The sample-size analysis uses 100, 300, and 1,000 calibration examples when available, with 20 fixed draws per size. Repeated draws reuse the test cohort and are not independent new experiments.

For `n` calibration residuals and miscoverage `alpha`, the radius is residual order statistic `ceil((n + 1) * (1 - alpha))`. If that rank exceeds `n`, the interval is infinite. The code preserves this edge case instead of silently replacing it with a finite quantile.

## Quick start: software checks

Use Python 3.11 or newer. A GPU and medical dataset are not required for the numerical checks or website.

```bash
git clone https://github.com/Jack118672/bone-age-reliability.git
cd bone-age-reliability
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
python -m unittest -v test_project.py
```

One test in that suite explicitly skips if PyTorch is absent. To check neural execution, install a compatible CPU or GPU PyTorch/torchvision pair using the [official installer](https://pytorch.org/get-started/locally/), then run:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_neural_smoke.py
```

The CPU smoke tests use random initialization and synthetic inputs. They do not train the research model or download ImageNet weights. GitHub Actions runs these separately from the fast statistical checks.

## Run with authorized research data

Obtain the labeled training release through [RSNA's official challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017). Keep it outside this public repository. Read the full protocol before final test evaluation.

```bash
python research.py prepare --csv /path/to/labels.csv --images /path/to/images --out prepared
python research.py train --manifest prepared/manifest.csv --out runs/sex_17 --seed 17
python research.py predict --manifest prepared/manifest.csv --checkpoint runs/sex_17/best.pt --split cal --out predictions/cal.csv
python research.py calibrate --predictions predictions/cal.csv --out predictions/calibration.json
python research.py predict --manifest prepared/manifest.csv --checkpoint runs/sex_17/best.pt --split test --out predictions/test.csv
python research.py evaluate --predictions predictions/test.csv --calibration predictions/calibration.json --out results/main
python plot_results.py --results results/main
```

Use seeds **17, 29, and 43** for the prespecified final runs, preserving the same manifest and using separate output paths. The notebook includes this loop and the calibration-size analysis. A short train/validation pilot should precede final runs.

## Website development

The website is plain HTML, CSS, and JavaScript. It has no build step, external font dependency, analytics, account system, or server-side patient-data processing.

```bash
python -m http.server 8000 --directory docs
# Open http://localhost:8000
node --test docs/tests/*.test.mjs
python scripts/check_site.py
```

GitHub Pages publishes `main` → `/docs`. All assets use project-relative paths. The browser demo runs locally in the visitor's browser and uses constructed data only.

## Repository map

| Path | Purpose |
| --- | --- |
| `core.py` | Data preparation, conformal statistics, subgroup metrics, bootstrap analysis |
| `research.py` | Prepare, train, predict, calibrate, evaluate, and calibration-sweep CLI |
| `plot_results.py` | Figures from actual saved evaluation outputs |
| `test_project.py` | Numerical and integrity tests |
| `test_neural_smoke.py` | Download-free neural execution checks |
| `docs/` | Static website and synthetic interactive lab |
| `.github/workflows/checks.yml` | Automated research and website checks |

## Interpretation and limitations

The standard RSNA annotation file does not establish patient identities. Without an independently verified mapping, report **deduplicated image splits**, not proven patient-separated splits. Exact duplicate removal cannot identify every repeated patient. The recorded binary sex field does not represent gender identity or every demographic group.

Conformal guarantees require exchangeability. Pooled calibration supports marginal coverage; groupwise calibration can support coverage within the prespecified recorded groups under corresponding assumptions. Neither guarantees an individual outcome, every age subgroup, or performance at another hospital. This endpoint is a calibration diagnostic, not a complete definition of fairness.

This is educational research software, not a diagnostic service. The project does not establish disease, growth disorders, or treatment decisions. A complete study needs actual cohort auditing, real-data pilots, frozen final runs, and a clearly qualified research report.

## Sources and attribution

- [RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017)
- [Halabi et al., The RSNA Pediatric Bone Age Machine Learning Challenge](https://pmc.ncbi.nlm.nih.gov/articles/PMC6358027/)
- [Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511)
- [Torchvision ResNet18 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

Conformal prediction and bone-age AI are established methods. This project is a controlled evaluation, not a claim to invent them. Source code and original website content are under the [MIT license](LICENSE); dataset and third-party software terms remain separate. See [contribution guidance](CONTRIBUTING.md).

Companion project: [CT Context Lab](https://github.com/Jack118672/ct-context-lab).
