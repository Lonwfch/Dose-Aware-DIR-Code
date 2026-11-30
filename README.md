# Dose-Aware DIR

Code accompanying our study of dose-aware deformable image registration. We start with a RayStation registration and optimize a residual mapping to improve agreement with the original dose distribution. The target anatomy and organ contours stay fixed during this second stage.

The implementation includes stationary velocity fields (SVF), direct displacement fields, differentiable DVH losses, regularization, and dose and mapping evaluation.

## Method

The final pull mapping is composed in physical coordinates:

```text
phi_final(x) = phi_RS(delta_phi(x))
```

Only the selected Course 1 dose is transported; Course 2 treatment dose is not used. Reference and mapped DVHs share the same physical dose samples within each fit. Absolute DVHs measure volume in cc, while relative DVHs measure the fraction of an organ. The configuration for each experiment specifies which objective is used.

Spatial analysis adapts the organ-relative subregion method of **Kaichen Yu, Cecilia F. P. M. de Sousa, Rachel B. Ger and Todd R. McNutt**: [*Deformable Dose Accumulation Evaluation with Spatial Corrective Guidance Using Subregion Analysis*](https://studio.m-anage.com/aapm/2026am/meetingapp.cgi/Paper/25335). Poster abstract, 2026 Joint AAPM/COMP Annual Meeting and Exhibition. The implementation here is an adaptation of that prior group work.

## Setup

```bash
cd Dose-Aware-DIR-Code
python -m venv .venv
# Activate .venv in your shell, then:
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The three small tests cover physical coordinates, cumulative DVH values, and transform composition. They use synthetic arrays and need no patient data.

The research environment used Python 3.10, PyTorch 2.11, NumPy 2.2 and SciPy 1.15 on Windows. GPU runs need a CUDA-compatible PyTorch installation. The complete workflow has not been qualified on a fresh machine or another operating system.

## Running a case

Inputs are the two CTs and contour sets, the selected Course 1 dose, and the RayStation registration. Stage 1 prepares these as images, masks and geometry with a manifest. An existing Stage 1 manifest can be reused with its referenced files.

For Stage 1 preparation options, run `python -m src.stage1.dicom.artifact_qa --help`. Preparation also requires the case's organ-name mapping and spatial-compatibility YAML records.

The `stage2` command runs the direct-SVF workflow. This PowerShell example uses variables for the case, Stage 1 manifest, fixed contours and experiment configuration:

```powershell
New-Item -ItemType Directory -Force ./runtime | Out-Null
python -m src.cli stage2 `
  --case-id $case --stage1-manifest $stage1 --fixed-rtstruct $targetContours `
  --data-root ./data --results-root ./runtime/results --cache-root ./runtime/cache `
  --writer-runtime-root ./runtime --run-id $run `
  --stage2-config $config --mode A2 --device cuda `
  --fixed-cohort --scheduler-mode fixed --optimization-reason $reason `
  --organ Heart=1 --organ Lung_L=1 --organ Lung_R=1 `
  --organ SpinalCanal=1 --organ esophagus=1
```

This example uses the factor-4/factor-2 schedule; `$reason` records why factor 1 is omitted. Choose the configuration, organs and schedule for the intended experiment. On Windows, input and output paths must be on the same volume as the checkout. Run `python -m src.cli stage2 --help` for the other options.

The direct-displacement implementation is included, but the reported displacement experiments also used separate execution drivers and per-run plans. Those are retained with the experiment records; the SVF command above does not launch them.

## Code layout

| Location | Contents |
| --- | --- |
| [src/cli.py](src/cli.py) | Command-line entry points |
| [src/stage1](src/stage1/) | Input preparation, geometry and RayStation mapping |
| [src/confidence/anatomical_confidence.py](src/confidence/anatomical_confidence.py) | Frozen weights from image features, local correlation and sampling coverage; [memory_bounded.py](src/confidence/memory_bounded.py) prepares these for large images |
| [src/stage2/direct_svf.py](src/stage2/direct_svf.py) | Historical stationary-velocity residual representation |
| [src/stage2/displacement_optimizer.py](src/stage2/displacement_optimizer.py) | Displacement optimization components |
| [src/stage2/composition.py](src/stage2/composition.py) | Residual and baseline composition in physical coordinates |
| [src/losses/dose/soft_dvh.py](src/losses/dose/soft_dvh.py) | Differentiable DVH calculations; neighboring modules contain experiment-specific volume and sampling definitions |
| [src/losses/baseline_keep.py](src/losses/baseline_keep.py) | Confidence-weighted displacement penalty; [regularization.py](src/losses/regularization.py) contains smoothness and residual-Jacobian penalties |
| [src/evaluation](src/evaluation/) | DVH and spatial analysis routines; [hard_dvh.py](src/evaluation/hard_dvh.py) is a legacy fraction-DVH helper with caller-supplied dose samples and no dose-availability input |
| [configs](configs/) | Scientific configuration examples and retained experiment configurations |
| [tests](tests/) | Three synthetic checks |

Historical case-bound native support, smooth dose extension, bounded-confidence orchestration and displacement recovery authorizations require controlled bindings. Those routes are unavailable in this release. The generic numerical components remain available.

## Reported results

The essay uses the following experiments and analyses. Patient labels follow the essay, and the groups reuse patients and baseline fields. Configurations described as archived are available with the corresponding records through the study team.

| Essay experiment or analysis | Comparison | Configuration records |
| --- | --- | --- |
| Forward displacement cohort | 18 patients; fixed 52-position optimization grid, 0–51 Gy; full-range evaluation at 0.1 Gy | Dose weight 5, CT weight 0; [shared Stage 2 settings](configs/stage2/experiments/A2_dosew5_anatomy_fov.yaml) plus archived native displacement configurations and execution plans |
| Patient-specific dose sampling | 18 additional fits with 52 samples across each patient's pre-fit dose bound; range and spacing vary | Other coefficients and inputs matched to the cohort; archived per-patient dose axes and native configurations |
| Dose-weight comparison | Weight 5 versus 10 in three patients; weight 2.5 also evaluated in P002 | Weight-5 cohort fields reused; archived configurations for the four additional fits |
| Canal absolute/relative objective | Matched weight-5 fits in P006, scored in both cc and percentage points | Archived ABS and REL configurations; these fields are separate from the cohort field |
| Historical SVF cohort | 15 patients; historical fraction-MAE scoring | Dose weight 5, CT weight 1; [single-plan settings](configs/recorded/svf_plan1.yaml), [two-plan settings](configs/recorded/svf_plan_sum.yaml), and [Jacobian policy](configs/recorded/jacobian_policy.yaml); individual dose selections and other run settings are archived |
| Six-organ SVF pilot | Weights 1, 2 and 5 in one case outside the cohort | Archived pilot configurations |
| Earlier fitted-loss example | P013 loss components and DVH errors | Archived configuration for that earlier displacement field |
| Spatial dose analyses | Canal profiles, field edges and vertebral context; P011 dose changes; P018 subregional comparison | Archived masks, regions, saved fields and evaluation settings |
| Fixed-field corrected-contour analysis | P018 contour sensitivity without reoptimization | Archived evaluation contours; separate from the later corrected-contour fitted field |
| Return comparisons | Distinct return procedures on C1 in P001 and P018; P018's two-course accumulation pilot is a separate example | Archived forward/return fields, native configurations, dose selections and evaluation definitions |

The shared Stage 2 YAML is one input to the recorded displacement drivers, not their complete configuration: it sets CT weight to 1, while the archived native forward configuration sets it to 0. Other YAMLs under `configs/` provide software defaults or examples. Use the recorded settings for the particular experiment rather than treating every example as a thesis run.

To reconstruct a reported result:

1. Identify the experiment above, then obtain its patient-specific configuration, source version, execution record and retained outputs from the controlled handover archive.
2. To regenerate a figure or score, use the retained field with its original inputs, masks, dose selection and evaluation definition. This does not require repeating optimization.
3. To repeat optimization, obtain the corresponding execution driver, configuration and source version. Missing historical commands, source edits or configurations limit exact repetition of some earlier fits; the archived records identify those gaps.

Patient images, contours, dose arrays and deformation fields are held separately and are not included in this repository. Repository access does not grant patient-data access; request the required data and records through the study team. Detailed run identities, file checksums and archive-verification logs are maintained with the private research records.

The essay's full-range whole-organ DVHs use the evaluators retained with those results. The included `evaluate-dual-dvh` command is an older SpinalCanal diagnostic on a 0–51 Gy grid with support-conditioned curves; it is not the essay's full-range scorer. Dose-support and mapping-validity information must be preserved when reconstructing a result.
