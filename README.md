# Identical Retrieval Rankings Can Hide Opposite Label Transfer

Two normalized dual encoders can give the same retrieval rankings on fixed galleries and choose different labels in a downstream task. This repository constructs paired edits, tests them on captions and visual EEG, and measures which additional scores resolve downstream decisions.

## Quick start

Start each full run in a fresh checkout. The reference environment uses Python 3.13.5 on 64-bit Windows. Full feature extraction, the projection-layer check and the contrastive networks require an NVIDIA GPU. The reference wheels use CUDA 12.8. The CPU smoke test needs no datasets, model weights, browser or GPU.

~~~sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate in a POSIX shell.
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -B smoke_test.py --deps
python -B smoke_test.py --cuda
python -B run.py all --dry-run
~~~

For a CPU check, install the matching CPU wheels and skip the CUDA command. The smoke test reconstructs the splits, checks ridge, RBF, ESZSL and ConSE-style scoring, and tests synthetic ranks and reversals. `--deps` checks pinned versions and imports. `--cuda` fits a tiny MLP. The pipeline uses two BLAS threads and stage-specific PyTorch settings. Keep Python assertions enabled.

## Inputs

Budget about 28.63 GB for the 382 source files, plus space for the environment, temporary downloads, fitted matrices, features and predictions. Acquire data under the respective providers' terms. No source data, photo assets or pretrained weights are distributed here.

~~~sh
python -B download_data.py all --list
python -B download_data.py all
python -B download_data.py all --verify
~~~

The default root is `data/`. For external storage, set `DATA_ROOT` or pass the same `--data-root` to `download_data.py` and `run.py`. Select individual groups by name, e.g. `python -B download_data.py things alljoined orha`. Existing files are checked and never replaced by the downloader. If a host is inaccessible, use the source URLs from `--list`, place the specified files at the listed paths and rerun `--verify`. The downloader accepts a compatible `HF_ENDPOINT`. All model loads during experiments use local files.

| Group | Directory or file under the data root | Required input |
|---|---|---|
| `things` | `THINGS-EEG2_NEMAR_v1.1.1/` | [NEMAR nm000232](https://nemar.org/dataset/nm000232), session 01 test BDF and events for subjects 01–10, plus `stimuli/test_images.zip` |
| `alljoined` | `Alljoined_NEMAR_v1.0.2/` | [NEMAR nm000134](https://nemar.org/dataset/nm000134), subjects 01–10, sessions 01–02, runs 01–04, EDF and events |
| `orha` | `ORHA_ds005363/`, `ORHA_Stimuli_OSF/stimuli.zip` | [OpenNeuro ds005363 v1.0.0](https://openneuro.org/datasets/ds005363/versions/1.0.0), BrainVision triplets and events for all 43 recordings, [stimulus archive](https://osf.io/download/3mwje/) |
| `coco` | `CrossModalAudit/COCO2017/` | [COCO 2017](https://cocodataset.org/#download), `val2017.zip` and `captions_val2017.json`. The downloader extracts the JSON from `annotations_trainval2017.zip`. |
| `flickr` | `CrossModalAudit/Flickr30k/` | [Flickr30k snapshot](https://huggingface.co/datasets/lmms-lab-encoder/flickr30k/tree/765d117f3eec816f2bfdc2d73ebb50a6f77b86a4/data), all nine test Parquet shards in filename order |
| `sts` | `CrossModalAudit/stsbenchmark.tsv.gz` | [STS Benchmark](https://sbert.net/datasets/stsbenchmark.tsv.gz), original compressed file |
| `models` | `CrossModalAudit/models/clip_b32/`, `CrossModalAudit/models/clip_b16/` | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) and [ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/tree/57c216476eefef5ab752ec549e440a49ae4ae5f3), model, tokenizer and processor files |

Keep the BIDS hierarchy. Leave the image ZIP files compressed. `checksums.json` pins the input bytes by SHA-256 and stores the public Alljoined MD5 entries for stimulus IDs 16540–16739. The projection-layer check compares these entries with the 200 ordered THINGS images. Before writing the split lock, `prepare` checks the partitions, THINGS label order and ORHA prompts against `split_hashes.json`.

## Running the experiments

Configure the fonts and browser under **Figures**. From the repository root, `python -B run.py all` checks for missing inputs, the browser and any specified font files before starting. Use `--verify` above for byte-level checks. To run in stages, use

~~~sh
python -B run.py prepare pilot eeg checks
python -B run.py captions probes starts
python -B run.py matched decisions
python -B run.py tables
python -B check_results.py
python -B run.py figures
python -B check_results.py --figures
~~~

Each stage reads prior outputs in the same checkout. `--dry-run` checks script paths and lists commands without accessing data. Resume at a stage boundary. The split lock and matched geometry are write-once. For a new fit, use a fresh checkout with the same data root.

| Directory | Stages and outputs |
|---|---|
| `discovery/src/` | `prepare` validates EEG inputs, assigns items and saves the split lock. `pilot` encodes galleries and fits exploratory edits. `eeg` fits the held-out projections before evaluation. `checks` runs language, geometry and implementation tests. See `discovery/results/`. |
| `benchmarks/src/` | `captions` prepares the two corpora and fits full and training-only targets. `probes` evaluates multiple solutions, path positions, matched calibration strengths and finite probes. `starts` constructs the initial matched pairs and validates spectral and primal calculations. See `benchmarks/results/`. |
| `matched/` | `matched` fits both offsets, audits geometry, scores the fixed readouts and checks the small and zero slopes. Acceptance rules are in `PROTOCOL.md` and `SENSITIVITY.md`. See `matched/results/`. |
| `decisions/` | `decisions` tests fixed folds, shared and fresh starts, new texts, external images, certificates and noisy detection. CSV and JSON summaries, including `qa.json`, go to `decisions/run/`. |
| `reporting/` | `tables` produces audited LaTeX row files in `artifacts/tables/` and diagnostics in `artifacts/checks/`. `figures` writes PDFs under `artifacts/figures/`. No TeX installation is required. |

### Evaluation

- **EEG.** T and A share stimuli, folds and projections. They have separate recordings. The pilot uses two participants and 80 items per cohort. Confirmation uses eight participants and 120 items each. O uses four pilot participants and 32 items. The event-count check excludes recordings 106 and 205 from the remaining 39, leaving 37 participants and 32 held-out items. The 64 ORHA descriptions are fixed task prompts in `split.py`.
- **Preprocessing.** Average 17 posterior electrodes in 40 ms bins from −200 to 480 ms. Subtract the channel mean per bin and the five-bin baseline per channel. Clip at ±50 µV before averaging repetitions. The primary readout uses eight bins from 80 to 400 ms. Four item folds separate training and candidate labels.
- **Readout.** For each fold, centered ridge weights multiply the train-by-candidate label kernel. A pair is correct when its matched score sum exceeds the swapped sum. Primary EEG ties within 1e-12 receive half credit. Top-1 compares the highest-scoring candidate with the target. The primary contrast averages the bare label and “a picture showing …” within each participant. Compute positive minus reverse in percentage points before rounding.
- **Inference.** Use 9,999 participant resamples at fixed stimuli for the primary intervals. Within-fold stimulus permutations are shared across participants, wordings and edits. Combine the 1,999 random permutations with the observed statistic. Apply Holm across cohorts to the larger of the sign and permutation p-values.
- **Captions.** Preserve annotation order and the original sampling seed. The first 1,200 eligible COCO images supply the initial study. Positions 1,200–2,159 supply ten blocks of 96. Flickr30k uses 960 eligible images. The first caption is the calibration text and the next four provide alternatives. The intervals resample ten blocks. COCO blocks 7 and 10 have redundant text equations. The repair step verifies the full gallery after removing each redundant equation.
- **Controls.** The code retains the original solver schedules, initializations, regularization, preprocessing windows and probe budgets. `seeds.json` lists the reference seeds. Stage-specific constants and derived random streams are in the respective scripts. The neural readout uses 64 hidden units, GELU, 48 AdamW steps and the three fixed initializations. Query counts, dimension sweeps and finite-sample tests are the resource comparisons in the paper.

## Paper index

Run the stages through `decisions`, then `python -B run.py tables`. Each stem below names a file under `artifacts/tables/` with extension `.tex`. Within a row, stems follow the table numbers in order. The reporting scripts assemble the rows from unrounded outputs. `reporting/width/expand.py` adds the appendix breakdowns and cross-checks the summary cells.

| Tables | Row files | Primary computation |
|---|---|---|
| 1–3 | `access`, `visibility`, `wording` | `captions` and `reporting/check_visibility.py` for gallery access, rankings and alternative phrasings |
| 4 | `primary` | `eeg` and `reporting/evidence.py` for paired inference |
| 5, 13 | `fixed_task`, `task_rank` | `decisions/fixed_folds.py` for direction, fold and centering controls |
| 6, 19 | `solutions`, `variation` | `benchmarks/src/branches.py` for metrics with a common target |
| 7, 21–22 | `paired_transfer`, `paired_metrics`, `paired_offsets` | `matched/fit.py`, `review.py` and `check_primal.py` for equal-distance edits |
| 8, 20 | `trajectory`, `positions` | `benchmarks/src/curve.py` for ridge, MLP and path evaluations |
| 9, 25–29 | `detection`, `budget`, `blind`, `precision`, `probe_path`, `query_cost` | `benchmarks/src/probes.py` and `reporting/probe_cost.py` for query designs, score precision and sensitivity |
| 10 | `preserved` | `decisions/design_probes.py` and `probe_cases.py` for the five fixed designs |
| 11, 30–31 | `coverage`, `direct_bound`, `interval_control` | `decisions/certify.py` and `direct.py` for bounded error, synthetic dimensions and anchor controls |
| 12, 32 | `probe_risk`, `sample_risk` | `decisions/detection.py` and `stress.py` for miss rates and finite-sample risk |
| 14 | `limits` | `discovery/src/boundary.py` and `probe.py` for reversal bounds and gallery diagnostics |
| 15 | `prompts` | `discovery/src/confirm.py` for per-phrasing performance |
| 16–18 | `captions`, `byblock`, `proportion` | `benchmarks/src/captions.py`, `levels.py` and `controls_more.py` for distractors, block variation and matched spectral fractions |
| 23–24 | `start_effects`, `start_inference` | `decisions/shared_geometry.py`, `shared_transfer.py` and `fresh_starts.py` for paired contrasts across starts |
| 33–35 | `sensitivity`, `net`, `terms` | `discovery/src/controls.py`, `neural.py` and `decompose.py` for readout controls, network seeds and the gap decomposition |

`check_results.py` compares whitespace-normalized rows with `table_hashes.json`. For mismatches, inspect the unrounded results, library versions and solver diagnostics. `--figures` checks PDF dimensions, labels and image assets. It also compares cohort values in Figures 1 and 2 with Tables 4, 10 and 11.

### Figures

Run `python -B run.py figures` after the tables. All three figures use Times New Roman. Figure 1 also requires the source BDF recordings, the THINGS image archive and a Chromium-based browser. Set `FIGURE_BROWSER` to the browser executable if it is absent from PATH. Set `FIGURE_FONT_DIR` to the directory containing `times.ttf`, `timesbd.ttf`, `timesi.ttf` and `timesbi.ttf`. Install the same family for the browser. Figures 2 and 3 load these fonts from `FIGURE_FONT_DIR` or the system font registry. The reference rendering also uses Cambria Math.

| Figure | PDF | Generator |
|---|---|---|
| 1 | `framework.pdf` | `reporting/framework/extract.py` computes the four-label example, waveform and cohort summaries. `photos.py` resolves the original images. `render.py` assembles the vector figure. |
| 2 | `subjects.pdf` | `reporting/plot_subjects.py` plots the audited participant-level readouts. |
| 3 | `path.pdf` | `reporting/plot_path.py` combines the reversal path with mixture-probe outcomes. |

### Additional checks in the text

- `checks` runs the pilot COCO comparison, STS full and sparse constraints, prompt ensembling, synthetic rank and cone tests, orthogonal alignment, FP32 projection-layer evaluation, and the independent EEG calculation. See `discovery/results/` and `artifacts/checks/` for the event and language checks after tabulation.
- `starts` runs `verify_geometry.py` for caption duplicates, leave-two-blocks-out gaps, primal ridge and spectral verification. `matched/extra_check.py` evaluates the small and zero slopes.
- `decisions/fresh.py` and `external.py` construct new text and image inputs. `audit.py` compares the independent calculations, ranks, decision certificates and Gaussian pass probabilities.

## Sources and reuse

The methods follow [CLIP](https://proceedings.mlr.press/v139/radford21a.html), [ESZSL](https://proceedings.mlr.press/v37/romera-paredes15.html) and [ConSE](https://arxiv.org/abs/1312.5650). Cite the applicable [THINGS](https://doi.org/10.1371/journal.pone.0223792), [THINGS-EEG2](https://doi.org/10.1016/j.neuroimage.2022.119754), [Alljoined](https://nemar.org/dataset/nm000134), [ORHA](https://doi.org/10.1016/j.cub.2025.03.062), [COCO Captions](https://arxiv.org/abs/1504.00325), [Flickr30k](https://aclanthology.org/Q14-1006/) and [STS Benchmark](https://aclanthology.org/S17-2001/) sources. Third-party software, models, datasets, fonts and images retain their respective licenses. The generated figures contain source material. Keep data, derived features, participant outputs, model weights and generated figures outside version control. `README.pdf` is the offline version of this guide.
