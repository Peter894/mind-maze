# Mind Maze

**[Open the interactive demo](https://peter894.github.io/mind-maze/)**

A motor-imagery EEG experiment by Eric Peterson for AI 501. A compact EEGNet-style model turns recorded brain signals into four maze commands. Compare **Always move** with **Wait when unsure** on the same real test predictions.

![Mind Maze comparing an accepted command with a skipped command](figures/maze_demo.jpg)

## Try it

Open the demo link and press **Step** or **Play**. Both mazes receive the same trials. Select a participant, switch policy views, or use the example buttons to inspect a correct, wrong or skipped command. Example jumps reset the counters and are labeled as illustrations.

| Imagined movement | Assigned command |
|---|---|
| Left hand | Left |
| Right hand | Right |
| Feet | Up |
| Tongue | Down |

The browser replays **precomputed predictions from actual held-out EEG recordings**. It does not read live signals or run the neural network. The recorded label scores a prediction; it never controls the character. Participants were not solving this maze during data collection, so reaching the exit is not an experimental outcome.

## Measured results

The final test contains 2,368 artifact-free trials from session E of all nine participants in BCI-IV 2a / BNCI 2014-001.

| Measure | Always move | Wait when unsure |
|---|---:|---:|
| Commands accepted | 100.0% | 59.9% |
| Accuracy among accepted | 57.3% | 69.4% |
| Correct commands | 1,356 | 984 |
| Wrong commands | 1,012 | 434 |
| Skipped commands | 0 | 950 |

The model's overall macro F1 is **0.571**. The waiting threshold is **0.45**, selected using validation data only. Waiting avoids 578 wrong commands but also withholds 372 correct ones. Read accuracy and coverage together; rejecting everything would prevent errors while accomplishing nothing.

## Experimental protocol

- Training: session T, task runs 1-4, all nine participants; 1,554 trials after artifact exclusions.
- Validation: session T, task runs 5-6; 774 trials.
- Final test: session E; 2,368 trials.
- Inputs: 22 EEG channels, 4-40 Hz filtering, four-second post-cue epochs, resampled to 125 Hz. Channel normalization is fitted on training data only.
- Model: EEGNet-style convolutional network, 2,420 parameters, seed 42. Lowest validation loss selects epoch 141 of 150.
- Waiting rule: maximize validation accuracy among accepted commands with at least 50% validation coverage; ties prefer greater coverage and then a lower threshold.
- The checkpoint, configuration, normalization, model source and split-manifest hashes were locked before final test inference.

This evaluates later-session decoding for known participants, not generalization to new people. It uses offline zero-phase filtering, complete four-second trials, expert artifact exclusion, one training seed and uncalibrated confidence. It does not demonstrate live BCI control, clinical suitability or realistic navigation-completion time.

## Files

| Location | Contents |
|---|---|
| `docs/` | GitHub Pages game and real prediction replay data |
| `Mind_Maze.ipynb` | Executed notebook with saved results and optional full reproduction |
| `src/` | Data download, preprocessing, model, training, evaluation and verification |
| `results/` | Source hashes, split manifest, checkpoint, predictions, metrics and checks |
| `figures/` | Learning curves, confusion matrix, results and demo screenshots |
| `DEMO_GUIDE.md` | Walkthrough and explanations for presenting the experiment |
| `config.json` | Fixed experiment settings |

The written report and original course materials are submitted separately and are not included in this repository. Raw EEG recordings, credentials and local environments are not bundled.

## Reproduce

Use Python 3.12. The notebook defaults to saved-results mode and needs no download or retraining. Full reproduction downloads about 0.8 GB of official source recordings and replaces experiment outputs; work in a separate clone for a new run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/download_data.py --data-dir work/data --manifest results/data_sources.json
python src/prepare_data.py --data-dir work/data --cache-dir work/processed
python src/verify.py --cache-dir work/processed
python src/train.py --cache-dir work/processed
python src/evaluate.py --cache-dir work/processed
python src/verify.py --cache-dir work/processed --final
```

Training uses deterministic CPU settings with four threads. Exact results can vary with platform or dependency versions. `requirements-lock.txt` records the tested training/notebook environment; `requirements.txt` supplies portable dependency ranges. Colab can run the notebook after cloning and installing dependencies, but a separate Colab execution has not been verified.

Run the maze locally by opening `docs/index.html`, or serve it with:

```bash
python3 -m http.server 8000 --directory docs
```

Then open `http://localhost:8000`. No backend, account or EEG hardware is required. Test the replay engine with Node.js:

```bash
node docs/test_engine.cjs
```

## Verification

The original experiment passed split and normalization audits, independent metric recomputation, and exact reproduction of all test probabilities after reloading the checkpoint. Full JavaScript replay agrees with Python policy totals. The notebook executed from beginning to end in a fresh kernel in saved-results mode. Browser controls and desktop/mobile layouts were checked over localhost. The public copy changes deployment paths from `demo/` to `docs/`; the model and locked experiment artifacts are unchanged.

## Sources and acknowledgments

- [Official BCI-IV 2a description](https://www.bbci.de/competition/iv/desc_2a.pdf)
- [BNCI 2014-001 official release](https://bnci-horizon-2020.eu/database/data-sets), licensed by its provider under CC BY-ND 4.0. Obtain raw recordings from the provider and follow its terms for reuse.
- Lawhern et al., [EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces](https://doi.org/10.1088/1741-2552/aace8c), 2018.
- Course-provided EEGNet starter, which links to [amrzhd/EEGNet](https://github.com/amrzhd/EEGNet). The original course files are not redistributed here.

OpenAI Codex assisted with planning, implementation, execution, verification, figures and documentation. The public dataset supplies the EEG measurements; the results are computed from the trained model, not fabricated or synthetic predictions.
