# Audio-event training: street_sounds and baby_audio

Offline code that trains and evaluates the models behind two SIXENSE tools. The API never imports this folder.
It only loads the PANNs backbone `Cnn14_16k` (`tools/audio_events/weights/`, downloaded) and the street tool's small
trained heads (`tools/street_sounds/weights/*.npz`, committed). Both tools share the one backbone in memory.

The team plan (updated version) sets one primary metric and target per tool:

| Tool | Status | Primary metric and target | Data and protocol | Result |
|---|---|---|---|---|
| street_sounds | trained and fully evaluated | macro-F1 ≥ 0.80, mean over the 10 folds | UrbanSound8K (8,732 clips), official 10-fold CV, never reshuffled; ESC-50 official 5 folds as an extra check (`esc50_benchmark.py`) | 0.840 ± 0.035 |
| baby_audio | pretrained demo: cry vs. not-cry only, nothing trained | F1 ≥ 0.80 on about 50 labelled sample clips | 50 clips fixed before scoring (`baby_demo_spotcheck.py`) | 0.980 |

The baby tool reads the AudioSet tagger's "Baby cry, infant cry" output as is. Donate-a-Cry is used only for
sample clips. The trained baby models below (cry detector and cry reason) are a supplementary experiment that
the API does not serve:

| Experiment | Task | Data | Protocol |
|---|---|---|---|
| baby_det | cry / adult speech / other sound | Donate-a-Cry, LibriSpeech dev-clean, ESC-50, UrbanSound8K | 5 folds grouped by app ID / speaker / source recording |
| baby_reason(3) | possible cry reason (5 or merged 3) | Donate-a-Cry (457 clips) | 5 folds grouped by app ID, scored per clip |

The 40 ESC-50 `crying_baby` clips are never trained on. They are a cross-source test for the cry detector.

## Model ladder (same windows, folds and metrics for every level)

| Level | Model | Script |
|---|---|---|
| 0 | PANNs AudioSet tagger, zero-shot (labels mapped to our classes) | `zeroshot.py` |
| 1 | 40 MFCC + delta + delta-delta, mean and std (240 values), then SVM-RBF and random forest | `features.py`, `train_classical.py` |
| 2 | Small CNN (4 conv blocks, about 1.2 M parameters) on 64-band log-mel, from scratch | `train_nets.py --model cnn` |
| 3a | Frozen PANNs CNN14 embedding (2048 values), then a linear or MLP head | `extract_embeddings.py`, `train_heads.py` |
| 3b | PANNs CNN14 fine-tuned end to end | `train_nets.py --model panns` |

The supplementary baby experiment runs entirely at 8 kHz with `Cnn14_8k`. Donate-a-Cry is 8 kHz phone audio, so
a full-band model trained on it could learn "muffled audio means baby" instead of the cry itself. The served demo
is not trained, so it uses `Cnn14_16k` like the street tool. On the calibration pool the two networks scored
the same F1 (0.981).

## Leakage rules

- **Folds group related audio.** Every split keeps all audio from one UrbanSound8K recording, app installation,
  LibriSpeech speaker or ESC-50 source recording on one side. UrbanSound8K keeps its official folds.
- **Settings are chosen without the test fold.** For test fold *k*, hyper-parameters and the cry threshold are
  picked on fold *k+1* using a model trained on the other folds. The model is then refit on every fold except *k*.
- **Augmentation is for training only.** Training folds also see 2 augmented views of each window (time stretch,
  pitch shift, gain, background noise, random placement of short clips). Test folds only see the original window.
- **Noise robustness uses fixed inputs.** Each test window is mixed with an ambient ESC-50 recording at 20, 10
  and 0 dB SNR, and the mix is identical for every level.

## Reproduce (Windows, Python 3.12, about 25 GB of disk)

Run from the repo root with the venv's Python. `-I` keeps downloaded files out of the import path.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r backend\requirements.txt -r backend\tools\audio_events\training\requirements-train.txt

$src = "backend\tools\audio_events\training\src"
.venv\Scripts\python -I $src\download_data.py --data-root ..\data   # datasets + PANNs checkpoints (~7.4 GB)
.venv\Scripts\python -I $src\investigate.py                         # CP1 data report
.venv\Scripts\python -I $src\data_prepare.py                        # decode once through the API loader (16 / 8 kHz)
.venv\Scripts\python -I $src\make_tasks.py                          # 4-s windows, folds, augmented views
.venv\Scripts\python -I $src\extract_embeddings.py                  # PANNs embeddings + AudioSet scores (GPU)
.venv\Scripts\python -I $src\features.py                            # MFCC statistics
.venv\Scripts\python -I $src\zeroshot.py                            # level 0
.venv\Scripts\python -I $src\train_classical.py                     # level 1
.venv\Scripts\python -I $src\train_heads.py --export                # level 3a (+ export the served heads)
.venv\Scripts\python -I $src\train_gate.py --export                 # street gate: "is this a street sound at all?"
.venv\Scripts\python -I $src\train_nets.py --model cnn --tasks street baby_det baby_reason baby_reason3   # level 2
.venv\Scripts\python -I $src\train_nets.py --model panns --tasks street                                   # level 3b
.venv\Scripts\python -I $src\evaluate.py                            # metrics, confusion matrices, comparison
.venv\Scripts\python -I $src\esc50_benchmark.py                     # street method on ESC-50, official 5 folds (extra check)
.venv\Scripts\python -I $src\baby_demo_spotcheck.py --calibrate     # baby demo: pick the cry threshold on the calibration pool
.venv\Scripts\python -I $src\baby_demo_spotcheck.py                 # baby demo: F1 on the 50 sample clips
.venv\Scripts\python -I $src\check_deployed.py                      # served models end to end: latency, cross-dataset
.venv\Scripts\python -I $src\make_demo_clips.py --out ..\demo_clips  # WAVs for trying the dashboard
```

Measured times on the RTX 3500 Ada laptop:

| Step | Time |
|---|---|
| Caching and windows | about 5 min |
| Embeddings | about 5 min |
| Level 1 (CPU) | about 15 min |
| Level 3a and the gate | about 20 min |
| Level 2 | about 3.5 h: street 1.8 h, cry detector 1 h, each reason task 25 min. Feeding batches is CPU-bound, so the GPU sits at about 45%. |
| Level 3b | 2.3 h for 10 folds plus the final model, while sharing the GPU with level 2 |

`check_deployed.py` times the served tools on the CPU and the GPU, so run it while nothing else uses the GPU.

### Why the street tool has a gate

A 10-class model always picks one of its 10 classes. Thresholding its top probability rejected only 8% of
unrelated audio (out of fold), and plain noise came out as "Car Horn" or "Gun Shot", which are false safety
alerts. The gate is a separate binary head on the same embedding, trained with ESC-50 non-street sounds,
speech, baby cries and synthetic noise as negatives. It uses the same grouped 10 folds, so the 10-class
UrbanSound8K benchmark is unchanged. The served class scores are P(street) × P(class | street).

### Loudness rules come from the data

The quietest labelled UrbanSound8K window is -75 dBFS (a distant siren), so the street "silence" rule only
fires below -80 dBFS. Labelled cries go down to -67 dBFS, and only 0.17% of cry windows are below -60 dBFS,
so the baby "quiet" rule is -60 dBFS. Below that, the detector was shown to fire on hiss.

### Which models are served, and why

The rule was fixed before training: the highest mean macro-F1 wins, and a tie goes to the faster, smaller model.

- **Street:** frozen `Cnn14_16k` + linear head + gate. Fine-tuning (3b) scored 0.849 against 0.840, but won only 6
  of 10 folds (paired sign-flip p = 0.29), so it is a tie. Serving it would add a 324 MB file and a second
  network pass, because the gate and alarm tags need the frozen network. Fine-tuning is clearly more robust to
  noise, though (+0.05 macro-F1 at 10 dB SNR, +0.08 at 0 dB), so it is the next upgrade.
- **Baby (pretrained demo, as the team plan asks):** the AudioSet tagger's "Baby cry, infant cry" output of
  `Cnn14_16k`, used as is, on 4-s windows every 1 s, median-smoothed over 3 windows. The only fitted number is the
  cry threshold.

### Baby demo spot-check

`baby_demo_spotcheck.py` follows the plan's "about 50 labelled sample clips":

1. **The sample is fixed first.** 50 clips are drawn with seed 0 before any score is seen: 13 ESC-50
   `crying_baby`, 12 Donate-a-Cry, 20 ESC-50 non-cry sounds (one each from 20 hard classes such as laughing,
   coughing, cat and door creaks) and 5 LibriSpeech speakers.
2. **The threshold is picked on separate clips.** The calibration pool has 226 clips, none from the same ESC-50
   recording, Donate-a-Cry app installation or LibriSpeech speaker as the sample. The threshold is the middle
   (geometric mean) of the range that stays within 0.01 of the best F1, rounded to 2 digits: 0.0041.
3. **The sample is scored once** through the served predictor: F1 0.980 (precision 1.00, recall 0.96), one missed
   Donate-a-Cry clip. Target ≥ 0.80 met.

The tagger's raw cry probabilities are small (median 0.0002 on non-cry clips, 0.4–0.6 on cries), so the
dashboard shows `cry_score = sigmoid(logit(p) − logit(threshold))`. It keeps the ranking and the decision, and puts
the threshold at 50%. The raw probability is kept in `details.audioset_cry_probability`.

Full results: `reports/report_section.md` and `reports/comparison.csv`.

Data lives outside the repo (`<project>/data`, or set `SIXENSE_DATA`). Only `reports/` (metrics JSON, figures
and `comparison.csv`) and the small heads are committed.

## Serving

```powershell
cd backend
..\.venv\Scripts\python -m tools.audio_events.download_weights   # Cnn14_16k from Zenodo (~340 MB), MD5-checked
..\.venv\Scripts\python -m pytest tools\audio_events\tests -q
..\.venv\Scripts\python -m uvicorn main:app --port 8000
```

The PANNs network runs on the GPU whenever torch sees one, and falls back to the CPU otherwise.
Set `SIXENSE_DEVICE=cpu` to force the CPU.

## Credits and licenses

- **UrbanSound8K:** Salamon et al., 2014. CC BY-NC 4.0.
- **ESC-50:** Piczak, 2015. CC BY-NC 3.0.
- **Donate-a-Cry corpus:** ODbL / DbCL.
- **LibriSpeech:** Panayotov et al., 2015. CC BY 4.0.
- **PANNs:** Kong et al., 2020. Code MIT; weights CC BY 4.0, Zenodo 3987831.
