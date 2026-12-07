# Street Sound Detection and Baby Audio Monitoring

*Anthony Tabet, Audio Event Detection Engineer (SIXENSE)*

## 1. Purpose

Both tools listen for short acoustic events in everyday recordings, so they share one pipeline.

- **Street Sound Detection** recognises the 10 UrbanSound8K classes: siren, car horn, gun shot, engine idling,
  dog bark, jackhammer, drilling, children playing, street music and air conditioner. Sirens, car horns and
  gun shots raise a safety alert, and the tool shows when in the recording each sound occurs.
- **Baby Audio Monitoring** is a **pretrained demo**. It tells a parent whether a baby is crying (cry vs. not
  cry) using a pretrained audio tagger as is. It is not trained on any data and does not say why a baby cries.

Following the instructor's feedback, the team plan gives each tool one primary metric and target:

| Tool | Status | Primary metric | Target | Result |
|---|---|---|---|---|
| Street | trained and fully evaluated | macro-F1 on UrbanSound8K, mean over its 10 official folds | ≥ 0.80 | **0.840 ± 0.035** (met) |
| Baby | pretrained demo, small spot-check | cry vs. not-cry F1 on 50 labelled sample clips | ≥ 0.80 | **0.980** (met) |

## 2. Data

| Dataset | Role | Size | Notes |
|---|---|---|---|
| UrbanSound8K | street classes: training and the primary metric | 8,732 clips (≤ 4 s), 10 classes, 10 official folds | car horn (429) and gun shot (374) are the small classes |
| ESC-50 | street extra check (5 official folds); baby sample clips; street "unrelated" sounds | 2,000 clips (5 s), 50 classes | the street model never trains on it |
| Donate-a-Cry (cleaned) | baby sample cries (nothing is trained on it) | 457 clips (≈ 7 s), 5 reasons, 221 app installations | 8 kHz phone audio; 84% "hungry" |
| LibriSpeech dev-clean | baby sample clips of adult speech | 2,703 utterances, 40 speakers | 16 kHz read speech |

Every file was decoded and checked: nothing was missing, corrupt, NaN or duplicated (full tables are in
`reports/data_investigation/summary.md`). Five properties of the data shaped the design:

- **Short clips.** 457 UrbanSound8K clips are under 1 s. They are padded with low-level noise at the clip's own
  noise floor, never with digital silence. Otherwise a model could learn "mostly silence means gun shot", and a
  live microphone never produces exact zeros.
- **Phone-quality cries.** Donate-a-Cry is 8 kHz, while the other sources are full-band. A model trained on
  it could learn "muffled audio means baby" (the supplementary experiment in section 4.4 shows this happening).
  The demo is not trained, so it cannot learn this shortcut, and the spot-check reports both cry sources
  separately.
- **Grouped audio.** Clips that come from the same recording, app installation or speaker are kept together in
  every split. UrbanSound8K keeps its official folds, so results compare with published work.
- **Quiet recordings.** Some labelled clips are very quiet (a distant siren at −75 dBFS, cries down to −67 dBFS).
  The loudness rules were set from these measurements, not guessed.
- **Unbalanced reasons.** Always answering "hungry" is 83.6% accurate but scores macro-F1 0.18. This is one
  reason the plan limits the baby tool to cry detection.

## 3. Method

### 3.1 Shared pipeline

Audio comes from the API's own loader as 16 kHz mono. The signal is cut into 4-s windows (hop 2 s for street,
1 s for baby). Each window goes through PANNs CNN14 (16 kHz), a network pretrained on AudioSet, which gives a
2,048-number embedding and 527 AudioSet tag probabilities. Both tools share one copy of this network in memory.

- **Street:** small trained heads turn the embedding into the 10 class probabilities.
- **Baby:** the tagger's own "Baby cry, infant cry" probability is used directly (section 3.4).

Per-window results are merged into a timeline of events, and the clip result is the peak over windows.
Training data passed through exactly the same loader and windowing code as uploads, so the model sees the
same kind of input in training and in use.

### 3.2 Model ladder (street)

Every level was trained and tested on the same windows, folds and metrics. The same ladder was also run on
baby tasks before the plan changed; those results are kept as a supplementary experiment (section 4.4).

| Level | Model |
|---|---|
| 0 | PANNs AudioSet tagger used zero-shot: AudioSet labels mapped to our classes, no training |
| 1 | 40 MFCCs with deltas, summarised as mean and std (240 values), then an RBF-SVM or random forest |
| 2 | Small CNN (4 convolution blocks, 1.2 M parameters) on log-mel spectrograms, trained from scratch |
| 3a | Frozen PANNs CNN14 embedding with a trained linear or MLP head |
| 3b | PANNs CNN14 fine-tuned end to end |

### 3.3 The street-sound gate

A 10-class model always answers with one of its 10 classes. Thresholding its top probability rejected only
8% of unrelated audio, and plain noise came out as "Car Horn" or "Gun Shot". A separate binary head on the
same embedding therefore decides whether a window is a street sound at all. Its training negatives are ESC-50
non-street sounds, speech, baby cries and synthetic noise. The shown scores are P(street) × P(class | street).

### 3.4 The baby demo

Nothing is trained. The tagger's "Baby cry, infant cry" probability is read on each window. Windows quieter
than −60 dBFS count as silence. The probabilities are median-smoothed over 3 windows (3 s), and any window
above one threshold means crying.

The tagger's raw probabilities are small: the median is 0.0002 on non-cry clips and 0.4–0.6 on cries. The
dashboard therefore shows a **cry score** that shifts the tagger's log-odds so the threshold sits at 50%:
`sigmoid(logit(p) − logit(threshold))`. This keeps the ranking and the decision, and the raw probability stays
in the result details.

The spot-check (`baby_demo_spotcheck.py`) keeps the one fitted number, the threshold, away from the clips it
is scored on:

1. **The sample is fixed first.** 50 clips are drawn with a fixed seed before any score is seen:
   - 25 cries: 13 ESC-50 `crying_baby` and 12 Donate-a-Cry, each from a different recording or app
     installation.
   - 25 non-cries: 5 LibriSpeech speakers, and one ESC-50 clip from each of 20 sounds heard at home (laughing,
     coughing, sneezing, snoring, cat, door creaks, vacuum cleaner and others).
2. **The threshold is chosen on a separate calibration pool.** The pool has 226 clips (106 cries). None of them
   shares a recording, app installation or speaker with the sample. The threshold is the middle (geometric mean)
   of the range whose F1 is within 0.01 of the best, so it does not sit on a knife edge: **0.0041**.
3. **The sample is scored once**, through the served predictor.

### 3.5 Evaluation protocol (street)

- **Leakage-safe splits:** the official UrbanSound8K folds, never reshuffled. For each test fold, settings are
  chosen on another fold, never on the test fold.
- **Augmentation on training folds only:** time stretch, pitch shift, gain, background noise, mixup and
  SpecAugment.
- **Robustness:** every test window is re-scored after mixing in real ambient noise (rain, wind, machines) at
  20, 10 and 0 dB SNR, identically for every level.
- **Extra check on ESC-50:** the same recipe on ESC-50's 5 official folds, with its 50 classes (section 4.2).
- **Outside data:** ESC-50 street clips are run through the deployed tool end to end.

## 4. Results

Numbers are means over the test folds (± one standard deviation across folds). Every row is in
`reports/comparison.csv`, and every model has a metrics file and a confusion matrix in `reports/`.

### 4.1 Street sounds (UrbanSound8K, official 10 folds): primary metric

The served model reaches macro-F1 **0.840 ± 0.035**, above the plan's target of 0.80. Nine of the 10 folds are
above 0.80; the weakest is fold 7 at 0.768.

| Level | Model | Macro-F1 | Accuracy | Macro-F1, 10 dB noise | Macro-F1, 0 dB noise |
|---|---|---|---|---|---|
| 0 | AudioSet tagger, zero-shot | 0.630 ± 0.045 | 0.624 | 0.577 | 0.476 |
| 1 | MFCC + SVM | 0.693 ± 0.055 | 0.685 | 0.527 | 0.373 |
| 1 | MFCC + random forest | 0.707 ± 0.054 | 0.701 | 0.512 | 0.373 |
| 2 | Small CNN, from scratch | 0.799 ± 0.059 | 0.792 | 0.748 | 0.600 |
| 3a | **PANNs + linear head (served)** | **0.840 ± 0.035** | **0.835** | **0.766** | **0.616** |
| 3a | PANNs + MLP head | 0.836 ± 0.040 | 0.829 | 0.751 | 0.589 |
| 3b | PANNs fine-tuned | 0.849 ± 0.039 | 0.847 | 0.816 | 0.692 |

- **Pretraining matters most.** A linear head on frozen PANNs embeddings (20,000 trained parameters) beats the
  MFCC models by 0.13 macro-F1. It also beats the small CNN trained from scratch (1.2 M parameters) by 0.04,
  winning 7 of 10 folds (paired sign-flip test, p = 0.045). The MFCC baselines reach about 70% accuracy, close to
  what the dataset's authors reported for MFCC features (Salamon et al., 2014), which supports the protocol.
- **Fine-tuning ties on clean audio but copes better with noise.** It is 0.009 higher, but better in only 6 of
  10 folds (paired sign-flip test, p = 0.29). It is consistently better in noise: by 0.05 at 10 dB (9 of 10
  folds) and by 0.08 at 0 dB (all 10 folds). Section 4.6 explains why the frozen model is still served.
- **Where it fails.** Steady machine sounds get mixed up. Jackhammer is called engine idling 16% of the time,
  drilling is called jackhammer 13% of the time, and air conditioner is called engine idling 11% of the time.
  Air conditioner is the weakest class (F1 0.70), and gun shot (0.94) and dog bark (0.92) are the strongest.
  Background sounds are harder than foreground ones (accuracy 0.74 against 0.88).
- **Unrelated audio.** Out of fold, the gate keeps 97.0% of street windows and rejects 90.7% of unrelated
  ones:

  | Unrelated audio | Rejected |
  |---|---|
  | Synthetic noise | 100% |
  | Speech | 99.6% |
  | Baby cries | 94.5% |
  | Other ESC-50 sounds | 81.8% |

  Steady or textured sounds still get through: washing machines 90% of the time, crickets 85%, vacuum
  cleaners 70%.
- **Another dataset.** Run end to end through the served tool, ESC-50 clips were recognised as follows: dog
  40 of 40, car horn 36 of 40, engine 35 of 40, siren 30 of 40 (6 sirens were called drilling).

### 4.2 Street method on ESC-50 (official 5 folds): extra check

The plan asks for ESC-50 as an extra check. `esc50_benchmark.py` runs the same recipe on ESC-50's 50 classes:

- Two 4-s windows per 5-s clip, and the clip score is the mean of the two.
- The same models and settings grids as the street ladder.
- Settings are picked on the next fold, and each model is refit on the four training folds.
- No augmentation.

| Level | Model | Macro-F1 | Accuracy |
|---|---|---|---|
| 1 | MFCC + SVM | 0.496 ± 0.015 | 0.513 |
| 1 | MFCC + random forest | 0.523 ± 0.023 | 0.553 |
| 3a | **PANNs + linear head (the street recipe)** | **0.910 ± 0.010** | **0.912** |
| 3a | PANNs + MLP head | 0.871 ± 0.010 | 0.873 |

- **The ranking holds on a second dataset.** The pretrained embedding with a linear head is again best, ahead of
  the MFCC models by 0.39 macro-F1. The linear head again beats the MLP, here by a wider margin, because there
  are only 32 training clips per class.
- **Context.** The ESC-50 paper reported 44% accuracy for its random-forest baseline and 81% for human
  listeners (Piczak, 2015). Kong et al. (2020) reported 94.7% for PANNs fine-tuned on ESC-50.
- **Caveat.** In every fold the linear head picked the largest weight decay in its grid. The grid was kept
  identical to the street one, so this checks the same recipe; a wider grid might add a little.

### 4.3 Baby demo spot-check (50 labelled sample clips): primary metric

| Metric | Result |
|---|---|
| **F1 (target ≥ 0.80)** | **0.980** |
| Precision | 1.00: no false alarm on the 25 non-cry clips |
| Recall | 0.96: 24 of 25 cries found |

| Sample source | Correct |
|---|---|
| ESC-50 `crying_baby` | 13 of 13 |
| Donate-a-Cry cries | 11 of 12 |
| ESC-50 household sounds (laughing, coughing, cat, …) | 20 of 20 |
| LibriSpeech adult speech | 5 of 5 |

- **The one miss** is a Donate-a-Cry clip whose tagger probability (0.0034) is just under the threshold (0.0041).
- **The threshold is not fragile.** On the calibration pool, F1 is 0.981 (PR-AUC 0.998). Every threshold from
  0.0016 to 0.010, a factor of 6, stays within 0.01 of the best F1. The tagger's default threshold of 0.5 would
  give F1 0.57, so choosing a threshold mattered.
- **8 kHz or 16 kHz.** PANNs' 8 kHz network scored the same F1 on the calibration pool (0.981). The demo
  therefore uses the 16 kHz network the street tool already loads, and only one network is kept in memory.
- **Small sample.** With 50 clips, one error moves F1 by about 0.02. The 95% interval for recall (24 of 25) is
  about 0.80 to 0.99.
- **Whole classes tell more than one clip each.** The sample holds one clip per household sound. Run end to end
  on every ESC-50 clip of a class, the demo flags all 40 `crying_baby` clips, but also 11 of 40 cat clips and
  6 of 40 laughter clips. It flags sneezing, crows, roosters and hens at most 2 of 40 times each, and coughing,
  snoring and breathing never. Cats sound like babies to people too; the trained detector in section 4.4 had
  the same problem (25% of cat clips). The calibration pool shares a few of these clips (4 per class), so these
  shares are, if anything, slightly optimistic.

### 4.4 Supplementary: trained baby models (not served)

Before the plan changed, the full ladder was also run on two baby tasks. Under the updated plan nothing is
trained for the baby tool, so these models are not served. They are reported because they show why a
pretrained demo is the honest choice with this data.

#### Cry detector (cry / adult speech / other, 5 grouped folds)

| Level | Model | Macro-F1 | Cry precision | Cry recall | False alarms per hour | Cry recall, 0 dB noise | Held-out ESC-50 cries found |
|---|---|---|---|---|---|---|---|
| 0 | AudioSet tagger, zero-shot | 0.749 | 0.890 | 0.965 | 38.8 | 0.843 | 40 of 40 |
| 1 | MFCC + SVM | 0.975 | 0.907 | 0.981 | 32.5 | 0.367 | 28 of 40 |
| 1 | MFCC + random forest | 0.936 | 0.775 | 0.955 | 93.3 | 0.522 | 40 of 40 |
| 2 | Small CNN, from scratch | 0.983 | 0.961 | 0.983 | 13.2 | 0.570 | 24 of 40 |
| 3a | PANNs + linear head | 0.983 | 0.944 | 0.981 | 18.7 | 0.785 | 40 of 40 |
| 3a | PANNs + MLP head | 0.986 | 0.966 | 0.986 | 11.3 | 0.764 | 40 of 40 |

False alarms are cry decisions on audio that is not crying, counted per hour of that audio. Each cry threshold
favours recall (F2, because a missed cry costs more) and was chosen on a validation fold, not the test fold.
The zero-shot row is a 3-class score with an uncalibrated threshold, so it is not comparable with the demo's
cry vs. not-cry F1 in section 4.3.

- **The held-out cries show the shortcut.** Every trained model scores high in-domain, so the 40 ESC-50 cries,
  which no model was trained on, are the real test. MFCC + SVM found only 28 of them and the small CNN only 24,
  even though both score 0.975 or more in-domain. They partly learned the recording conditions of Donate-a-Cry
  rather than the cry itself. The PANNs heads, pretrained on far more varied audio, found all 40, and so does
  the untrained demo.
- **Training added little over the pretrained tagger.** The best trained head reached 96.6% precision at 98.6%
  recall per window. The demo reaches F1 0.98 on its sample with nothing trained, which supports the plan's
  choice.

#### Cry reason (Donate-a-Cry, scored per clip, 5 folds grouped by app installation)

| Model | Macro-F1, 5 reasons | Macro-F1, 3 merged reasons |
|---|---|---|
| Always answer "hungry" | 0.182 | 0.304 |
| Random guess in the label proportions | 0.195 | 0.330 |
| L1 MFCC + SVM | 0.181 | 0.301 |
| L1 MFCC + random forest | 0.182 | 0.304 |
| L2 small CNN | 0.142 | 0.272 |
| L3a PANNs + linear head | 0.109 | 0.257 |
| L3a PANNs + MLP head | 0.210 ± 0.042 | 0.362 ± 0.066 |

No model is clearly better than guessing. The best head recognises 6 of 51 pain or discomfort clips and 1 of
24 tired clips, and calls almost everything else "hungry". This is a negative result: 457 parent-reported
labels, 84% of them "hungry", are not enough to learn the reason. It agrees with the plan's decision to drop
cry reasons from the tool.

### 4.5 Speed (served tools, end to end)

| Tool | 10-s clip, CPU | 60-s clip, CPU | 10-s clip, GPU | 60-s clip, GPU |
|---|---|---|---|---|
| Street | 0.42 s | 2.3 s | 0.02 s | 0.17 s |
| Baby demo | 0.56 s | 6.3 s | 0.04 s | 0.25 s |

These are medians of 5 runs after a warm-up, timed inside the tool, on the development laptop (Intel Core
i9-13980HX, NVIDIA RTX 3500 Ada). The plan's target was under 2 s for a 10-s clip on a CPU, so teammates without
a GPU can also run both tools. The baby tool is slower because it starts a new window every second instead of
every two seconds.

### 4.6 Choosing the served models

For the street tool the rule was fixed before training: the highest mean macro-F1 under the shared protocol
wins, and a tie goes to the faster, smaller model. The baby tool follows the updated plan.

| Tool | Served model | Why |
|---|---|---|
| Street | Frozen PANNs CNN14 (16 kHz) + linear head + street gate | Fine-tuning only ties on clean audio. Serving it would add a 324 MB weights file and a second network pass, because the gate and the alarm tags need the frozen network. |
| Baby | The same PANNs CNN14 (16 kHz), its "Baby cry, infant cry" output used as is, one calibrated threshold | The plan makes this tool a pretrained demo: cry vs. not cry, nothing trained. It meets the target (F1 0.98) and adds no second network. |

The next improvement for the street tool is fine-tuning, for its better robustness to noise. The gate would
then have to be retrained on the fine-tuned embedding inside the same 10-fold protocol.

## 5. What the dashboard shows

- **Street:** the main sound with its probability, all 10 class scores, a safety level (alert / caution / info),
  an event timeline, and "also heard" tags from the AudioSet tagger. That tagger also flags a possible
  **alarm**, which UrbanSound8K has no class for. It is ignored where the trained model already hears a siren,
  car horn or gun shot, because the tagger calls some sirens "Car alarm". With that rule it flags 33 of 40
  ESC-50 alarm clocks and none of the 40 ESC-50 sirens or car horns. Unrelated audio returns "No known street
  sound".
- **Baby (marked "pretrained demo"):** "Baby crying", "No baby crying" or "Quiet room", with the cry score
  (50% = the threshold). The result carries a parent-alert flag, the cry segments and the share of the
  recording that is crying. Babbling or baby laughter is shown when the tagger hears it. Every result carries
  the demo status and a warning that the tool detects crying only and does not say why.
- **Evaluation details:** following the team's convention, each result also lists the owner, primary metric,
  target, result and model state.
- **Both:** clear warnings for clipped, very short, very quiet or over-60-s recordings. A missing model file
  produces an error message instead of crashing the server.

## 6. Limitations

- **Fixed label sets.** UrbanSound8K covers 10 classes. Similar sounds (drilling / jackhammer, air conditioner /
  engine idling) are confused, and steady machine noise (washing machine, vacuum) can pass the street gate.
- **The baby tool is a demo with a small check.** Its F1 comes from 50 sample clips. That meets the plan's
  spot-check, but it is not a full evaluation.
- **Cry look-alikes.** Cats (11 of 40 ESC-50 cat clips) and laughter (6 of 40) can be flagged as crying.
- **No cry reasons.** The tool says whether a baby cries, not why. A trained attempt on 457 parent-labelled
  clips (84% "hungry") was no better than guessing (section 4.4).
- **Dataset bias.** The sample cries come from two sources: Donate-a-Cry, one app's users (60% male babies,
  mostly under 6 months, phone recordings), and ESC-50.
- **Coarse timing.** Events are located to within the 4-s window, not to the exact onset.
- **Browser processing.** The browser's microphone noise suppression and auto-gain can weaken steady sounds.
  We proposed turning them off for these tools.

## 7. Ethics and privacy

- **Not a safety or medical device.** Neither tool replaces paying attention to traffic or to a child. The
  baby tool does not try to say why a baby cries.
- **No audio is kept.** Audio is processed in memory and never stored.
- **Licensed data.** ESC-50 and UrbanSound8K are licensed for non-commercial use only, which fits a course
  project. The PANNs weights (CC BY 4.0) and code (MIT) are credited in the code.

## 8. Reproducibility

`backend/tools/audio_events/training/README.md` lists every step, from download to evaluation. A fixed seed
and fixed folds reproduce every number in this section, and `reports/comparison.csv` is rebuilt from the
metric files. The ESC-50 check writes `reports/metrics/esc50_benchmark.json`. The baby spot-check writes
`reports/metrics/baby_demo_spotcheck.json`, and its 50 sample clips are listed in
`reports/baby_demo/sample_clips.csv`.
