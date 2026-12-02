# Street Sound Detection and Baby Audio Monitoring

*Anthony Tabet, Audio Event Detection Engineer (SIXENSE)*

## 1. Purpose

Both tools listen for short acoustic events in everyday recordings, so they share one pipeline.

- **Street Sound Detection** recognises the 10 UrbanSound8K classes: siren, car horn, gun shot, engine idling,
  dog bark, jackhammer, drilling, children playing, street music and air conditioner. Sirens, car horns and
  gun shots raise a safety alert, and the tool shows when in the recording each sound occurs.
- **Baby Audio Monitoring** tells a parent whether a baby is crying, separating crying from adult speech,
  other sounds and a quiet room. On cries it adds a *possible reason* as an explicitly experimental hint.

## 2. Data

| Dataset | Role | Size | Notes |
|---|---|---|---|
| UrbanSound8K | street classes | 8,732 clips (≤ 4 s), 10 classes, 10 official folds | car horn (429) and gun shot (374) are the small classes |
| ESC-50 | baby negatives, held-out cry test, street "unrelated" sounds | 2,000 clips (5 s), 50 classes | its 40 `crying_baby` clips are never trained on |
| Donate-a-Cry (cleaned) | cries and reasons | 457 clips (≈ 7 s), 5 reasons, 221 app installations | 8 kHz phone audio; 84% "hungry" |
| LibriSpeech dev-clean | adult speech negatives | 2,703 utterances, 40 speakers | 16 kHz read speech |

Every file was decoded and checked: nothing was missing, corrupt, NaN or duplicated (full tables are in
`reports/data_investigation/summary.md`). Five properties of the data shaped the design:

- **Short clips.** 457 UrbanSound8K clips are under 1 s. They are padded with low-level noise at the clip's own
  noise floor, never with digital silence. Otherwise a model could learn "mostly silence means gun shot", and a
  live microphone never produces exact zeros.
- **Phone-quality cries.** Donate-a-Cry is 8 kHz, while the negatives are full-band. The whole baby tool
  therefore runs at 8 kHz, with PANNs' 8 kHz model. This stops it from learning "muffled audio means baby".
- **Grouped audio.** Clips that come from the same recording, app installation or speaker are kept together in
  every split. UrbanSound8K keeps its official folds, so results compare with published work.
- **Quiet recordings.** Some labelled clips are very quiet (a distant siren at −75 dBFS, cries down to −67 dBFS).
  The loudness rules were set from these measurements, not guessed.
- **Unbalanced reasons.** Always answering "hungry" is 83.6% accurate but scores macro-F1 0.18. Results are
  therefore reported as macro-F1 and balanced accuracy.

## 3. Method

### 3.1 Shared pipeline

Audio comes from the API's own loader as 16 kHz mono, and the baby tool resamples it to 8 kHz. The signal is
cut into 4-s windows (hop 2 s for street, 1 s for baby). Each window becomes a 2,048-number embedding from
PANNs CNN14, a network pretrained on AudioSet. Small trained heads turn embeddings into class probabilities.
Per-window results are merged into a timeline of events, and the clip result is the peak over windows.
Training data passed through exactly the same loader and windowing code as uploads, so the model sees the
same kind of input in training and in use.

### 3.2 Model ladder

Every level was trained and tested on the same windows, folds and metrics.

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

### 3.4 Evaluation protocol

- **Leakage-safe splits:** official UrbanSound8K folds; grouped folds for the baby tasks. For each test fold,
  settings and the cry threshold are chosen on another fold, never on the test fold.
- **Augmentation on training folds only:** time stretch, pitch shift, gain, background noise, mixup and
  SpecAugment.
- **Robustness:** every test window is re-scored after mixing in real ambient noise (rain, wind, machines) at
  20, 10 and 0 dB SNR, identically for every level.
- **Outside data:** the held-out ESC-50 cries and street clips from a different dataset (ESC-50) are run
  through the deployed tools end to end.

## 4. Results

Numbers are means over the test folds (± one standard deviation across folds). Every row is in
`reports/comparison.csv`, and every model has a metrics file and a confusion matrix in `reports/`.

### 4.1 Street sounds (UrbanSound8K, official 10 folds)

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
  folds) and by 0.08 at 0 dB (all 10 folds). Section 4.5 explains why the frozen model is still served.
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

### 4.2 Baby cry detector (cry / adult speech / other, 5 grouped folds)

| Level | Model | Macro-F1 | Cry precision | Cry recall | False alarms per hour | Cry recall, 0 dB noise | Held-out ESC-50 cries found |
|---|---|---|---|---|---|---|---|
| 0 | AudioSet tagger, zero-shot | 0.749 | 0.890 | 0.965 | 38.8 | 0.843 | 40 of 40 |
| 1 | MFCC + SVM | 0.975 | 0.907 | 0.981 | 32.5 | 0.367 | 28 of 40 |
| 1 | MFCC + random forest | 0.936 | 0.775 | 0.955 | 93.3 | 0.522 | 40 of 40 |
| 2 | Small CNN, from scratch | 0.983 | 0.961 | 0.983 | 13.2 | 0.570 | 24 of 40 |
| 3a | PANNs + linear head | 0.983 | 0.944 | 0.981 | 18.7 | 0.785 | 40 of 40 |
| 3a | **PANNs + MLP head (served)** | **0.986** | **0.966** | **0.986** | **11.3** | **0.764** | **40 of 40** |

False alarms are cry decisions on audio that is not crying, counted per hour of that audio. Each cry threshold
favours recall (F2, because a missed cry costs more) and was chosen on a validation fold, not the test fold.

- **The held-out cries decide.** Every trained model scores high in-domain, so the 40 ESC-50 cries, which no
  model was trained on, are the real test. MFCC + SVM found only 28 of them and the small CNN only 24, even
  though both score 0.975 or more in-domain. This suggests they partly learned the recording conditions of
  Donate-a-Cry rather than the cry itself. The PANNs heads, pretrained on far more varied audio, found all 40.
- **The served detector** finds 98.6% of cry windows at 96.6% precision, with 11 false alarms per hour of
  non-cry audio against 32 for MFCC + SVM. With background noise mixed in, it still finds 93% of cry windows at
  10 dB and 76% at 0 dB.
- **False alarms** come mostly from cats (25% of cat clips, out of fold), creaking doors (17.5%) and laughter
  (7.5%).

### 4.3 Cry reason (Donate-a-Cry, scored per clip, 5 folds grouped by app installation)

| Model | Macro-F1, 5 reasons | Macro-F1, 3 merged reasons |
|---|---|---|
| Always answer "hungry" | 0.182 | 0.304 |
| Random guess in the label proportions | 0.195 | 0.330 |
| L1 MFCC + SVM | 0.181 | 0.301 |
| L1 MFCC + random forest | 0.182 | 0.304 |
| L2 small CNN | 0.142 | 0.272 |
| L3a PANNs + linear head | 0.109 | 0.257 |
| L3a PANNs + MLP head (3 reasons served) | 0.210 ± 0.042 | 0.362 ± 0.066 |

No model is clearly better than guessing. The served head recognises 6 of 51 pain or discomfort clips and 1
of 24 tired clips, and calls almost everything else "hungry". This is a negative result: 457 parent-reported
labels, 84% of them "hungry", are not enough to learn the reason. The dashboard shows the reason only as an
experimental hint, with a warning on every result.

### 4.4 Speed (served tools, end to end)

| Tool | 10-s clip, CPU | 60-s clip, CPU | 10-s clip, GPU | 60-s clip, GPU |
|---|---|---|---|---|
| Street | 0.59 s | 3.5 s | 0.02 s | 0.25 s |
| Baby | 0.79 s | 6.6 s | 0.06 s | 0.32 s |

These are medians of 5 runs after a warm-up, timed inside the tool, on the development laptop (Intel Core
i9-13980HX, NVIDIA RTX 3500 Ada). The plan's target was under 2 s for a 10-s clip on a CPU, so teammates without
a GPU can also run both tools. The baby tool is slower because it starts a new window every second instead of
every two seconds.

### 4.5 Choosing the served models

The rule was fixed before training: the highest mean macro-F1 under the shared protocol wins, and a tie goes to
the faster, smaller model.

| Tool | Served model | Why |
|---|---|---|
| Street | Frozen PANNs CNN14 (16 kHz) + linear head + street gate | Fine-tuning only ties on clean audio. Serving it would add a 324 MB weights file and a second network pass, because the gate and the alarm tags need the frozen network. |
| Baby: crying or not | Frozen PANNs CNN14 (8 kHz) + MLP head | Highest macro-F1, all 40 held-out cries found, fewest false alarms |
| Baby: possible reason | Same backbone + 3-reason MLP head | The only model above both baselines, but within noise, so it is shown as an experimental hint |

The next improvement for the street tool is fine-tuning, for its better robustness to noise. The gate would
then have to be retrained on the fine-tuned embedding inside the same 10-fold protocol.

## 5. What the dashboard shows

- **Street:** the main sound with its probability, all 10 class scores, a safety level (alert / caution / info),
  an event timeline, and "also heard" tags from the AudioSet tagger. That tagger also flags a possible
  **alarm**, which UrbanSound8K has no class for. It is ignored where the trained model already hears a siren,
  car horn or gun shot, because the tagger calls some sirens "Car alarm". With that rule it flags 33 of 40
  ESC-50 alarm clocks and none of the 40 ESC-50 sirens or car horns. Unrelated audio returns "No known street
  sound".
- **Baby:** "Baby crying", "No crying - adult speech", "No crying - other sounds" or "Quiet room". The result
  carries a parent-alert flag, the cry segments, the share of the recording that is crying, and the experimental
  reason with its warning. Babbling or baby laughter is shown when the AudioSet tagger hears it.
- **Both:** clear warnings for clipped, very short, very quiet or over-60-s recordings. A missing model file
  produces an error message instead of crashing the server.

## 6. Limitations

- **Fixed label sets.** UrbanSound8K covers 10 classes. Similar sounds (drilling / jackhammer, air conditioner /
  engine idling) are confused, and steady machine noise (washing machine, vacuum) can pass the street gate.
- **Cry look-alikes.** Cats are the most common false cry alarm (a quarter of the ESC-50 cat clips). The
  threshold deliberately favours catching every cry over avoiding false alarms.
- **Cry reasons are not reliable.** With 457 parent-labelled clips and 84% "hungry", the reason model is no
  better than guessing. It is shown only as a hint with a warning, and the report treats it as a negative result
  rather than a feature.
- **Dataset bias.** Donate-a-Cry comes from one app's users (60% male babies, mostly under 6 months), and
  all its cries are phone recordings. The held-out ESC-50 cries test a second source, but only 40 clips.
- **Coarse timing.** Events are located to within the 4-s window, not to the exact onset.
- **Browser processing.** The browser's microphone noise suppression and auto-gain can weaken steady sounds.
  We proposed turning them off for these tools.

## 7. Ethics and privacy

- **Not a safety or medical device.** Neither tool replaces paying attention to traffic or to a child, and the
  cry reason is not a diagnosis.
- **No audio is kept.** Audio is processed in memory and never stored.
- **Licensed data.** ESC-50 and UrbanSound8K are licensed for non-commercial use only, which fits a course
  project. The PANNs weights (CC BY 4.0) and code (MIT) are credited in the code.

## 8. Reproducibility

`backend/tools/audio_events/training/README.md` lists every step, from download to evaluation. A fixed seed
and fixed folds reproduce every number in this section, and `reports/comparison.csv` is rebuilt from the
metric files.
