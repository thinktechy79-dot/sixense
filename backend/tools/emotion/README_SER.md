# SIXENSE speech emotion recognition

Christy Khalifé · Group 20 · [Issue #4](https://github.com/thinktechy79-dot/sixense/issues/4)

Estimate the vocal expression in a short speech clip. The six labels are angry, disgust, fearful, happy, neutral and sad. These scores cannot determine someone’s inner state. They should never be used for diagnosis or consequential decisions about people.

## Results

The validation winner was **Wav2Vec 2.0** at 73.05% unweighted average recall (UAR). Test UAR was **75.75%** against a 60% target, 15.75 percentage points above the goal. Accuracy was 75.34% and macro F1 was 75.25%. The 95% speaker bootstrap interval for UAR was 71.42% to 79.84%.

| Candidate | Validation UAR | Test UAR | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| MFCC + SVM | 51.51% | 51.80% | 52.12% | 51.34% |
| Log-Mel CNN | 49.14% | 51.87% | 51.14% | 50.92% |
| Wav2Vec 2.0 | 73.05% | 75.75% | 75.34% | 75.25% |

A single fixed split contains 8,253 training clips from 81 speakers, 1,318 validation clips from 18 speakers and 1,318 test clips from 18 speakers. No speaker ID or identical processed waveform crosses splits. TESS contributes only to training. Seed 42 determines the per-corpus speaker assignments. Validation UAR is the only selection rule. The stored selection precedes all test scoring. UAR is the unweighted mean of the six true-class recalls. Accuracy is the overall fraction correct. Macro F1 is the mean of the six class F1 scores.

Recall was highest for angry (89.4%) and lowest for sad (55.1%). The model labeled 41 of 227 sad clips as fearful. On new speakers, recall averaged 75.7% for CREMA-D and 76.6% for RAVDESS. The 5,000 paired bootstrap draws resample whole test speakers within each source. The interval conditions on this split and fit. The two-source transfer diagnostic in `evidence/corpus_transfer.csv` trains separate fixed-C SVMs without augmentation on a single corpus. It does not estimate transfer of the deployed mixed-source model.

## Run in the existing backend

From `backend/`, create and activate a fresh virtual environment. Choose one installation below. Install other tools' dependencies and checkpoints as documented by their owners.

**Emotion without music transcription (Python 3.12)**

```sh
python -m pip install -r requirements.txt -r tools/emotion/requirements-ser.txt
```

**Emotion with music transcription (Python 3.11)**

Use a checkout that includes the music requirements. Install both tools together with NumPy 1.26.4, which meets SciPy 1.17's minimum and music's `numpy<2` constraint. Check the combined environment on the demo machine before the pitch.

```sh
python -m pip install -r requirements.txt -r tools/emotion/requirements-ser.txt -r tools/music_transcription/requirements.txt numpy==1.26.4
```

**Check either installation**

```sh
python -m pip check
python -m tools.emotion.setup_weights
python -m tools.emotion.verify_evidence
python -m pytest -q tools/emotion
```

The evidence check reads saved predictions. A successful health response only confirms the server is running. To exercise the trained weights without starting other tools, run the following command on a short, non-silent speech recording you have permission to use. Look for `wav2vec2` in the model details and six scores summing to one.

```sh
python -m tools.emotion.ser.inference sample.wav --artifacts tools/emotion/artifacts
```

Start the API from `backend/`.

```sh
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second shell, run `npm ci` then `npm run dev` in `frontend`. For an API check with your own consented recording, run the following.

```sh
curl -f -F file=@sample.wav http://127.0.0.1:8000/api/predict/emotion
```

The setup command first joins the three tracked checkpoint parts and verifies the resulting SHA-256 digest. The tool reads `artifacts/selection.json` and `artifacts/wav2vec2/tail.safetensors`. The deployment contains the selected checkpoint only. Wav2Vec 2.0 uses a separate pinned 380 MB base. The setup module verifies both base files or downloads them from Hugging Face if absent. It never downloads at server startup. Override paths with `SIXENSE_SER_ARTIFACTS` for the directory containing selection.json and `SIXENSE_SER_BASE` for the directory containing config.json and pytorch_model.bin. Only load trusted weights and selection records. A checksum alone does not authenticate the author.

The dashboard calls the shared mono decoder, then `SpeechEmotionTool.predict`. The backend returns `PredictionResult` with the highest class, normalized scores, analyzed duration, model identity and warnings. Audio shorter than 250 ms, constant input and silence produce no scores. For long audio only the central four seconds are analyzed. A subsecond clip or a top score below 0.50 triggers a warning. The warning cutoff is heuristic. In the test set, 138 low-score clips had accuracy 39.9% and 1180 remaining clips had accuracy 79.5%. Do not interpret the scores as calibrated probabilities.

## Reproduce or audit

For training, use a separate Python 3.12 environment. Add `numpy==2.3.5` to the emotion-only install command to match the recorded run. The tested PyTorch build was 2.15.0+cpu. See `evidence/selection.json` for the recorded versions.

The executed `SIXENSE_SER.ipynb` recomputes the reported results from per-clip predictions. Its optional full-run branch invokes the same staged runner as the command below. The complete run needs the main SIXENSE checkout, network access, a new directory outside the backend and about 12 GB of free disk. The CPU implementation uses cached states to avoid recomputing the first ten transformer blocks every epoch.

```sh
python -m tools.emotion.reproduce ../ser-work --threads 6
python -m tools.emotion.verify_evidence ../ser-work/artifacts
python -m tools.emotion.verify_real_api --data ../ser-work/data --artifacts ../ser-work/artifacts
```

Only the reproduction command trains. It checks the three original archive digests and refuses a nonempty workspace. Stages are data audit, feature extraction, SVM, CNN, frozen transformer states, fine-tuning, selection, test, secondary analyses and route checks. The source run processed RAVDESS in a separate worker while other recordings were cached. The runner uses one cache job for all recordings. CPU reduction order, libraries and hardware can cause small numerical differences. Do not reuse unrelated checkpoints or change the split after viewing test results.

- All inputs use 16 kHz mono. Training-only variants use gain within ±4 dB and noise at 18–30 dB signal-to-noise ratio. All three models use class weights based on training counts.
- The radial basis support vector machine (SVM) standardizes 160 Mel-frequency cepstral coefficient statistics. One noisy version accompanies each training clip. C = 1 beat 10 and 30 by validation UAR. We use the largest probability score for consistency in evaluation and serving.
- The convolutional neural network (CNN) uses 64 log-Mel bands, three convolution blocks and stochastic selection of original or augmented training audio. Weighted cross-entropy and AdamW at 0.001 trained batches of 32. Epoch 7 won and patience four stopped training after epoch 11.
- Wav2Vec 2.0 normalizes valid samples and pads up to a 250 ms bucket. The frozen prefix supplies mean and standard deviation from blocks 4, 7 and 10. It also pools valid block 10 frames into eight time steps before trainable blocks 11–12. Their pooled outputs and training-standardized prefix statistics feed the head. Five epochs, batch 64, AdamW at 0.00002 and 0.0005, cosine scheduling, smoothing 0.04 and dropout yielded the best validation score at epoch 5. This path used the original waveforms only.

## Checks

- 28 focused software tests passed. Synthetic fixtures are used only for contract and failure tests.
- The FastAPI route reproduced the offline labels on all 12 checks, one real clip per class per test corpus. The largest absolute score difference was 8.85e-07. Median inference took 238 ms on the test CPU. These checks measure serving parity, not accuracy.
- Silence and missing weights returned no scores. Corrupt and empty files returned HTTP 400.
- The React production build passed. Chromium received HTTP 200 for all seven tools on the integrated development server. Two real uploads and one simulated microphone recording each produced six emotion scores. Other modules received smoke tests only.

The shared frontend description mentions four examples. All six scores render dynamically. No shared files were changed. The 12 real clips are chosen by first manifest occurrence per class and corpus. The two showcase examples were selected separately after evaluation. They illustrate contrast and should never be used to estimate accuracy. The spoken material consists of acted English with limited scripts and recording conditions. Collect consented samples from new languages, recording devices and spontaneous conversations before making wider claims.

## Sources and reuse

- Livingstone and Russo (2018), [RAVDESS speech](https://zenodo.org/records/1188976), CC BY-NC-SA 4.0. Only the speech actor archive is used.
- Cao et al. (2014), [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), [Kaggle mirror](https://www.kaggle.com/datasets/ejlok1/cremad).
- Pichora-Fuller and Dupuis, [Toronto Emotional Speech Set](https://doi.org/10.5683/SP2/E8H2MF), [Kaggle mirror](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess).
- Baevski et al. (2020), [wav2vec 2.0](https://arxiv.org/abs/2006.11477). [Facebook base model](https://huggingface.co/facebook/wav2vec2-base), Apache 2.0. The last two blocks have been modified by fine-tuning. The accompanying Apache license pertains to upstream model material.

No raw recordings or base checkpoint are committed. Check original access and reuse terms before other uses. Dataset mirrors may change. The training setup stops on any unexpected checksum.
