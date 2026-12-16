# Results: voice cloning / deepfake detection

Written by `training/src/evaluate.py`.

**EER (Equal Error Rate)**: the error rate when "fake accepted as human" and "human called fake" are equally frequent. 0% is perfect and 50% is guessing.

## Model comparison

| Level | Model | Dev EER (seen attacks) | **ASVspoof eval EER** (target < 5%) | **In-the-Wild EER** (goal <= 20%) |
|---|---|---:|---:|---:|
| 1 | MFCC + Random Forest | 10.55% | 15.03% | 54.26% |
| 1 | MFCC + SVM | 7.10% | 10.69% | 62.02% |
| 2 | Small CNN on Mel spectrograms | 0.63% | 8.52% | 54.85% |
| 3a | XLS-R, not fine-tuned | 0.02% | 0.21% | 14.35% |
| 3a+ | XLS-R, not fine-tuned, two sources | 0.12% | 0.90% | 6.55% |
| 3b | XLS-R + LoRA | 0.04% | 1.35% | 15.06% |
| 3c | **XLS-R + LoRA, two sources** | 0.08% | **1.00%** | **7.36%** |

Note: on both test sets, 3a+ is slightly better than the final model 3c. The final model was chosen with validation data only (below), before its own test results were known. Changing the choice because of the test results would make them too optimistic, so we kept it.

![Model comparison](figures/1_model_comparison.png)

## How the final model was chosen (validation data only, no test clips)

- **Hidden attacks**: A04 and A06 are removed from the training data, then the model is tested on them with speakers it never heard. This imitates a new voice generator.
- **Other source**: the validation part of Fake-or-Real, a dataset recorded elsewhere. For the models trained with Fake-or-Real it is no longer a new source, so that number is easier for them.
- **One cut-off for both**: the error when both sets are judged with the same cut-off, as the app does.

| Model | Hidden attacks, EER | Other source, EER | One cut-off for both, error |
|---|---:|---:|---:|
| 3a: XLS-R, not fine-tuned | 6.50% | 3.41% | 13.22% |
| 3b: XLS-R + LoRA | 4.41% | 5.56% | 11.68% |
| 3a+: XLS-R, not fine-tuned, two training sources | 6.29% | 0.00% | 4.08% |
| 3c: XLS-R + LoRA, two training sources | 3.51% | 0.07% | 2.47% |

The XLS-R layer was chosen the same way, hiding each of the six attacks in turn:

![Best layer](figures/2_best_layer.png)

## Error per attack (final model)

| Attack | How it was made | EER |
|---|---|---:|
| A10 | TTS, neural waveform | 4.03% |
| A19 | VC, spectral filtering (same method as A06) | 0.15% |
| A16 | TTS, waveform joining (same method as A04) | 0.12% |
| A12 | TTS, neural waveform | 0.11% |
| A17 | VC, waveform filtering | 0.11% |
| A11 | TTS, Griffin-Lim | 0.08% |
| A15 | TTS + VC, neural waveform | 0.08% |
| A08 | TTS, neural waveform | 0.07% |
| A14 | TTS + VC, vocoder | 0.05% |
| A07 | TTS, vocoder + GAN | 0.04% |
| A18 | VC, vocoder | 0.02% |
| A09 | TTS, vocoder | 0.00% |
| A13 | TTS + VC, waveform joining | 0.00% |

TTS = text to speech, VC = voice conversion (changing one person's voice into another's).

![Error per attack](figures/3_error_per_attack.png)

## What the user sees (final model)

Secondary metrics, with the cut-off at 50%:

| Test set | Accuracy | Balanced accuracy | Macro-F1 | Human called AI | AI called human |
|---|---:|---:|---:|---:|---:|
| ASVspoof 2019 LA eval | 98.9% | 99.0% | 0.971 | 60 of 7,355 | 729 of 63,882 |
| In-the-Wild | 91.7% | 90.3% | 0.910 | 792 of 19,963 | 1,834 of 11,816 |

The app is more careful: it gives a verdict only when it is at least 80% sure, and says "Uncertain" otherwise.

| Test set | Shown as "Uncertain" | Accuracy when a verdict is given |
|---|---:|---:|
| ASVspoof 2019 LA eval | 1.7% | 99.5% |
| In-the-Wild | 7.2% | 94.6% |

![Probabilities](figures/4_probability_distribution.png)
