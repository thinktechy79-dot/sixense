# Data investigation: voice cloning / deepfake detection

Written by `training/src/prepare_data.py`. Label 0 = human (bona fide), 1 = AI-generated (spoof).

| Split | Clips | Human | AI-generated | AI share | Speakers | Attacks | Median length | Total | Sample rate | Removed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ASVspoof 2019 LA train (attacks A01-A06) | 25,380 | 2,580 | 22,800 | 90% | 20 | 6 | 3.2 s | 24.2 h | 16 kHz | 0 |
| ASVspoof 2019 LA dev (same attacks, other speakers) | 24,844 | 2,548 | 22,296 | 90% | 20 | 6 | 3.3 s | 24.0 h | 16 kHz | 0 |
| ASVspoof 2019 LA eval (attacks A07-A19, other speakers) | 71,237 | 7,355 | 63,882 | 90% | 67 | 13 | 2.8 s | 61.5 h | 16 kHz | 0 |
| In-the-Wild (real recordings of public figures and clones of their voices) | 31,779 | 19,963 | 11,816 | 37% | 54 | not given | 3.3 s | 37.9 h | 16 kHz | 0 |
| Fake-or-Real train | 53,866 | 26,939 | 26,927 | 50% | not given | not given | 2.3 s | 47.6 h | 16 kHz | 2 |
| Fake-or-Real validation | 10,798 | 5,400 | 5,398 | 50% | not given | not given | 2.3 s | 9.5 h | 16 kHz | 0 |
| Fake-or-Real test | 4,634 | 2,264 | 2,370 | 51% | not given | not given | 1.9 s | 2.7 h | 16 kHz | 0 |

## Silence at the start and end of clips

If one class has more silence than the other, a model can cheat by measuring silence instead of listening to the voice.

| Split | Human: median silence | AI-generated: median silence |
|---|---:|---:|
| ASVspoof 2019 LA train (attacks A01-A06) | 1.03 s | 0.61 s |
| ASVspoof 2019 LA dev (same attacks, other speakers) | 1.23 s | 0.62 s |
| ASVspoof 2019 LA eval (attacks A07-A19, other speakers) | 1.18 s | 0.29 s |
| In-the-Wild (real recordings of public figures and clones of their voices) | 0.02 s | 0.35 s |
| Fake-or-Real train | 0.01 s | 0.01 s |
| Fake-or-Real validation | 0.01 s | 0.01 s |
| Fake-or-Real test | 0.01 s | 0.01 s |

## Clips per attack (ASVspoof 2019 LA)

| Split | Attacks and clip counts |
|---|---|
| la_train | A01: 3,800, A02: 3,800, A03: 3,800, A04: 3,800, A05: 3,800, A06: 3,800 |
| la_dev | A01: 3,716, A02: 3,716, A03: 3,716, A04: 3,716, A05: 3,716, A06: 3,716 |
| la_eval | A07: 4,914, A08: 4,914, A09: 4,914, A10: 4,914, A11: 4,914, A12: 4,914, A13: 4,914, A14: 4,914, A15: 4,914, A16: 4,914, A17: 4,914, A18: 4,914, A19: 4,914 |

## Leakage check

- `la_train` and `la_dev` share 0 speakers.
- `la_train` and `la_eval` share 0 speakers.
- `la_dev` and `la_eval` share 0 speakers.
