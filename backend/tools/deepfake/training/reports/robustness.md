# Robustness and speed of the tool in the app

Written by `training/src/check_served.py`.

Random sample of 1,000 human and 1,000 AI clips per test set, so the clean numbers differ a little from the full test sets in [results.md](results.md). The last columns use the app's cut-off (50%).

| Condition | ASVspoof eval: EER | Human called AI | AI called human | In-the-Wild: EER | Human called AI | AI called human |
|---|---:|---:|---:|---:|---:|---:|
| Clean (original clip) | 1.4% | 1.1% | 1.5% | 6.8% | 3.9% | 14.9% |
| Silence at the ends removed | 2.6% | 8.2% | 1.3% | 6.5% | 3.9% | 14.0% |
| Background noise, 20 dB below the voice | 2.8% | 17.8% | 0.8% | 8.6% | 8.0% | 10.0% |
| Background noise, 10 dB below the voice | 3.9% | 9.3% | 2.3% | 13.1% | 13.4% | 13.0% |
| MP3 / OGG compression | 1.3% | 4.7% | 0.4% | 7.4% | 5.0% | 12.1% |
| Phone-like quality | 1.6% | 1.8% | 1.5% | 6.1% | 3.4% | 13.9% |
| Only 2 seconds | 2.5% | 4.6% | 1.5% | 7.8% | 6.7% | 11.4% |

The speech check wrongly refuses 0.1% of the ASVspoof clips and 1.0% of the In-the-Wild clips.

| Computing time | Seconds |
|---|---:|
| GPU, 10 s clip | 0.05 |
| GPU, 60 s clip | 0.39 |
| CPU, 10 s clip | 1.84 |
| CPU, 60 s clip | 12.42 |
