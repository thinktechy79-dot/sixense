# Sound localization

This tool estimates horizontal azimuth from the first two channels of a
channel-first microphone-array recording using GCC-PHAT time-delay estimation.
Positive azimuth is reported as right, negative as left. The default array is
a calibrated 10 cm left/right microphone pair.

The implementation is a classical baseline; it does not require trained model
weights or additional Python packages beyond the backend requirements. The
`config.json` file sets microphone spacing, the assumed speed of sound, and the
silence threshold. `predict()` also accepts `mic_spacing_m` and
`speed_of_sound_mps` overrides for calibrated arrays or environmental
conditions.

For bounded CPU and memory use, clips longer than 30 seconds are truncated to
their first 30 seconds; the result includes a warning and the analyzed duration.

A two-microphone pair estimates azimuth only. It cannot determine elevation or
resolve front/back ambiguity. Recordings with more than two channels currently
use only the first pair and include a warning in the result.
The confidence value is a peak-to-sidelobe heuristic, not a calibrated
probability.

From `backend/`, run the focused tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest tools/localization/tests -q
```
