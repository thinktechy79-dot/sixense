import numpy as np

from tools.pronunciation.predictor import _normalize_arpabet, _phoneme_gop_score


def test_normalization_preserves_repeated_phonemes():
    assert _normalize_arpabet(["B", "UH1", "K", "K", "IY2"]) == [
        "B",
        "UH",
        "K",
        "K",
        "IY",
    ]


def test_gop_averages_target_probability_over_only_the_aligned_span():
    probabilities = np.array(
        [
            [0.005, 0.99, 0.005],
            [0.05, 0.20, 0.75],
            [0.05, 0.20, 0.75],
            [0.90, 0.05, 0.05],
        ]
    )

    score = _phoneme_gop_score(np.log(probabilities), 1, 2, np.array([1]))

    assert score == 0.2
