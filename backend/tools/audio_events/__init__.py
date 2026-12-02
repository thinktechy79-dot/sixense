"""Shared audio-event pipeline used by the street_sounds and baby_audio tools (owner: Anthony Tabet).

    audio.py        signal helpers shared by training and the API (windows, padding, quality checks)
    panns.py        PANNs CNN14 backbones (16 kHz / 8 kHz), vendored from the MIT-licensed reference code
    heads.py        small classifiers on top of the 2048-d PANNs embedding, stored as .npz (no pickle)
    postprocess.py  window scores -> clip scores and an event timeline
    pipeline.py     loads a backbone once and runs it over sliding windows
    training/       offline training and evaluation code (not imported by the API)
"""
