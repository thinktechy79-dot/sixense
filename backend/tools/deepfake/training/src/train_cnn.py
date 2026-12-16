"""Step 4 - level 2 of the plan: a small CNN trained from scratch on Mel spectrograms.

    python train_cnn.py

A Mel spectrogram is a picture of the sound (time across, pitch upwards, brightness = loudness).
The CNN looks for patterns in that picture, as it would in a photo.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from batches import TrainWindows, score_clips, train_loader
from common import CACHE, RUNS, Clips, eer, log, save_json, save_scores, seed_everything

EPOCHS, BATCH, LR = 20, 64, 1e-3


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        import librosa

        self.register_buffer("mel", torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=512, n_mels=80)))
        self.register_buffer("window", torch.hann_window(400))
        sizes = (1, 32, 64, 128, 256)
        self.blocks = nn.Sequential(*[nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)) for a, b in zip(sizes, sizes[1:])])
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            power = torch.stft(x.float(), 512, 160, 400, self.window, return_complex=True).abs() ** 2
            logmel = torch.log(self.mel @ power + 1e-6)
            logmel = (logmel - logmel.mean((1, 2), keepdim=True)) / (logmel.std((1, 2), keepdim=True) + 1e-5)
        h = self.blocks(logmel[:, None])
        return self.out(h.mean((2, 3))).squeeze(-1)


def main() -> None:
    seed_everything()
    y = {s: Clips(s).label for s in ("la_train", "la_dev", "la_eval", "itw") if (CACHE / f"{s}.csv").exists()}
    data = TrainWindows([("la_train", np.arange(len(y["la_train"])))])
    model = SmallCNN().cuda()
    log(f"small CNN: {sum(p.numel() for p in model.parameters()):,} trainable numbers")
    steps = EPOCHS * (len(data) // BATCH)
    optimiser = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, LR, total_steps=steps, pct_start=0.1)
    # weighted loss: AI-generated clips are 9 times more frequent, so each one counts 9 times less
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((data.label == 0).sum() / (data.label == 1).sum()).cuda())
    history, best = [], 1.0
    (RUNS / "models").mkdir(parents=True, exist_ok=True)
    for epoch in range(EPOCHS):
        t0, total = time.time(), 0.0
        model.train()
        for x, target in train_loader(data, BATCH, epoch):
            loss = loss_fn(model(x.cuda(non_blocking=True)), target.cuda(non_blocking=True))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
        model.eval()
        dev = eer(y["la_dev"], score_clips(model, "la_dev"))[0]
        history.append({"epoch": epoch + 1, "loss": total / (len(data) // BATCH), "dev_eer": dev})
        log(f"epoch {epoch + 1}/{EPOCHS}: loss {history[-1]['loss']:.4f}, dev EER {dev:.2%}, {time.time() - t0:.0f} s")
        if dev <= best:  # keep the epoch that does best on the dev speakers
            best = dev
            torch.save(model.state_dict(), RUNS / "models" / "level2_cnn.pt")
    model.load_state_dict(torch.load(RUNS / "models" / "level2_cnn.pt", weights_only=True))
    model.eval()
    for split in y:
        s = score_clips(model, split)
        save_scores("level2_cnn", split, s)
        log(f"level2_cnn {split}: EER {eer(y[split], s)[0]:.2%}")
    save_json(RUNS / "level2.json", {"history": history, "settings": {"epochs": EPOCHS, "batch": BATCH, "lr": LR}})


if __name__ == "__main__":
    main()
