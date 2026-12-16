"""Step 6 - levels 3b and 3c: fine-tune XLS-R on our task with LoRA (see tools/deepfake/model.py).

    python finetune.py --name check_lora --hide A04 A06                                   # validation runs: two
    python finetune.py --name check_for_lora --hide A04 A06 --extra for_train --c 0.001   # attacks are never shown
    python finetune.py --name level3b_lora                                                # train on ASVspoof train
    python finetune.py --name level3c_lora_for --extra for_train --c 0.001                # ... plus Fake-or-Real

Training starts from the level 3a solution (XLS-R as it is + logistic regression), so the check at step 0 is
level 3a and the later checks show whether fine-tuning really improves it.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch import nn

from batches import TrainWindows, score_clips, train_loader
from common import CACHE, RUNS, Clips, eer, log, save_json, save_scores, seed_everything, shared_cutoff_error
from probe_frozen import Logistic, gpu, to_network, vectors


def level3a_head(parts, layers: int, c: float) -> Logistic:
    """Logistic regression on the pretrained vectors of the training clips."""
    x = []
    for split, rows in parts:
        every_layer = RUNS / "xlsr" / f"{split}_all.npy"
        v = np.load(every_layer, mmap_mode="r")[:, layers - 1] if every_layer.exists() else \
            vectors(split, [layers], f"layer{layers}")[:, 0]
        x.append(np.asarray(v[rows], dtype=np.float32))
    y = np.concatenate([Clips(split).label[rows] for split, rows in parts])
    return Logistic(gpu(np.concatenate(x)), gpu(y), c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--layers", type=int, default=6, help="how many XLS-R layers to use")
    ap.add_argument("--rank", type=int, default=16, help="size of the LoRA layers")
    ap.add_argument("--c", type=float, default=0.01, help="strength of the starting logistic regression")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5, help="step size; larger steps made the model worse on other data")
    ap.add_argument("--hide", nargs="*", default=[], help="attacks left out of training and used for validation")
    ap.add_argument("--extra", nargs="*", default=[], help="more training splits, e.g. for_train")
    ap.add_argument("--checks", type=int, default=1, help="validation checks per epoch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)

    train, dev, other = Clips("la_train"), Clips("la_dev"), Clips("for_val")
    parts = [("la_train", np.flatnonzero(~train.meta["attack"].isin(args.hide)))]
    parts += [(s, np.arange(len(Clips(s)))) for s in args.extra]
    data = TrainWindows(parts, seed=args.seed)
    # Two validation checks. The dev speakers (with --hide: only on the hidden attacks), and Fake-or-Real validation:
    # another source, with no silence at the ends to give the answer away.
    dev_rows = np.flatnonzero((dev.label == 0) | dev.meta["attack"].isin(args.hide or train.meta["attack"].unique()))[::2]
    other_rows = np.arange(0, len(other), 4)

    model = to_network(level3a_head(parts, args.layers, args.c), args.layers, args.rank)
    model.net.eval()  # the frozen network is used without dropout, also during training
    torch.cuda.empty_cache()
    history, t0 = [], time.time()

    def check(step: int, loss: float | None) -> None:
        tests = [(dev.label[dev_rows], score_clips(model, "la_dev", dev_rows)),
                 (other.label[other_rows], score_clips(model, "for_val", other_rows))]
        a, b, both = eer(*tests[0])[0], eer(*tests[1])[0], shared_cutoff_error(*tests)[0]
        history.append({"step": step, "loss": loss, "dev_eer": a, "other_source_eer": b, "shared_cutoff_error": both})
        log(f"{args.name} step {step}: loss {loss or 0:.4f}, {'hidden-attack' if args.hide else 'dev'} EER {a:.2%}, "
            f"other-source EER {b:.2%}, error with one cut-off for both {both:.2%} ({(time.time() - t0) / 60:.0f} min)")

    check(0, None)
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"{args.name}: {len(data)} clips, {sum(p.numel() for p in params):,} trainable numbers "
        f"out of {sum(p.numel() for p in model.parameters()):,}")
    optimiser = torch.optim.AdamW(params, args.lr, weight_decay=1e-2)
    per_epoch = len(data) // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.epochs * per_epoch, pct_start=0.1)
    # weighted loss: both classes count the same in total, whatever their number of clips
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((data.label == 0).sum() / (data.label == 1).sum()).cuda())
    step, running = 0, []
    for epoch in range(args.epochs):
        for x, target in train_loader(data, args.batch, epoch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = model(x.cuda(non_blocking=True))
            loss = loss_fn(score.float(), target.cuda(non_blocking=True))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimiser.step()
            schedule.step()
            step += 1
            running.append(loss.item())
            if step % (per_epoch // args.checks) == 0:
                check(step, float(np.mean(running)))
                running = []

    model.save(RUNS / "models" / f"{args.name}.npz")
    save_json(RUNS / f"{args.name}.json", {"settings": vars(args), "history": history})
    if args.hide:
        save_scores(args.name, "la_dev", score_clips(model, "la_dev"))  # for the calibration, see export_model.py
    else:
        for split in ("la_dev", "for_val", "for_test", "la_eval", "itw"):
            if (CACHE / f"{split}.csv").exists():
                s = score_clips(model, split)
                save_scores(args.name, split, s)
                log(f"{args.name} {split}: EER {eer(Clips(split).label, s)[0]:.2%}")


if __name__ == "__main__":
    main()
