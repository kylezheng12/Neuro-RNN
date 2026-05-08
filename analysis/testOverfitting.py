"""Overfitting check across the 18 networks analyzed in the paper.

For each network, compares the final-epoch training and validation decision
accuracy and reports the gap. Reads from each checkpoint directory's saved
training history.

Reads:  experiments/checkpoints/<network>/training_history.npz
Prints: per-network gap and aggregate mean / max absolute gap.

Run from the repo root:
    python analysis/testOverfitting.py
"""
import numpy as np
from pathlib import Path

CKPT_ROOT = Path("experiments/checkpoints")
NETWORKS = (
    [f"lam0_seed{s}" for s in (0, 1, 2)]
    + [f"finetuned_lam{lam}_seed{s}" for lam in (2, 4, 6, 8, 10) for s in (0, 1, 2)]
)


def main():
    print(f"{'network':35s}  {'train_dec':>10s}  {'val_dec':>10s}  {'gap':>8s}")
    print("-" * 70)
    abs_gaps, signed_gaps = [], []
    for name in NETWORKS:
        hist = CKPT_ROOT / name / "training_history.npz"
        if not hist.exists():
            print(f"  MISSING: {hist}")
            continue
        h = np.load(hist)
        train = float(h["train_dec_acc"][-1])
        val = float(h["val_dec_acc"][-1])
        gap = train - val
        print(f"{name:35s}  {train:10.3f}  {val:10.3f}  {gap:+8.3f}")
        abs_gaps.append(abs(gap))
        signed_gaps.append(gap)

    print()
    print(f"N networks: {len(abs_gaps)}")
    print(f"Mean absolute gap: {np.mean(abs_gaps) * 100:.2f}%")
    print(f"Max absolute gap:  {np.max(abs_gaps) * 100:.2f}%")
    print(
        f"Networks where val > train: "
        f"{sum(1 for g in signed_gaps if g < 0)} of {len(signed_gaps)}"
    )


if __name__ == "__main__":
    main()
