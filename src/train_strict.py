"""
train_strict.py
===============
Strict-protocol sensitivity run (separate development and calibration blocks,
scaler fitted on training data only).

  - StandardScaler fitted ONLY on rows before the development block.
  - Training    : targets before dev_start            (93,480 windows)
  - Development : dev_start <= target < cal_start     (11,685) -> early stopping only
  - Calibration : cal_start <= target < test_start    (11,685) -> CQR only
  - Test        : target >= test_start                (29,212) -> identical to main results

Usage:
    python src/train_strict.py --all-c2
    python src/train_strict.py --condition C2 --model DTAQ
"""

import os
import sys
import gc
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common_tf import *
from common_tf import _Tick
from models import build_lstm_q, build_cnn_bigru_q, build_dtaq


def train_strict(cond, arch):
    print("\n" + "=" * 65)
    print(f"STRICT PROTOCOL: Condition={cond}, Model={arch}")
    print("=" * 65)

    df, feats, ap = load_frame()
    feat_set = C3_FEATURES if cond == "C3" else feats
    lb = LB_OF[cond]

    bounds = strict_bounds(df, feats)
    p = prepare(df, feat_set, lb, protocol="strict", bounds_ts=bounds)
    ts = p.ts
    for k in ["train", "dev", "cal", "test"]:
        i = p.idx[k]
        print(f"  {k:<5}: {len(i):>7,} windows  {str(ts[i[0]])[:19]} -> {str(ts[i[-1]])[:19]}")

    Xtr, ytr = p.X[p.idx["train"]], p.y[p.idx["train"]]
    Xdv, ydv = p.X[p.idx["dev"]],   p.y[p.idx["dev"]]      # early stopping only
    Xca, yca = p.X[p.idx["cal"]],   p.y[p.idx["cal"]]      # CQR calibration only
    Xte, yte = p.X[p.idx["test"]],  p.y[p.idx["test"]]

    input_shape = (lb, len(feat_set))
    batch_size = 256
    steps_per_epoch = max(1, int(np.ceil(len(Xtr) / batch_size)))

    reseed(SEED)
    keras.backend.clear_session()
    gc.collect()

    if arch == "LSTM_Q":
        model = build_lstm_q(input_shape, lr=1e-3, steps_per_epoch=steps_per_epoch)
    elif arch == "CNN_BiGRU_Q":
        model = build_cnn_bigru_q(input_shape, lr=1e-3, steps_per_epoch=steps_per_epoch)
    elif arch == "DTAQ":
        model, _ = build_dtaq(input_shape, filters=64, lr=1e-3, steps_per_epoch=steps_per_epoch)
    else:
        raise ValueError(arch)

    os.makedirs(D_STRICT, exist_ok=True)
    out_ckpt = os.path.join(D_STRICT, f"{cond}_{arch}.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(out_ckpt, monitor="val_loss", save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE[arch],
                                      restore_best_weights=True, verbose=1),
        _Tick(f"strict_{cond}_{arch}", every=5),
    ]
    print(f"Parameters: {model.count_params():,} | train {len(Xtr):,} | dev {len(Xdv):,} | "
          f"max epochs {MAX_EPOCHS[arch]} | patience {PATIENCE[arch]}")

    t0 = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xdv, ydv), epochs=MAX_EPOCHS[arch],
                  batch_size=batch_size, callbacks=callbacks, verbose=0)
    secs = round(time.time() - t0, 1)

    # predictions on calibration + test windows; q_hat from the calibration block only
    tag = f"strict_{cond}_{arch}_s{SEED}"
    y_t, yq_t, qh = export_preds(model, p, tag, extra=dict(params=np.array([model.count_params()])))
    r = summarize(tag, y_t, yq_t, qh, dict(
        condition=cond, model=arch, protocol="strict", params=int(model.count_params()),
        epochs_trained=len(h.history["loss"]), training_seconds=secs,
        n_train=len(Xtr), n_dev=len(Xdv), n_cal=len(Xca), n_test=len(Xte)))
    print(f"  {arch:<12} RMSE={r['RMSE']:.2f} MW  MAE={r['MAE']:.2f}  MAPE={r['MAPE']:.4f}%  "
          f"PICP_raw={r['PICP_raw']:.4f}  PICP_cqr={r['PICP_cqr']:.4f}  q_hat={qh:+.2f} MW")
    del model
    keras.backend.clear_session()
    gc.collect()
    return r


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--condition", choices=["C1", "C2", "C3"], default="C2")
    ap_.add_argument("--model", choices=["LSTM_Q", "CNN_BiGRU_Q", "DTAQ"], default="DTAQ")
    ap_.add_argument("--all-c2", action="store_true", help="LSTM_Q, CNN_BiGRU_Q and DTAQ under C2")
    a = ap_.parse_args()

    jobs = [("C2", m) for m in ARCHS] if a.all_c2 else [(a.condition, a.model)]
    rows = [train_strict(c, m) for c, m in jobs]

    os.makedirs(D_RES, exist_ok=True)
    name = "strict_C2_results.csv" if a.all_c2 else f"strict_{a.condition}_{a.model}_results.csv"
    out = os.path.join(D_RES, name)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
