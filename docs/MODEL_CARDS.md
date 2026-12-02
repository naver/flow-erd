# Flow-ERD Model Availability

This code-only release does not distribute pretrained model checkpoints.
The asset manifest contains only the SMART map-token vocabulary, downloaded
directly from its pinned upstream under Apache-2.0.

Train AFM and ERD with the workflows in the [README](../README.md). The
launchers use local checkpoints in `logs/public_pretrain/latest.ckpt` and
`logs/public_finetune/latest.ckpt`. Use `--checkpoint PATH` for your own
compatible model or `--estimator-checkpoint PATH` for your own estimator.

**NON-COMMERCIAL USE ONLY** applies to WOMD-based training and evaluation
under the [Waymo Dataset License Agreement](../licenses/WAYMO_DATASET_LICENSE).
The source-file licenses and dataset conditions are documented separately in
[NOTICE](../NOTICE).
