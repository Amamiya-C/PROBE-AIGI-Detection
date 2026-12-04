# Detector Training with Adversarial Samples

Fine-tune a ResNet50 or DINO detector using ordinary real/fake images and pre-generated adversarial images.

## Install

Use Python 3.10. From the repository root, run `cd detector_training` before the commands below:

```bash
python -m pip install -r requirements.txt
```

## Prepare data and weights

Provide separate training and validation image directories. Images must be directly inside each directory (`.jpg`, `.jpeg`, `.png`). Paths containing `real` receive label 0; other paths receive label 1.

The detector checkpoint must contain `model_state_dict` and match the selected model and head.

## Train

Example for DINO:

```bash
python train_w_adv.py \
  --detector_name dino \
  --detector_head linear \
  --backbone_path facebook/dinov2-with-registers-large \
  --checkpoint /path/to/dino_checkpoint.pth \
  --train_normal_root_list /path/to/train/real /path/to/train/fake \
  --train_adv_root_list /path/to/train/adv /path/to/train/real \
  --val_normal_root_list /path/to/val/real /path/to/val/fake \
  --val_adv_root_list /path/to/val/adv \
  --output_dir outputs/dino \
  --train_filter
```

For ResNet50, use `--detector_name resnet50` and a matching checkpoint; omit `--backbone_path`.

The final `--train_filter` disables the default `epoch2` path exclusion. Adjust `--epochs`, `--lr`, `--normal_batch_size`, `--adv_batch_size`, `--num_workers` or `--crop_size` as needed.

The output directory contains best detector checkpoints, `training_log.log` and TensorBoard logs.

For all options:

```bash
python train_w_adv.py --help
```

The DINO implementation averages non-CLS tokens. Evaluate its checkpoints with `inference/evaluate_dino.py --feature_pooling patch_mean`; for a boundary-exploration critic, set `PROBE_DETECTOR_POOLING=patch_mean` and the matching backbone.

See the [main README](../README.md) for the complete workflow.
