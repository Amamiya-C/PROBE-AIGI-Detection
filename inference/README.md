# Inference

Evaluate ResNet50 and DINO detectors with the original patch-based evaluation code. Run these examples from the repository root:

```bash
python inference/evaluate_resnet.py \
  --root_list /path/to/real_images /path/to/fake_images \
  --ckpt /path/to/resnet_checkpoint.pth \
  --crop_size 224 \
  --output_path results_resnet.txt

python inference/evaluate_dino.py \
  --root_list /path/to/real_images /path/to/fake_images \
  --ckpt /path/to/dino_checkpoint.pth \
  --backbone_path facebook/dinov2-with-registers-large \
  --crop_size 336 \
  --output_path results_dino.txt
```

Paths containing `real` receive label 0; other paths receive label 1. Image files must be directly inside each directory. Checkpoints must contain a matching `model_state_dict`.

The DINO default `--feature_pooling cls` retains the previous inference behavior. For DINO checkpoints trained by `detector_training/`, use `--feature_pooling patch_mean`, which averages `sequence[:, 1:]`. Both scripts accept `--detector_head linear` or `mlp`; use the head matching the checkpoint. DINO also retains the `--output_file` output option as an alias of `--output_path`.

For dependencies specific to this part, run `python -m pip install -r inference/requirements.txt` from the repository root.

See the [main README](../README.md) for the paper, model weights and the complete workflow.
