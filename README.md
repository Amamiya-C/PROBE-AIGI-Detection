# PROBE: Probing Robustness via Boundary Exploration

This repository contains the codes for the paper:

**"Where Detectors Fail: Probing Generative Space for Generalizable AI-Generated Image Detection"**

*Zijie Cao, Weijie Tu, Yao Xiao, Weijian Deng, Weiyan Chen, Liang Lin, Pengxu Wei*

Accepted by **ICML 2026** 


## Abstract
Detecting AI-generated images (AIGI) remains challenging because detectors often fail to generalize to unseen generators. Although existing methods are trained on large datasets, their performance still degrades when generation settings change, indicating that data scale alone is insufficient and that limited coverage of generative variations during training is a key factor.
Studies on generative model editing show that small changes in internal representations can produce diverse and meaningful image variations, many of which are not explored under standard sampling.
Leveraging this insight, we propose PROBE (Probing Robustness via Boundary Exploration), a framework that improves detector generalization by actively exploring challenging regions of the generative process. Instead of treating the generator as a fixed data source, PROBE uses the detector as a critic to steer the generator through manifold-level modifications, producing realistic samples that are difficult to classify. 
These samples expose failure cases that are uncommon under standard data sampling strategies and are used to refine the detector.
Experimental results across multiple benchmarks indicate that PROBE enhances generalization to unseen generators, resulting in more generalizable AIGI detection performance.

## Intuition
![Intuition](assets/intuition.png)

## Framework
![Framework](assets/framework.png)

## Main Experiments
![Main_exp](assets/main_res.png)

## Code Structure

The repository is organized into three parts:

```text
PROBE-AIGI-Detection/
├── inference/               Released detector evaluation code
├── detector_training/       Detector fine-tuning with ordinary and PROBE samples
├── boundary_exploration/    Detector-supervised generator fine-tuning
├── assets/                  Paper figures
├── requirements.txt         Combined dependencies
└── README.md
```

- [Inference](inference/README.md): evaluate ResNet50 and DINO checkpoints.
- [Detector training](detector_training/README.md): train ResNet50 or DINO on ordinary and pre-generated adversarial samples.
- [Boundary exploration](boundary_exploration/README.md): fine-tune SD 1.x / SD 2.x or SD 3.5 Medium with a frozen detector as the critic.

The exploration stage produces challenging images for detector training; the resulting detector can then be evaluated with the inference code. Each part keeps its own source implementations and working directory.

## Setup

Use Python 3.10. From the repository root:

```bash
python -m pip install -r requirements.txt
```

Each part also has its own `requirements.txt` for installing only that part. Optional contrastive detector training requires `pytorch-metric-learning`; optional exploration flags may require `bitsandbytes` or `xformers`.

The commands below start from the repository root. Model checkpoints and image datasets are prepared separately.

## 1. Inference

Image files must be directly inside the supplied directories. Real-image paths must contain `real`; fake-image paths must not contain `real`.

**PROBE-ResNet50**

```bash
python inference/evaluate_resnet.py \
  --root_list /path/to/real_images /path/to/fake_images \
  --ckpt /path/to/resnet_checkpoint.pth \
  --batch_size 8 \
  --crop_size 224 \
  --output_path results_resnet.txt
```

**PROBE-DINOv2**

```bash
python inference/evaluate_dino.py \
  --root_list /path/to/real_images /path/to/fake_images \
  --ckpt /path/to/dino_checkpoint.pth \
  --backbone_path facebook/dinov2-with-registers-large \
  --batch_size 8 \
  --crop_size 336 \
  --output_path results_dino.txt
```


## 2. Detector Training

Prepare separate training and validation directories containing real, ordinary fake and pre-generated PROBE/adversarial images. 

The original path-based labels are retained: `real` maps to class 0, and other paths map to class 1.

```bash
cd detector_training
python train_w_adv.py \
  --detector_name dino \
  --detector_head linear \
  --backbone_path facebook/dinov2-with-registers-large \
  --checkpoint /path/to/initial_dino_checkpoint.pth \
  --train_normal_root_list /path/to/train/real /path/to/train/fake \
  --train_adv_root_list /path/to/train/adv /path/to/train/real \
  --val_normal_root_list /path/to/val/real /path/to/val/fake \
  --val_adv_root_list /path/to/val/adv \
  --output_dir outputs/dino \
  --train_filter
cd ..
```

For ResNet50, use `--detector_name resnet50` with a matching checkpoint and omit `--backbone_path`. 

Checkpoints, training logs and TensorBoard events are saved under the selected output directory. Optional six-benchmark validation is available through `--benchmark_root`; see the module README.

## 3. Boundary Exploration

Provide a detector checkpoint containing `model_state_dict`. The current exploration configurations use linear detector heads. For example, fine-tune SD 3.5 Medium using a ResNet critic:

```bash
cd boundary_exploration/training_and_inference
export PROBE_DETECTOR_CHECKPOINT=/path/to/resnet_checkpoint.pth
accelerate launch --config_file accelerate_cfg/two_gpu_fp16.yaml \
  train_scripts/train_drtune_only_aigi_detector_sd3m.py \
  --config configs/resnet_sd35.py
cd ../..
```

Use `train_drtune_only_aigi_detector.py` for SD 1.x / SD 2.x. Configuration variants and model/checkpoint overrides are described in the [boundary exploration README](boundary_exploration/README.md).

For a DINO critic trained by the detector-training module, select its matching backbone and non-CLS-token pooling:

```bash
export PROBE_DETECTOR_CHECKPOINT=/path/to/trained_dino_checkpoint.pth
export PROBE_DETECTOR_BACKBONE=facebook/dinov2-with-registers-large
export PROBE_DETECTOR_POOLING=patch_mean
```

Then run the SD3 script with `configs/dino_sd35.py`, or the SD1.x/2.x script with the corresponding DINO configuration. Omit the pooling override to retain the original CLS-based critic behavior. Intermediate images are written below `boundary_exploration/training_and_inference/outputs/images/`; these images can be supplied to detector training through `--train_adv_root_list`.

### SD3 Prompt Embeddings

The exploration module includes 9,976 COCO prompts, an embedding index and seven validation embeddings. The full training embedding cache is generated locally:

```bash
cd boundary_exploration/training_and_inference
python inference_scripts/sd3_prompt_preencode_batch.py \
  --model_path stabilityai/stable-diffusion-3.5-medium \
  --input_json assets/prompts/mscoco_val2014_10k.json \
  --output_dir assets/embeddings/coco \
  --output_json assets/prompts/mscoco_val2014_10k_prompt_embeds_index.json
cd ../..
```

Use the same base model for preencoding and generator fine-tuning. Index paths resolve beside the index file.

## Code Release

- [x] Inference/evaluation code and released detector weight links.
- [x] Detector fine-tuning code.
- [x] Boundary exploration code.

## Model Weights

We release the following detector checkpoints fine-tuned with PROBE:

| Model | Backbone | Training Data | Avg. bAcc (7 benchmarks) |
|-------|----------|---------------|--------------------------|
| PROBE-ResNet50 | ResNet-50 | GenImage SD 1.4 + PROBE samples | 78.1% |
| PROBE-DINOv2 | DINOv2 | Reconstruction Training Set + PROBE samples | 93.9% |

You can find checkpoints in [https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection](https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection).


## Dataset
- We have released the images generated by the original SD1.5 and SD1.5-Realistic-Vision, which were used in the experiments for Figure 5. ([https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection](https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection))




## Evaluation Benchmarks

The models are evaluated on seven benchmarks covering both in-house and in-the-wild scenarios. We are grateful to these authors for making this valuable data available as open source.

| Benchmark | Paper | Link |
|---------|-------|------|
| **GenImage** | *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Images* | [Download](https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS) |
| **Synthbuster** | *Synthbuster: Towards Detection of Diffusion Model Generated Images* | [Download](https://www.veraai.eu/posts/dataset-synthbuster-towards-detection-of-diffusion-model-generated-images) |
| **AIGI-Quality-Paradox** | *AIGI-Quality-Paradox* | [Download](https://github.com/Coxy7/AIGI-Detection-Quality-Paradox) |
| **Chameleon** | *A Sanity Check for AI-generated Image Detection* | [Download](https://github.com/shilinyan99/AIDE) |
| **SynthWildX** | *Raising the Bar of AI-generated Image Detection with CLIP* | [Download](https://github.com/grip-unina/ClipBased-SyntheticImageDetection/tree/main/data/synthwildx) |
| **WildRF** | *Real-Time Deepfake Detection in the Real-World* | [Download](https://drive.google.com/file/d/1A0xoL44Yg68ixd-FuIJn2VC4vdZ6M2gn/view) |
| **AIGI-Bench** | *Is Artificial Intelligence Generated Image Detection a Solved Problem?* | [Download](https://github.com/HorizonTEL/AIGIBench) |

## Citation

```bibtex
@inproceedings{cao2026probe,
  title={Where Detectors Fail: Probing Generative Space for Generalizable AI-Generated Image Detection},
  author={Cao, Zijie and Tu, Weijie and Xiao, Yao and Deng, Weijian and Chen, Weiyan and Lin, Liang and Wei, Pengxu},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

## Acknowledgments

Boundary exploration builds on [SPO](https://github.com/RockeyCoss/SPO). Additional source references and existing notices are retained in the [boundary exploration README](boundary_exploration/README.md).
