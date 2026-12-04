from functools import partial
import os
import os.path as osp
import sys

# Add the project directory to the Python path to simplify imports without manually setting PYTHONPATH.
current_dir = osp.dirname(osp.abspath(__file__))  # train_scripts
parent_dir = osp.abspath(osp.join(current_dir, ".."))  # training_and_inference
sys.path.insert(0, parent_dir)
grandparent_dir = osp.abspath(osp.join(current_dir, "..", ".."))  # SPO
sys.path.insert(0, grandparent_dir)

import copy
import contextlib
import math
import json

import tqdm
import random
import torch
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import swanlab

from absl import app, flags
from ml_collections import config_flags
from mmengine.config import Config
from accelerate import Accelerator
from accelerate.utils import set_seed, ProjectConfiguration, broadcast
from accelerate.logging import get_logger
from diffusers import (
    StableDiffusion3Pipeline,
    FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel,
)
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers, convert_unet_state_dict_to_peft
tqdm = partial(tqdm.tqdm, dynamic_ncols=True)
from peft import LoraConfig
from peft.utils import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from spo.preference_models import get_preference_model_func
from spo.datasets import build_dataset
from spo.utils import (
    huggingface_cache_dir,
)

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file(
    "config",
    "configs/resnet_sd35.py",
    "Training configuration."
)

logger = get_logger(__name__)
TRANSFORMER_CKPT_NAME = "transformer"


def load_prompt_embeds_batch(embedding_paths, device, dtype):
    prompt_embeds_list = []
    negative_prompt_embeds_list = []
    pooled_prompt_embeds_list = []
    negative_pooled_prompt_embeds_list = []

    for path in embedding_paths:
        payload = torch.load(path, map_location="cpu")
        prompt_embeds_list.append(payload["prompt_embeds"])
        negative_prompt_embeds_list.append(payload["negative_prompt_embeds"])
        if payload.get("pooled_prompt_embeds") is not None:
            pooled_prompt_embeds_list.append(payload["pooled_prompt_embeds"])
        if payload.get("negative_pooled_prompt_embeds") is not None:
            negative_pooled_prompt_embeds_list.append(payload["negative_pooled_prompt_embeds"])

    prompt_embeds = torch.cat(prompt_embeds_list, dim=0).to(device=device, dtype=dtype)
    negative_prompt_embeds = torch.cat(negative_prompt_embeds_list, dim=0).to(device=device, dtype=dtype)

    pooled_prompt_embeds = None
    negative_pooled_prompt_embeds = None
    if len(pooled_prompt_embeds_list) == len(embedding_paths):
        pooled_prompt_embeds = torch.cat(pooled_prompt_embeds_list, dim=0).to(device=device, dtype=dtype)
    if len(negative_pooled_prompt_embeds_list) == len(embedding_paths):
        negative_pooled_prompt_embeds = torch.cat(negative_pooled_prompt_embeds_list, dim=0).to(device=device, dtype=dtype)

    return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds


def main(_):
    config = FLAGS.config
    config = Config(config.to_dict())

    if config.resume_from:
        config.resume_from = os.path.normpath(os.path.expanduser(config.resume_from))
        if "checkpoint_" not in os.path.basename(config.resume_from):
            checkpoints = list(filter(lambda x: "checkpoint_" in x, os.listdir(config.resume_from)))
            if len(checkpoints) == 0:
                raise ValueError(f"No checkpoints found in {config.resume_from}")
            config.resume_from = os.path.join(
                config.resume_from,
                sorted(checkpoints, key=lambda x: int(x.split("_")[-1]))[-1],
            )

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=False,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        log_with="swanlab" if not getattr(config, 'debug', False) else None,
        project_config=accelerator_config,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
    )
    if accelerator.is_main_process:
        if not getattr(config, 'debug', False):
            accelerator.init_trackers(
                project_name=config.wandb_project_name,
                config=config,
                init_kwargs={"swanlab": {
                    "name": config.run_name,
                    "entity": config.wandb_entity_name
                }}
            )
        os.makedirs(os.path.join(config.logdir, config.run_name), exist_ok=True)
        with open(os.path.join(config.logdir, config.run_name, "exp_config.py"), "w") as f:
            f.write(config.pretty_text)
    logger.info(f"\n{config.pretty_text}")

    set_seed(config.seed, device_specific=True)

    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    # SD3.5M pipeline
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        config.pretrained.model,
        torch_dtype=inference_dtype,
        cache_dir=huggingface_cache_dir,
    )
    if config.use_xformers:
        pipeline.enable_xformers_memory_efficient_attention()
    pipeline.safety_checker = None
    pipeline.set_progress_bar_config(
        position=2,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Sampling Timestep",
        dynamic_ncols=True,
    )

    pipeline.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipeline.scheduler.config)

    if hasattr(config, 'aigi_detector_func_cfg'):
        aigi_detector_fn = get_preference_model_func(config.aigi_detector_func_cfg, accelerator.device)

    # move modules (彻底删除 text_encoders 释放内存，因为我们全部使用预先计算好的 embeddings)
    pipeline.vae.to(accelerator.device, dtype=inference_dtype)
    del pipeline.text_encoder
    del pipeline.text_encoder_2
    del pipeline.text_encoder_3
    pipeline.text_encoder = None
    pipeline.text_encoder_2 = None
    pipeline.text_encoder_3 = None
    
    pipeline.to(accelerator.device)

    transformer = pipeline.transformer
    if config.use_checkpointing:
        transformer.enable_gradient_checkpointing()

    if config.use_lora:
        transformer.to(accelerator.device, dtype=inference_dtype)
        transformer.requires_grad_(False)
    else:
        transformer.requires_grad_(True)

    # LoRA
    if hasattr(config, 'lora_weights_path') and config.lora_weights_path:
        pipeline.load_lora_weights(config.lora_weights_path, adapter_name="lora_weights")
        pipeline.set_adapters(["lora_weights"])
        print(f'Loaded existing LoRA weights from {config.lora_weights_path}\n')
    else:
        lora_target_modules = getattr(config, "lora_target_modules", ["attn.to_k", 
                                                                      "attn.to_q", 
                                                                      "attn.to_v", 
                                                                      "attn.to_out.0",
                                                                      "attn.add_k_proj",
                                                                      "attn.add_q_proj",
                                                                      "attn.add_v_proj",
                                                                      "attn.to_add_out",
                                                                      ])
        transformer_lora_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_rank,
            init_lora_weights="gaussian",
            target_modules=lora_target_modules,
        )
        transformer.add_adapter(transformer_lora_config)
        print(f'Initialized new LoRA configuration with rank {config.lora_rank}\n')

    # Memory Optimization: Cast all non-trainable transformer parameters to inference_dtype (fp16/bf16),
    # while keeping trainable LoRA parameters in float32 for stable training.
    if config.use_lora:
        transformer.to(inference_dtype)
        for name, param in transformer.named_parameters():
            if "lora" in name:
                param.data = param.data.to(torch.float32)

    # frozen gt pipeline
    gt_pipeline = StableDiffusion3Pipeline.from_pretrained(
        config.pretrained.model,
        torch_dtype=inference_dtype,
        cache_dir=huggingface_cache_dir,
    )
    if config.use_xformers:
        gt_pipeline.enable_xformers_memory_efficient_attention()
    gt_pipeline.safety_checker = None
    gt_pipeline.scheduler = FlowMatchEulerDiscreteScheduler.from_config(gt_pipeline.scheduler.config)
    gt_pipeline.to(accelerator.device, dtype=inference_dtype)
    gt_pipeline.transformer.requires_grad_(False)
    gt_pipeline.transformer.eval()
    gt_pipeline.set_progress_bar_config(
        position=2,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Sampling Timestep",
        dynamic_ncols=True,
    )

    from aigi_detector_training.vgg_loss import PerceptualLoss
    perceputal_loss_fn = PerceptualLoss(layer_weights={'conv5_4': 1.},
                                        perceptual_weight=1.0,
                                        ).to(accelerator.device)

    if accelerator.mixed_precision == "fp16":
        cast_training_params(transformer, dtype=torch.float32)
        cast_training_params(gt_pipeline.transformer, dtype=torch.float32)

    # set up diffusers-friendly checkpoint saving with Accelerate
    def save_model_hook(models, weights, output_dir):
        assert len(models) == 1
        if isinstance(models[0], type(accelerator.unwrap_model(transformer))):
            if config.use_lora:
                transformer_lora_layers_to_save = convert_state_dict_to_diffusers(
                    get_peft_model_state_dict(models[0], adapter_name="lora_weights" if hasattr(config, 'lora_weights_path') else "default")
                )
                StableDiffusion3Pipeline.save_lora_weights(
                    output_dir,
                    transformer_lora_layers=transformer_lora_layers_to_save,
                )
                logger.info(f"saved lora weights to {output_dir}")
            else:
                models[0].save_pretrained(os.path.join(output_dir, TRANSFORMER_CKPT_NAME))
                logger.info(f"saved weights to {os.path.join(output_dir, TRANSFORMER_CKPT_NAME)}")
        else:
            raise ValueError(f"Unknown model type {type(models[0])}")
        weights.pop()

    def load_model_hook(models, input_dir):
        assert len(models) == 1
        if isinstance(models[0], type(accelerator.unwrap_model(transformer))):
            if config.use_lora:
                lora_state_dict, network_alphas = StableDiffusion3Pipeline.lora_state_dict(input_dir)
                transformer_state_dict = {f'{k.replace("transformer.", "")}': v for k, v in lora_state_dict.items() if k.startswith("transformer.")}
                transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
                incompatible_keys = set_peft_model_state_dict(models[0], transformer_state_dict, adapter_name="default")
                if incompatible_keys is not None:
                    unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                    if unexpected_keys:
                        logger.warning(
                            f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                            f" {unexpected_keys}. "
                        )
                if accelerator.mixed_precision == "fp16":
                    cast_training_params([models[0]], dtype=torch.float32)
                logger.info(f"loaded lora weights from {input_dir}")
            else:
                load_model = SD3Transformer2DModel.from_pretrained(input_dir, subfolder=TRANSFORMER_CKPT_NAME)
                models[0].register_to_config(**load_model.config)
                models[0].load_state_dict(load_model.state_dict())
                logger.info(f"loaded weights from {input_dir}")
                del load_model
        else:
            raise ValueError(f"Unknown model type {type(models[0])}")
        models.pop()

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # optimizer
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_para = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    optimizer = optimizer_cls(
        trainable_para,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    prompt_dataset = build_dataset(config.dataset_cfg)
    collate_fn = prompt_dataset.collate_fn

    data_loader = torch.utils.data.DataLoader(
        prompt_dataset,
        collate_fn=collate_fn,
        batch_size=config.sample.sample_batch_size,
        num_workers=config.dataloader_num_workers,
        shuffle=config.dataloader_shuffle,
        pin_memory=config.dataloader_pin_memory,
        drop_last=config.dataloader_drop_last,
    )

    autocast = accelerator.autocast


    transformer, optimizer, data_loader = accelerator.prepare(transformer, optimizer, data_loader)
    pipeline.transformer = transformer

    total_train_batch_size = (
        config.train.train_batch_size * accelerator.num_processes * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {config.num_epochs}")
    logger.info(f"  Sampling batch size per device = {config.sample.sample_batch_size}")
    logger.info(f"  Training batch size per device = {config.train.train_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}")
    logger.info(f"  Do Classifier Free Guidance = {config.train.cfg}")
    if hasattr(config, 'aigi_detector_func_cfg'):
        logger.info(f"  Aigi Detector Weight: {config.aigi_detector_weight}")
        logger.info(f"  Aigi Detector: {config.aigi_detector_func_cfg.aigi_detector}")
        logger.info(f"  Aigi Detector Path: {config.aigi_detector_func_cfg.aigi_detector_path}")
    logger.info("")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")

    if config.resume_from:
        logger.info(f"Resuming from {config.resume_from}")
        accelerator.load_state(config.resume_from)
        first_epoch = int(config.resume_from.split("_")[-1]) + 1
        with open(os.path.join(config.resume_from, "global_step.json"), "r") as f:
            global_step = json.load(f)["global_step"]
    else:
        first_epoch = 0
        global_step = 0

    aigi_detector_weight = config.aigi_detector_weight if hasattr(config, 'aigi_detector_weight') else 0.0

    for epoch in tqdm(
        range(first_epoch, config.num_epochs),
        total=config.num_epochs,
        initial=first_epoch,
        disable=not accelerator.is_local_main_process,
        desc="Epoch",
        position=0,
    ):
        train_scores, train_backward_loss = 0.0, 0.0
        detector_train_scores, detector_train_loss, perceptual_train_loss, style_train_loss = 0, 0, 0, 0
        if hasattr(config, "aigi_detector_func_cfg"):
            train_aigi_detector_scores = 0.0

        data_loader_process_bar = tqdm(
            enumerate(data_loader),
            total=len(data_loader),
            disable=not accelerator.is_local_main_process,
            desc="Batch",
            position=1,
        )
        for dataset_batch_idx, batch in data_loader_process_bar:
            pipeline.transformer.train()

            # drtune parameters
            K = config.drtune.K
            T = config.drtune.T
            M = config.drtune.M
            interval = T // K
            
            if accelerator.is_main_process:
                s = random.randint(0, T - K * interval - 1) if T % K != 0 else random.randint(0, T - (K-1) * interval - 1)
                t_min = random.randint(1, M)
                sync_tensors = torch.tensor([s, t_min], dtype=torch.long, device=accelerator.device)
            else:
                sync_tensors = torch.tensor([0, 0], dtype=torch.long, device=accelerator.device)
            
            sync_tensors = broadcast(sync_tensors)
            s = sync_tensors[0].item()
            t_min = sync_tensors[1].item()
            
            train_timestep_indices = [s + i * interval for i in range(0, K)]

            # pipeline call params
            callback_steps, num_images_per_prompt = 1, 1
            guidance_rescale = 0.0
            eta = config.train.eta
            guidance_scale = config.train.guidance_scale
            num_inference_steps = config.drtune.T
            do_classifier_free_guidance = config.train.cfg

            prompts = batch["prompts"]
            batch_size = len(prompts)
            device = accelerator.device

            if "embedding_paths" not in batch:
                raise KeyError("batch missing 'embedding_paths' for pre-encoded prompts")

            prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = load_prompt_embeds_batch(
                batch["embedding_paths"], device, dtype=inference_dtype
            )

            if do_classifier_free_guidance:
                prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
                if pooled_prompt_embeds is not None:
                    pooled_prompt_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds])

            # timesteps
            pipeline.scheduler.set_timesteps(num_inference_steps, device=device)
            gt_pipeline.scheduler.set_timesteps(num_inference_steps, device=device)
            timesteps = pipeline.scheduler.timesteps.to(device)
            pipeline.scheduler.timesteps = timesteps
            gt_pipeline.scheduler.timesteps = timesteps

            # latents
            transformer_cfg = accelerator.unwrap_model(pipeline.transformer)
            num_channels_latents = transformer_cfg.in_channels
            
            # Allow custom resolution via config, fallback to model's default sample_size * vae_scale_factor
            if hasattr(config, "resolution"):
                height = config.resolution
                width = config.resolution
            else:
                height = transformer_cfg.sample_size * pipeline.vae_scale_factor
                width = transformer_cfg.sample_size * pipeline.vae_scale_factor
                
            latents = pipeline.prepare_latents(
                batch_size=batch_size * num_images_per_prompt,
                num_channels_latents=num_channels_latents,
                height=height,
                width=width,
                dtype=prompt_embeds.dtype,
                device=device,
                generator=None,
                latents=None,
            )
            gt_latents = latents.clone()

            extra_step_kwargs = {}
            num_warmup_steps = len(timesteps) - num_inference_steps * pipeline.scheduler.order

            with accelerator.accumulate(pipeline.transformer):
                with autocast():
                    set_seed(config.seed, device_specific=True)
                    with pipeline.progress_bar(total=num_inference_steps) as progress_bar:
                        for i, t in enumerate(timesteps):
                            t = t.unsqueeze(0).to(latents.device)
                            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                            noise_pred = pipeline.transformer(
                                hidden_states=latent_model_input,
                                timestep=t,
                                encoder_hidden_states=prompt_embeds,
                                pooled_projections=pooled_prompt_embeds,
                                return_dict=False,
                            )[0]

                            if do_classifier_free_guidance:
                                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

                            if i not in train_timestep_indices:
                                noise_pred = noise_pred.detach()

                            # Compute pred_original_sample manually for Flow Matching (x_0 = x_t - t * v)
                            # t is [batch_size], need to expand to match latents [batch_size, channels, h, w]
                            # However, SD3 Flow Matching scheduler uses a specific scale schedule (sigmas)
                            # The velocity `noise_pred` points from noise to data.
                            # So data = sample - sigma * velocity. We use the current timestep divided by 1000 as sigma proxy for Euler
                            # To be completely aligned with Flow Match diffusers implementation:
                            sigma = t / 1000.0
                            while len(sigma.shape) < len(latents.shape):
                                sigma = sigma.unsqueeze(-1)
                            pred_original_sample = latents - sigma * noise_pred

                            step_output = pipeline.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=True)
                            latents = step_output.prev_sample

                            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % pipeline.scheduler.order == 0):
                                progress_bar.update()

                            if num_inference_steps - i == t_min:
                                break

                    set_seed(config.seed, device_specific=True)
                    with torch.no_grad():
                        with gt_pipeline.progress_bar(total=num_inference_steps) as progress_bar:
                            for i, t in enumerate(timesteps):
                                t = t.unsqueeze(0).to(latents.device)
                                latent_model_input = torch.cat([gt_latents] * 2) if do_classifier_free_guidance else gt_latents
                                noise_pred = gt_pipeline.transformer(
                                    hidden_states=latent_model_input,
                                    timestep=t,
                                    encoder_hidden_states=prompt_embeds,
                                    pooled_projections=pooled_prompt_embeds,
                                    return_dict=False,
                                )[0]

                                if do_classifier_free_guidance:
                                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                                
                                sigma = t / 1000.0
                                while len(sigma.shape) < len(gt_latents.shape):
                                    sigma = sigma.unsqueeze(-1)
                                gt_pred_original_sample = gt_latents - sigma * noise_pred

                                step_output = gt_pipeline.scheduler.step(noise_pred, t, gt_latents, **extra_step_kwargs, return_dict=True)
                                gt_latents = step_output.prev_sample

                                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % gt_pipeline.scheduler.order == 0):
                                    progress_bar.update()

                                if num_inference_steps - i == t_min:
                                    break

                pred_original_sample = pred_original_sample / pipeline.vae.config.scaling_factor
                pred_x0 = pipeline.vae.decode(pred_original_sample.to(pipeline.vae.dtype)).sample

                with torch.no_grad():
                    gt_pred_original_sample = gt_pred_original_sample / gt_pipeline.vae.config.scaling_factor
                    gt_pred_x0 = gt_pipeline.vae.decode(gt_pred_original_sample.to(gt_pipeline.vae.dtype)).sample

                aigi_detector_losses, aigi_detector_scores = aigi_detector_fn(pred_x0, None)
                aigi_detector_scores = aigi_detector_scores.to(accelerator.device)
                aigi_detector_losses = aigi_detector_losses.to(accelerator.device)

                aigi_detector_scores_mean = aigi_detector_scores.mean()
                detector_scores = aigi_detector_scores_mean

                pred_x0 = (pred_x0 / 2 + 0.5).clamp(0, 1).float()
                gt_pred_x0 = (gt_pred_x0 / 2 + 0.5).clamp(0, 1).float()
                if hasattr(config, "perceptual_loss_weight"):
                    perceptual_losses, style_losses = perceputal_loss_fn(pred_x0, gt_pred_x0)
                    if style_losses is None:
                        backward_loss = aigi_detector_weight * aigi_detector_losses + config.perceptual_loss_weight * perceptual_losses
                    else:
                        backward_loss = aigi_detector_weight * aigi_detector_losses + config.perceptual_loss_weight * perceptual_losses + config.perceptual_loss_weight * style_losses
                else:
                    backward_loss = aigi_detector_weight * aigi_detector_losses

                backward_loss = backward_loss.mean()

                if hasattr(config, "img_save_path"):
                    rank = accelerator.process_index
                    if accelerator.is_main_process:
                        os.makedirs(config['img_save_path'], exist_ok=True)
                    accelerator.wait_for_everyone()

                    for batch_idx in range(pred_x0.shape[0]):
                        pred_img = pred_x0[batch_idx].permute(1, 2, 0).detach().cpu().numpy()
                        pred_img = (pred_img * 255).astype(np.uint8)
                        pred_img = Image.fromarray(pred_img)
                        if len(aigi_detector_scores.shape) == 0:
                            aigi_detector_scores = aigi_detector_scores.unsqueeze(0)
                        elif len(aigi_detector_scores.shape) > 1:
                            aigi_detector_scores = aigi_detector_scores.flatten()
                        score = aigi_detector_scores[batch_idx].item()
                        filename = f"epoch{epoch}_rank{rank}_{dataset_batch_idx}_{i}_{batch_idx}_score{score:.4f}.png"
                        pred_img.save(os.path.join(config['img_save_path'], filename))

                avg_detector_scores = accelerator.reduce(detector_scores.detach(), reduction="mean")
                avg_detector_loss = accelerator.reduce(aigi_detector_losses.detach().mean(), reduction="mean")
                detector_train_scores += avg_detector_scores.item() / accelerator.gradient_accumulation_steps
                detector_train_loss += avg_detector_loss.item() / accelerator.gradient_accumulation_steps

                if hasattr(config, "perceptual_loss_weight"):
                    avg_perceptual_loss = accelerator.reduce(perceptual_losses.detach().mean(), reduction="mean")
                    perceptual_train_loss += avg_perceptual_loss.item() / accelerator.gradient_accumulation_steps
                    if style_losses is not None:
                        avg_style_loss = accelerator.reduce(style_losses.detach().mean(), reduction="mean")
                        style_train_loss += avg_style_loss.item() / accelerator.gradient_accumulation_steps

                avg_backward_loss = accelerator.reduce(backward_loss.detach().mean(), reduction="mean")
                train_backward_loss += avg_backward_loss.item() / accelerator.gradient_accumulation_steps

                accelerator.backward(backward_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_para, config.train.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                info = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "detector_train_scores": detector_train_scores,
                    "perceptual_train_loss": perceptual_train_loss,
                    "style_train_loss": style_train_loss,
                    "detector_train_loss": detector_train_loss,
                    "train_backward_loss": train_backward_loss,
                    "lr": optimizer.param_groups[0]['lr'],
                }

                accelerator.log(info, step=global_step)
                global_step += 1
                train_scores, train_backward_loss = 0.0, 0.0
                detector_train_scores, detector_train_loss, perceptual_train_loss, style_train_loss = 0.0, 0.0, 0.0, 0.0

            if accelerator.is_main_process:
                if (global_step + 1) % config.save_interval == 0:
                    accelerator.save_state(os.path.join(config.logdir, config.run_name, f'checkpoint_{global_step}'))
                    with open(os.path.join(config.logdir, config.run_name, f'checkpoint_{global_step}', 'global_step.json'), 'w') as f:
                        json.dump({'global_step': global_step}, f)

                if (global_step + 1) % config.eval_interval == 0 and config.validation_prompts is not None:
                    prompt_info = f"Running validation... \n Generating {config.num_validation_images} images with prompt:\n"
                    for prompt_dict in config.validation_prompts:
                        prompt_info = prompt_info + prompt_dict.get('prompt', 'Unknown') + '\n'

                    logger.info(prompt_info)
                    pipeline.transformer.eval()
                    generator = torch.Generator(device=accelerator.device).manual_seed(config.seed) if config.seed else None

                    image_logs = []
                    for idx, validation_dict in enumerate(config.validation_prompts):
                        validation_prompt = validation_dict.get('prompt', 'Unknown')
                        validation_embed_path = validation_dict.get('prompt_embedding_path')
                        
                        if not validation_embed_path or not os.path.exists(validation_embed_path):
                            logger.warning(f"Validation embedding path not found: {validation_embed_path}. Skipping.")
                            continue

                        with torch.no_grad():
                            prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = load_prompt_embeds_batch(
                                [validation_embed_path], accelerator.device, dtype=inference_dtype
                            )

                        # Uncomment or keep this if you still need classifier free guidance dimensions concatenated before passing to pipeline
                        # Though pipeline typically does this itself if we pass negative_* arguments, diffusers SD3 pipeline needs them separate.
                        # Wait, diffusers SD3 Pipeline handles CFG internally, so we should NOT concat here manually for pipeline calls!
                        # We just pass the raw unconcatenated embeddings to pipeline().

                        # Unwrap the transformer from DDP wrapper to let the pipeline access its attributes correctly
                        pipeline.transformer = accelerator.unwrap_model(pipeline.transformer)

                        with torch.cuda.amp.autocast():
                            # For validation images, match the resolution of training config if provided
                            val_height = config.resolution if hasattr(config, "resolution") else None
                            val_width = config.resolution if hasattr(config, "resolution") else None
                            
                            images = [
                                pipeline(
                                    prompt_embeds=prompt_embeds,
                                    negative_prompt_embeds=negative_prompt_embeds,
                                    pooled_prompt_embeds=pooled_prompt_embeds,
                                    negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
                                    num_inference_steps=config.pipeline_num_inference_steps,
                                    generator=generator,
                                    guidance_scale=config.sample.guidance_scale,
                                    height=val_height,
                                    width=val_width,
                                ).images[0]
                                for _ in range(config.num_validation_images)
                            ]
                        
                        # Re-attach the DDP wrapped transformer back for the next training steps
                        pipeline.transformer = transformer
                        
                        image_logs.append(
                            {
                                "images": images,
                                "prompts": validation_prompt,
                            }
                        )

                    for tracker in accelerator.trackers:
                        if tracker.name == "swanlab":
                            formatted_images = []
                            for log in image_logs:
                                images = log["images"]
                                validation_prompt = log["prompts"]
                                for idx, image in enumerate(images):
                                    image = swanlab.Image(image, caption=validation_prompt)
                                    formatted_images.append(image)
                            tracker.log({"validation": formatted_images}, step=global_step)

                    pipeline.transformer.train()
                    torch.cuda.empty_cache()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        transformer = accelerator.unwrap_model(transformer)
        transformer_lora_state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(transformer))
        StableDiffusion3Pipeline.save_lora_weights(
            save_directory=os.path.join(config.logdir, config.run_name),
            transformer_lora_layers=transformer_lora_state_dict,
        )

    accelerator.end_training()


if __name__ == "__main__":
    app.run(main)
