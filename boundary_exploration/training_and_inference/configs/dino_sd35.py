import os
import ml_collections
from configs.basic_config import basic_config, ASSET_DIR, OUTPUT_DIR, WEIGHT_DIR


def get_config():
    return exp_config()


def exp_config():
    config = basic_config()

    ###### Model Setting ######
    config.pretrained.model = os.environ.get("PROBE_SD35_MODEL", "stabilityai/stable-diffusion-3.5-medium")
    config.use_lora = True
    config.lora_rank = 64
    # SD3.5M transformer 的 LoRA 目标模块可按需调整
    config.lora_target_modules = [  "attn.to_k", 
                                    "attn.to_q", 
                                    "attn.to_v", 
                                    "attn.to_out.0",
                                    "attn.add_k_proj",
                                    "attn.add_q_proj",
                                    "attn.add_v_proj",
                                    "attn.to_add_out",
                                 ]

    ###### Dataset ######
    config.dataset_cfg = dict(
        type="PreEncodedPromptDataset",
        index_json_path=os.environ.get("PROBE_PROMPT_INDEX", os.path.join(ASSET_DIR, "prompts", "mscoco_val2014_10k_prompt_embeds_index.json")),
        caption_key="prompt",
    )

    ###### Aigi Detector ######
    aigi_detector = "dino"
    config.aigi_detector_weight = 1.0
    config.aigi_detector_func_cfg = dict(
        type=f"aigi_detector_preference_model_func",
        aigi_detector=f"{aigi_detector}",
        backbone_path=os.environ.get("PROBE_DETECTOR_BACKBONE", "facebook/dinov3-vitl16-pretrain-lvd1689m"),
        feature_pooling=os.environ.get("PROBE_DETECTOR_POOLING", "cls"),
        aigi_detector_path=os.environ.get("PROBE_DETECTOR_CHECKPOINT", os.path.join(WEIGHT_DIR, "dino.pth"))
    )
    
    ###### perceptual loss ######
    config.perceptual_loss_weight = 1.0


    ##### intermediate image save path #####
    config.img_save_path = os.path.join(OUTPUT_DIR, "images", "dino_sd35")
    
    
    ###### logging ######
    # total_batch_size: 4 * 4 * 4
    config.wandb_project_name = "drtune_cfg_ablation_hyperparams"
    config.logdir = OUTPUT_DIR
    config.run_name = f"{config.wandb_project_name}-{aigi_detector}-1-bfree-sd35-dinov3-l" # experiment name under a project (wandb_project_name) in swanlab.
    config.save_interval = 100
    
    ###### Training ######
    config.train.train_batch_size = 1
    config.sample.sample_batch_size = 3
    config.resume_from = None
    config.num_epochs = 3
    config.pipeline_num_inference_steps = 28
    config.train.learning_rate = 2e-5
    config.train.gradient_accumulation_steps = 4
    config.resolution = 512
    
    ###### drtune ######
    # config.drtune = drtune = ml_collections.ConfigDict()
    # drtune.K = 3 # number of training time steps (denoisign time steps)
    # drtune.T = 35 # Total number of denoising steps used during finetuning.
    # drtune.M = 5 # Maximal early stop step m.
    config.drtune = drtune = ml_collections.ConfigDict()
    drtune.K = 4 # number of training time steps (denoisign time steps)
    drtune.T = 28 # Total number of denoising steps used during finetuning.
    drtune.M = 4 # Maximal early stop step m.
    
    #### validation ####
    config.eval_interval = 20
    config.validation_prompts = [
        {'prompt': 'a cat.',    'prompt_embedding_path':os.path.join(ASSET_DIR, "val", "prompt_00000000.pt")},
        {'prompt': 'a dog.',    'prompt_embedding_path':os.path.join(ASSET_DIR, "val", "prompt_00000001.pt")},
        {'prompt': 'a horse.',    'prompt_embedding_path':os.path.join(ASSET_DIR, "val", "prompt_00000002.pt")},
        {'prompt': 'a woman.',    'prompt_embedding_path':os.path.join(ASSET_DIR, "val", "prompt_00000003.pt")},
        {'prompt': 'a house.',    'prompt_embedding_path':os.path.join(ASSET_DIR, "val", "prompt_00000004.pt")},
        ]
    config.num_validation_images = 1

    return config