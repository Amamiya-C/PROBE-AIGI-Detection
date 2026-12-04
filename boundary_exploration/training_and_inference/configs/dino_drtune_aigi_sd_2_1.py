import os
import ml_collections
from configs.basic_config import basic_config, ASSET_DIR, OUTPUT_DIR, WEIGHT_DIR


iter = 1
type = "newstart"  # "new" or "continue"

def get_config():
    return exp_config()

def exp_config():
    config = basic_config()

    ##### generator ######
    config.pretrained.model = os.environ.get("PROBE_SD21_MODEL", "stabilityai/stable-diffusion-2-1")


    
    ##### dataset #####
    config.dataset_cfg = dict(
        type="PromptDataset",
        meta_json_path=os.path.join(ASSET_DIR, "prompts", "mscoco_val2014_10k.json"),
        # pretrained_tokenzier_path='laion/CLIP-ViT-H-14-laion2B-s32B-b79K',
        pretrained_tokenzier_path='openai/clip-vit-large-patch14',
    )
    
    ###### Aigi Detector ######
    aigi_detector = "dino"
    config.aigi_detector_weight = 1.0
    config.aigi_detector_func_cfg = dict(
        type=f"aigi_detector_preference_model_func",
        aigi_detector=f"{aigi_detector}",
        backbone_path=os.environ.get("PROBE_DETECTOR_BACKBONE", "facebook/dinov2-large"),
        feature_pooling=os.environ.get("PROBE_DETECTOR_POOLING", "cls"),
        aigi_detector_path=os.environ.get("PROBE_DETECTOR_CHECKPOINT", os.path.join(WEIGHT_DIR, "dino.pth"))
    )
    
    ###### perceptual loss ######
    config.perceptual_loss_weight = 1.0


    ##### intermediate image save path #####
    config.img_save_path = os.path.join(OUTPUT_DIR, "images", "dino_drtune_aigi_sd_2_1")
    
    
    ###### logging ######
    # total_batch_size: 4 * 4 * 4
    config.wandb_project_name = "drtune_cfg_perceptual"
    config.logdir = OUTPUT_DIR
    config.run_name = f"{config.wandb_project_name}-{aigi_detector}-{iter}-{type}-bfree-sd21-dinov2-l-long" # experiment name under a project (wandb_project_name) in swanlab.
    config.save_interval = 100
    
    ###### Training ######
    config.train.train_batch_size = 1
    config.sample.sample_batch_size = 2
    config.resume_from = None
    config.num_epochs = 3
    config.pipeline_num_inference_steps = 35
    config.train.learning_rate = 2e-5
    config.train.gradient_accumulation_steps = 4
    
    ###### drtune ######
    config.drtune = drtune = ml_collections.ConfigDict()
    drtune.K = 5 # number of training time steps (denoisign time steps)
    drtune.T = 35 # Total number of denoising steps used during finetuning.
    drtune.M = 5 # Maximal early stop step m.
    
    #### validation ####
    config.eval_interval = 10
    config.validation_prompts = [ 'a cat.', 'a dog', 'a horse.', 'a woman.', 'a house.', 'A cute puppy.', 'A white house.']
    config.num_validation_images = 1

    return config