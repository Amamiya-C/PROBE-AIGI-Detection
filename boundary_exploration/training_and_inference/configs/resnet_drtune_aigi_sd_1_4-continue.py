import os
import ml_collections
from configs.basic_config import basic_config, ASSET_DIR, OUTPUT_DIR, WEIGHT_DIR


iter = 3
type = "newcontinue"  # "new" or "continue"

def get_config():
    return exp_config()

def exp_config():
    config = basic_config()
    
    ##### dataset #####
    config.dataset_cfg = dict(
        type="PromptDataset",
        meta_json_path=os.path.join(ASSET_DIR, "prompts", "mscoco_val2014_10k.json"),
        # pretrained_tokenzier_path='laion/CLIP-ViT-H-14-laion2B-s32B-b79K',
        pretrained_tokenzier_path="openai/clip-vit-large-patch14",
    )
    
    config.img_save_path = os.path.join(OUTPUT_DIR, "images", "resnet_drtune_aigi_sd_1_4-continue")
    
    ###### Preference Model ######
    
    config.lora_weights_path = os.environ.get("PROBE_LORA_PATH", os.path.join(WEIGHT_DIR, "generator_lora"))
    
    ###### Aigi Detector ######
    aigi_detector = "resnet"
    config.aigi_detector_weight = 1.0
    config.aigi_detector_func_cfg = dict(
        type=f"aigi_detector_preference_model_func",
        aigi_detector=f"{aigi_detector}",
        aigi_detector_path=os.environ.get("PROBE_DETECTOR_CHECKPOINT", os.path.join(WEIGHT_DIR, "resnet.pth"))
    )
    
    ###### logging ######
    # total_batch_size: 4 * 4 * 4
    config.wandb_project_name = "drtune_cfg"
    config.logdir = OUTPUT_DIR
    config.run_name = f"{config.wandb_project_name}-{aigi_detector}-{iter}-{type}" # experiment name under a project (wandb_project_name) in swanlab.
    config.save_interval = 10
    
    ###### Training ######
    config.train.train_batch_size = 1
    config.sample.sample_batch_size = 2
    config.resume_from = None
    config.num_epochs = 5
    config.pipeline_num_inference_steps = 50
    
    ###### drtune ######
    config.drtune = drtune = ml_collections.ConfigDict()
    drtune.K = 5 # number of training time steps (denoisign time steps)
    drtune.T = 50 # Total number of denoising steps used during finetuning.
    drtune.M = 20 # Maximal early stop step m.
    
    #### validation ####
    config.eval_interval = 10
    config.validation_prompts = [ 'a cat.', 'a dog', 'a horse.', 'A bus stopped on the side of the road while people board it.', 'A woman holding a plate of cake in her hand.']
    config.num_validation_images = 1

    return config