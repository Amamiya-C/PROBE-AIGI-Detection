import torch
import torchvision
import torch.nn.functional as F

from .builder import PREFERENCE_MODEL_FUNC_BUILDERS

@PREFERENCE_MODEL_FUNC_BUILDERS.register_module(name="aigi_detector_preference_model_func")
def aigi_detector_preference_model_func_builder(cfg):
    
    # univfd resize256+crop224
    if cfg.aigi_detector=="clip":
        from aigi_detector_training.clip_classifier import clip_classifier
        aigi_detector = clip_classifier(getattr(cfg, "backbone_path", "openai/clip-vit-base-patch16"),
                                        num_classes=1,
                                        use_cls_token=True)
        mean = [0.48145466, 0.4578275, 0.40821073]
        std = [0.26862954, 0.26130258, 0.27577711]
        process_way = 'process_wo_resize'
        crop_size=224
        ckpt = torch.load(cfg.aigi_detector_path, map_location='cpu')
        aigi_detector.load_state_dict(ckpt['model_state_dict'],strict=True)

    elif cfg.aigi_detector=='univfd':
        from aigi_detector_training.clip_classifier import clip_classifier
        aigi_detector = clip_classifier(getattr(cfg, "backbone_path", "openai/clip-vit-large-patch14"),
                                        num_classes=1,
                                        use_cls_token=True)
        mean = [0.48145466, 0.4578275, 0.40821073]
        std = [0.26862954, 0.26130258, 0.27577711]
        process_way = 'process_w_resize'
        ckpt = torch.load(cfg.aigi_detector_path, map_location='cpu')
        aigi_detector.load_state_dict(ckpt['model_state_dict'],strict=True)

    elif cfg.aigi_detector == 'CoDE':
        from aigi_detector_training.CoDE import VITContrastiveHF
        aigi_detector = VITContrastiveHF(classificator_type='linear')
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        crop_size=224
        process_way = 'process_wo_resize'

    elif cfg.aigi_detector == 'DRCT':
        from aigi_detector_training.DRCT import ContrastiveModels
        aigi_detector = ContrastiveModels(model_name='convnext_base_in22k', pretrained=True, num_classes=2)
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        crop_size=224
        process_way = 'process_wo_resize'
        ckpt = torch.load(cfg.aigi_detector_path, map_location='cpu')
        aigi_detector.load_state_dict(ckpt,strict=True)
        
        
    elif cfg.aigi_detector == 'resnet':
        from aigi_detector_training.resnet50 import resnet50
        aigi_detector = resnet50(num_classes=1)
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        crop_size=224
        process_way = 'process_wo_resize'
        ckpt = torch.load(cfg.aigi_detector_path, map_location='cpu')
        aigi_detector.load_state_dict(ckpt['model_state_dict'],strict=True)

    elif cfg.aigi_detector == 'NPR':
        from aigi_detector_training.NPR import resnet50
        aigi_detector = resnet50(num_classes=1)
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        crop_size=224
        process_way = 'process_wo_resize'
        ckpt = torch.load(cfg.aigi_detector_path, map_location='cpu')
        aigi_detector.load_state_dict(ckpt,strict=True)
    
    elif cfg.aigi_detector == 'dino':
        from aigi_detector_training.dino_classifier import dino_classifier
        backbone_path = getattr(cfg, "backbone_path", "facebook/dinov3-vitl16-pretrain-lvd1689m")
        # backbone_path = 'facebook/dinov2-with-registers-large'
        aigi_detector = dino_classifier(model_name=backbone_path, classifier_type='linear', feature_pooling=getattr(cfg, 'feature_pooling', 'cls'))
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        crop_size=336
        process_way = 'process_wo_resize'
        ckpt = torch.load(cfg.aigi_detector_path, map_location='cpu')
        aigi_detector.load_state_dict(ckpt['model_state_dict'],strict=True)
    
    

    aigi_detector.eval().to(cfg.device).requires_grad_(False)

    device_of_model = next(aigi_detector.parameters()).device
    print(f'detector device: {device_of_model}')
    
    from aigi_detector_training.util import process_wo_resize, process_w_resize
    criterion_bce = torch.nn.BCEWithLogitsLoss()
    criterion_ce = torch.nn.CrossEntropyLoss()
    use_criterion = False # if use_logit=False, use prob as loss, 1-prob=score

    def preference_fn(img, extra_info):
        img = (img / 2 + 0.5).clamp(0, 1).float() # [B, C, H, W]
        if process_way=='process_wo_resize':
            img = process_wo_resize(img, mean=mean, std=std, crop_size=(crop_size, crop_size))
        elif process_way=='process_w_resize':
            img = process_w_resize(img, resize_size=(256,256), crop_size=(224,224), mean=mean, std=std)
        
        outputs = aigi_detector(img)
        out_dim = outputs.shape[-1]

        if use_criterion is True:
            # fc output dim=1 use sigmoid
            if out_dim == 1:
                targets = torch.zeros_like(outputs)
                losses = criterion_bce(outputs, targets)
                probs = torch.sigmoid(outputs)
                scores = 1 - probs
            elif out_dim == 2:
                targets = torch.zeros(outputs.shape[0], dtype=torch.long, device=outputs.device)
                losses = criterion_ce(outputs, targets)
                probs = F.softmax(outputs, dim=-1)[:, 1:2]
                scores = 1- probs
        else:
            # fc output dim=1 use sigmoid
            if out_dim == 1:
                probs = torch.sigmoid(outputs)
            # fc output dim=2 use softmax
            elif out_dim == 2:
                probs_softmax = F.softmax(outputs, dim=-1)
                probs = probs_softmax[:, 1:2]  
             # probablity loss
            losses = probs.mean()
            scores = 1 - probs

        return losses, scores

    return preference_fn

