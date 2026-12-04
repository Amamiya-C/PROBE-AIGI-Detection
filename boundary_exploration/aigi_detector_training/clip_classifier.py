from transformers import AutoProcessor, CLIPVisionModel
import torch
import torch.nn as nn

########################################################################################################################
class clip_classifier(nn.Module):
    
    def __init__(self, backbone_path, num_classes=1, use_cls_token=True, univfd=False, pretrain_path=None):
        super(clip_classifier, self).__init__()
        self.use_cls_token = use_cls_token
        self.backbone = CLIPVisionModel.from_pretrained(backbone_path)
        
        if univfd==True:
            for param in self.backbone.parameters():
                param.requires_grad = False
                
        self.fc = nn.Linear(self.backbone.config.hidden_size, num_classes)
        
        if pretrain_path:
            checkpoint = torch.load(pretrain_path, map_location='cpu')
            self.load_state_dict(checkpoint['model_state_dict'], strict=True)
        
    def count_parameters(self):
        trainable_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        non_trainable_params = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        print(f"Trainable parameters: {trainable_params}")
        print(f"Non-trainable parameters: {non_trainable_params}")
        
    def extract_feature(self, input):
        outputs = self.backbone(input)
        if self.use_cls_token is True:
            pooled_output = outputs.pooler_output  # pooled CLS states
        else:
            last_hidden_state = outputs.last_hidden_state  # [B, num_tokens, hidden_size]
            patch_tokens = last_hidden_state[:, 1:]  # [B, num_patches, hidden_size]
            pooled_output = patch_tokens.mean(dim=1)  # [B, hidden_size]
        return pooled_output
        
    def forward(self, input):
        outputs = self.backbone(input)
        if self.use_cls_token is True:
            pooled_output = outputs.pooler_output  # pooled CLS states
        else:
            last_hidden_state = outputs.last_hidden_state  # [B, num_tokens, hidden_size]
            patch_tokens = last_hidden_state[:, 1:]  # [B, num_patches, hidden_size]
            pooled_output = patch_tokens.mean(dim=1)  # [B, hidden_size]
        logits = self.fc(pooled_output)
        return logits
########################################################################################################################
    
    
######################################################################################################################## 
