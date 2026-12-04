import torch
from transformers import AutoImageProcessor, AutoModel

class dino_classifier(torch.nn.Module):
    def __init__(self, 
                # model_name="facebook/dinov2-with-registers-large", 
                model_name="facebook/dinov2-with-registers-large",
                classifier_type='linear',
                mlp_hidden_size=512,
                feature_pooling="cls"
                ):
        super(dino_classifier, self).__init__()
        if feature_pooling not in ("cls", "patch_mean"):
            raise ValueError("feature_pooling must be cls or patch_mean")
        self.feature_pooling = feature_pooling
        self.backbone = AutoModel.from_pretrained(model_name)
        if classifier_type == 'linear':
            self.fc = torch.nn.Linear(self.backbone.config.hidden_size, 1)
        elif classifier_type == 'mlp':
            self.fc = torch.nn.Sequential(
                torch.nn.Linear(self.backbone.config.hidden_size, mlp_hidden_size),
                torch.nn.ReLU(inplace=False),
                torch.nn.Dropout(0.5), 
                torch.nn.Linear(mlp_hidden_size, 1)
            )
        else:
            raise ValueError(f"Unknown classifier_type: {classifier_type}")
        
        # Freeze backbone
        # for param in self.vision_model.parameters():
        #     param.requires_grad = False
            
    def extract_feature(self, input):
        outputs = self.backbone(input)
        sequence_output = outputs[0] # batch_size, sequence_length, hidden_size
        cls_token = sequence_output[:, 0]
        return cls_token if self.feature_pooling == "cls" else sequence_output[:, 1:].mean(dim=1)
    
    def forward(self, input, return_feature=False):
        outputs = self.backbone(input)
        sequence_output = outputs[0] # batch_size, sequence_length, hidden_size
        cls_token = sequence_output[:, 0]
        feature = cls_token if self.feature_pooling == "cls" else sequence_output[:, 1:].mean(dim=1)
        # patch_tokens = sequence_output[:, 1:]
        # linear_input = torch.cat([cls_token, patch_tokens.mean(dim=1)], dim=1)
        logits = self.fc(feature)
        if return_feature:
            return logits, feature
        else:
            return logits
        