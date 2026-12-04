# Source: https://github.com/beibuwandeluori/DRCT
# Source attribution: see the repository README.md.
import timm
import torch
from torchvision import transforms
from PIL import Image
import torch.nn as nn

def get_convnext(model_name='convnext_base_in22k', pretrained=True, num_classes=2, in_channel=3):
    """
    :param model_name: convnext_base_384_in22ft1k, convnext_base_in22k
    :param pretrained:
    :param num_classes:
    :return:
    """
    net = timm.create_model(model_name, pretrained=pretrained)
    n_features = net.head.fc.in_features
    net.head.fc = nn.Linear(n_features, num_classes)

    if in_channel != 3:
        first_conv_weight = net.stem[0].weight
        first_out_channels = net.stem[0].out_channels
        first_conv = nn.Conv2d(in_channel, first_out_channels, kernel_size=4, stride=4)
        first_conv.weight = init_imagenet_weight(first_conv_weight, input_channel=in_channel)
        net.stem[0] = first_conv

    return net

class ContrastiveModels(nn.Module):
    def __init__(self, model_name, num_classes=2, pretrained=True, embedding_size=1024,
                 freeze_extractor=False):
        super(ContrastiveModels, self).__init__()
        self.model_name = model_name
        self.embedding_size = embedding_size
        # self.model = get_models(model_name=model_name, pretrained=pretrained, num_classes=embedding_size,
        #                         freeze_extractor=freeze_extractor)
        self.model = get_convnext(model_name=model_name, pretrained=pretrained, num_classes=embedding_size)
        # self.default_cfg = self.model.default_cfg
        self.fc = nn.Linear(embedding_size, num_classes)

    def forward(self, x, return_feature=False):
        feature = self.model(x)
        y_pred = self.fc(feature)
        if return_feature:
            return y_pred, feature

        return y_pred

    def extract_feature(self, x):
        feature = self.model(x)

        return feature


# model_name = 'convnext_base_in22k'
# model = ContrastiveModels(model_name=model_name, pretrained=True, num_classes=2)
# checkpoint = torch.load(model_path, map_location='cpu')
# model.load_state_dict(checkpoint,strict=True)
# model.eval()
# model.cuda()



# img = Image.open(image_path).convert('RGB')

# mean=[0.485, 0.456, 0.406]
# std=[0.229, 0.224, 0.225]
# tf = transforms.Compose([
#     transforms.CenterCrop((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=mean, std=std),
# ])
# img_tensor = tf(img).unsqueeze(dim=0).cuda()

# y_pred = model(img_tensor)
# print(y_pred)
# y_pred = nn.Softmax(dim=1)(y_pred)
# print(y_pred)




