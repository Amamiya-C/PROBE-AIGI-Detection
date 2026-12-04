import transformers
from huggingface_hub import hf_hub_download
from PIL import Image
import torch
import torch.nn as nn
import joblib
from torchvision import transforms
import numpy as np

"""
linear - knn --> 0 Real - 1 Fake
svm --> -1 Real - 1 Fake
"""


class VITContrastiveHF(nn.Module):
    """
    This class is a wrapper for the CoDE model. It is used to load the model and the classifier
    """

    def __init__(self, classificator_type):
        """
        Constructor of the class
        :param repo_name: the name of the repository
        :param classificator_type: the type of the classifier
        """
        super(VITContrastiveHF, self).__init__()
        self.model = transformers.AutoModel.from_pretrained("aimagelab/CoDE")
        self.model.pooler = nn.Identity()
        self.classificator_type = classificator_type
        self.processor = transformers.AutoProcessor.from_pretrained("aimagelab/CoDE")
        self.processor.do_resize = False
        # define the correct classifier /// consider to use the `cache_dir`` parameter
        if classificator_type == "svm":
            file_path = hf_hub_download(
                repo_id="aimagelab/CoDE",
                filename="sklearn/ocsvm_kernel_poly_gamma_auto_nu_0_1_crop.joblib",
            )
            self.classifier = joblib.load(file_path)

        elif classificator_type == "linear":
            file_path = hf_hub_download(
                repo_id="aimagelab/CoDE",
                filename="sklearn/linear_tot_classifier_epoch-32.sav",
            )
            self.classifier = joblib.load(file_path)

        elif classificator_type == "knn":
            file_path = hf_hub_download(
                repo_id="aimagelab/CoDE",
                filename="sklearn/knn_tot_classifier_epoch-32.sav",
            )
            self.classifier = joblib.load(file_path)

        else:
            raise ValueError("Selected an invalid classifier")

        # 提取 scikit-learn 模型的weight和bias
        coef = self.classifier.coef_
        intercept = self.classifier.intercept_
        in_features = coef.shape[1]
        out_features = intercept.shape[0]
        self.pytorch_classifier = nn.Linear(in_features, out_features)
        self.pytorch_classifier.weight.data = torch.from_numpy(coef.astype(np.float32))
        self.pytorch_classifier.bias.data = torch.from_numpy(intercept.astype(np.float32))


    # def forward(self, x, return_feature=False):
    #     features = self.model(x)
    #     if return_feature:
    #         return features
    #     features = features.last_hidden_state[:, 0, :].cpu().detach().numpy()
    #     predictions = self.classifier.predict(features)
    #     return torch.from_numpy(predictions)

    def forward(self, x, return_feature=False):

        outputs = self.model(x)
        features = outputs.last_hidden_state[:, 0, :]
        
        if return_feature:
            return features
        
        logits = self.pytorch_classifier(features)
        
        return logits


