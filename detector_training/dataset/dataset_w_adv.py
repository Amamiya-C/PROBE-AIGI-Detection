import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from PIL import Image
import os 
import numpy as np
import random
from util import data_augment, GetPathsAndLabels


# set seed
seed = 42
torch.manual_seed(seed)
random.seed(seed)


# data augmentation during evaluation
data_augment_params = {
# blur
        'blur_prob':0.0,
        'blur_sig_min':0.0,
        'blur_sig_max':3.0,
        'blur_sig':1.0,
        # jpeg
        'jpeg_prob':0.0,
        'jpeg_quality_min':60,
        'jpeg_quality_max':100, 
        'jpeg_quality':95,
        # cutout
        'cutout_prob':0.0,
        'cutout_ratio_min': 0.1,
        'cutout_ratio_max': 0.5,
        # noise
        'noise_prob':0.0,
        'noise_std_min':0.0,
        'noise_std_max':50.0,
        'noise_std':0.0,
        # resize
        'resize_prob':0.0,
        'resize_scale_min':0.5,
        'resize_scale_max':2.0,
        'resize_scale':1.0,
        # pad mode
        'pad_mode':'pad',
    }
# data augmentation during training
data_augment_params_fake = {
        # blur
        'blur_prob':0.5,
        'blur_sig_min':0.0,
        'blur_sig_max':3.0,
        'blur_sig':1.0,
        # jpeg
        'jpeg_prob':0.5,
        'jpeg_quality_min':50,
        'jpeg_quality_max':100, 
        'jpeg_quality':95,
        # cutout
        'cutout_prob':0.0,
        'cutout_ratio_min': 0.1,
        'cutout_ratio_max': 0.5,
        # noise
        'noise_prob':0.5,
        'noise_std_min':0.0,
        'noise_std_max':50.0,
        'noise_std':0.0,
        # resize
        'resize_prob':0.5,
        'resize_scale_min':0.5,
        'resize_scale_max':2.0,
        'resize_scale':1.0,
        # pad mode
        'pad_mode':'pad',

    }

data_augment_params_real = {
        # blur
        'blur_prob':0.5,
        'blur_sig_min':0.0,
        'blur_sig_max':3.0,
        'blur_sig':1.0,
        # jpeg
        'jpeg_prob':0.5,
        'jpeg_quality_min':50,
        'jpeg_quality_max':100, 
        'jpeg_quality':95,
        # cutout
        'cutout_prob':0.0,
        'cutout_ratio_min': 0.1,
        'cutout_ratio_max': 0.5,
        # noise
        'noise_prob':0.5,
        'noise_std_min':0.0,
        'noise_std_max':50.0,
        'noise_std':0.0,
        # resize
        'resize_prob':0.5,
        'resize_scale_min':0.5,
        'resize_scale_max':2.0,
        'resize_scale':1.0,
        # pad mode
        'pad_mode':'pad',
    }



###########################################################################################################################
class EvaluateDataset(Dataset):
    def __init__(self, root_list, model='cnn', crop_size=224, max_size=None, fake_equal_real=True, filter=None):
        self.root_list = root_list
        self.real_image_paths = []
        self.real_labels = []
        self.fake_image_paths = []
        self.fake_labels = []
        self.image_paths = []
        self.labels = []
        self.crop_size = crop_size
        self.max_size = max_size # max number of images to load from each root
        self.fake_equal_real = fake_equal_real # if true, make fake and real set equal in size
        self.filter = filter # exclude images containing the filter string in their path
        
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
            
        crop_func = transforms.CenterCrop((self.crop_size,self.crop_size))
        self.transform = transforms.Compose([
                        transforms.Lambda(lambda img: data_augment(img, data_augment_params, mode='fix', crop_size=self.crop_size)),
                        crop_func,
                        transforms.ToTensor(),
                        transforms.Normalize(mean=mean, std=std),
                        ])

        def root_warning(root):
            if not os.path.exists(root):
                raise ValueError(f"Root directory {root} does not exist.")
            if not os.path.isdir(root):
                raise ValueError(f"Root directory {root} is not a directory.")
            
        is_realset_loaded = False
        is_fakeset_loaded = False
        # load real images
        for i, root in enumerate(self.root_list):
            if 'real' in root:
                root_warning(root)
                i_image_paths, i_labels = GetPathsAndLabels(root, max_size=self.max_size, filter=self.filter)
                self.real_image_paths.extend(i_image_paths)
                self.real_labels.extend(i_labels)
                is_realset_loaded = True
        # load fake images        
        for i, root in enumerate(self.root_list):
            if 'real' not in root:
                root_warning(root)
                i_image_paths, i_labels = GetPathsAndLabels(root, max_size=self.max_size, filter=self.filter)
                self.fake_image_paths.extend(i_image_paths)
                self.fake_labels.extend(i_labels)
                is_fakeset_loaded = True
        
        if self.fake_equal_real:
            if is_realset_loaded and is_fakeset_loaded:
                image_size = min(len(self.real_image_paths), len(self.fake_image_paths))
            elif not is_realset_loaded and is_fakeset_loaded:
                image_size = len(self.fake_image_paths)
            elif is_realset_loaded and not is_fakeset_loaded:
                image_size = len(self.real_image_paths)
        
            if is_realset_loaded:
                combined = list(zip(self.real_image_paths, self.real_labels))
                sampled = random.sample(combined, image_size)
                self.real_image_paths, self.real_labels = zip(*sampled)
                self.image_paths.extend(self.real_image_paths)
                self.labels.extend(self.real_labels)
            
            if is_fakeset_loaded:
                combined = list(zip(self.fake_image_paths, self.fake_labels))
                sampled = random.sample(combined, image_size)
                self.fake_image_paths, self.fake_labels = zip(*sampled)
                self.image_paths.extend(self.fake_image_paths)
                self.labels.extend(self.fake_labels)
                
        else:
            self.image_paths.extend(self.real_image_paths)
            self.labels.extend(self.real_labels)
            self.image_paths.extend(self.fake_image_paths)
            self.labels.extend(self.fake_labels)
        
        if len(self.image_paths) > 10000:
            combined = list(zip(self.image_paths, self.labels))
            sampled = random.sample(combined, 10000)
            self.image_paths, self.labels = zip(*sampled)
            
            
    def __len__(self):
        return len(self.image_paths)
    
    def print_image_size(self):
        return len(self.real_image_paths), len(self.fake_image_paths)
    
    def __getitem__(self, idx):
        # get image_path
        image_path = self.image_paths[idx]
        # get image_tensor
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image)
        # get label
        label = self.labels[idx]
        
        return image_path, image_tensor, label
        

###########################################################################################################################

class TrainDataset(Dataset):
    def __init__(self, root_list, model='cnn', crop_size=224, max_size_per_root=None, fake_equal_real=True, filter=None):
        self.root_list = root_list
        self.real_image_paths = []
        self.real_labels = []
        self.fake_image_paths = []
        self.fake_labels = []
        self.image_paths = []
        self.labels = []
        self.crop_size = crop_size
        self.max_size_per_root = max_size_per_root # max number of images to load from each root
        self.fake_equal_real = fake_equal_real # if true, make fake and real set equal in size
        self.filter = filter # exclude images containing the filter string in their path
    
        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
            
        crop_func = transforms.RandomCrop((self.crop_size,self.crop_size))
        # crop_func = transforms.CenterCrop((self.crop_size,self.crop_size))
        flip_func = transforms.RandomHorizontalFlip()
        rotate_func = transforms.RandomRotation(180)
        color_func = transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
        self.transform_fake = transforms.Compose([
                        transforms.Lambda(lambda img: data_augment(img, data_augment_params_fake, crop_size=self.crop_size)),
                        crop_func,
                        flip_func,
                        transforms.RandomApply([
                            # rotate_func,
                            color_func,
                        ], p=0.5),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=mean, std=std),
                        ])
        self.transform_real = transforms.Compose([
                        transforms.Lambda(lambda img: data_augment(img, data_augment_params_real, crop_size=self.crop_size)),
                        crop_func,
                        flip_func,
                        transforms.RandomApply([
                            # rotate_func,
                            color_func,
                        ], p=0.5),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=mean, std=std),
                        ])
        
        
        def root_warning(root):
            if not os.path.exists(root):
                raise ValueError(f"Root directory {root} does not exist.")
            if not os.path.isdir(root):
                raise ValueError(f"Root directory {root} is not a directory.")
        
        is_realset_loaded = False
        is_fakeset_loaded = False
        # load real images
        for i, root in enumerate(self.root_list):
            if 'real' in root:
                root_warning(root)
                i_image_paths, i_labels = GetPathsAndLabels(root, max_size=self.max_size_per_root, filter=self.filter)
                self.real_image_paths.extend(i_image_paths)
                self.real_labels.extend(i_labels)
                is_realset_loaded = True
        # load fake images        
        for i, root in enumerate(self.root_list):
            if 'real' not in root:
                root_warning(root)
                i_image_paths, i_labels = GetPathsAndLabels(root, max_size=self.max_size_per_root, filter=self.filter)
                self.fake_image_paths.extend(i_image_paths)
                self.fake_labels.extend(i_labels)
                is_fakeset_loaded = True
        
        if self.fake_equal_real:
            if is_realset_loaded and is_fakeset_loaded:
                image_size = min(len(self.real_image_paths), len(self.fake_image_paths))
            elif not is_realset_loaded and is_fakeset_loaded:
                image_size = len(self.fake_image_paths)
            elif is_realset_loaded and not is_fakeset_loaded:
                image_size = len(self.real_image_paths)
        
            if is_realset_loaded:
                combined = list(zip(self.real_image_paths, self.real_labels))
                sampled = random.sample(combined, image_size)
                self.real_image_paths, self.real_labels = zip(*sampled)
                self.image_paths.extend(self.real_image_paths)
                self.labels.extend(self.real_labels)
            
            if is_fakeset_loaded:
                combined = list(zip(self.fake_image_paths, self.fake_labels))
                sampled = random.sample(combined, image_size)
                self.fake_image_paths, self.fake_labels = zip(*sampled)
                self.image_paths.extend(self.fake_image_paths)
                self.labels.extend(self.fake_labels)
                
        else:
            self.image_paths.extend(self.real_image_paths)
            self.labels.extend(self.real_labels)
            self.image_paths.extend(self.fake_image_paths)
            self.labels.extend(self.fake_labels)
        
        #size control
        # if len(self.image_paths) > self.max_len:
        #     combined = list(zip(self.image_paths, self.labels))
        #     sampled = random.sample(combined, self.max_len)
        #     self.image_paths, self.labels = zip(*sampled)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # get image_path
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a dummy tensor and label in case of error
            # Create a 512x512 black PIL Image
            black_image = Image.new('RGB', (512, 512), (0, 0, 0))
            image = black_image
            
        # get label
        label = self.labels[idx]
        if label == 1:
            image_tensor = self.transform_fake(image)
        else:
            image_tensor = self.transform_real(image)

        return image_path, image_tensor, label