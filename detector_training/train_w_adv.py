import torch 
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from model.resnet50 import resnet50
from model.dino_classifier import dino_classifier
from PIL import Image
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
WEIGHT_DIR = os.path.join(BASE_DIR, "weights")
import numpy as np
from dataset.dataset_w_adv import EvaluateDataset, TrainDataset
import argparse
import logging
from datetime import datetime
from sklearn.metrics import average_precision_score, precision_recall_curve, accuracy_score
from torch.utils.tensorboard import SummaryWriter
import random
from torch.optim.lr_scheduler import LinearLR

# hyperparameters and settings
hypers = {
    ################### seed ##########################
    'seed': 42,
    ################### discription ###################
    'train_type': 'generator_ft_stat',
    'detector_type': 'cnn',
    'detector_name': 'dino',
    # need modify
    'detector_head': 'linear',
    # need modify
    'task_discription': 'fine-tune detector with normal and adversarial samples',
    ################### dataloader ###################
    'num_workers': 8,
    'adv_batch_size': 16,
    'normal_batch_size': 16,
    'val_batch_size': 32,
    # need modify
    'train_normal_root_list': [os.path.join(DATA_DIR, 'train', 'real'), os.path.join(DATA_DIR, 'train', 'fake')],
    'train_adv_root_list': [os.path.join(DATA_DIR, 'train', 'adv'), os.path.join(DATA_DIR, 'train', 'real')],
    'val_normal_root_list': [os.path.join(DATA_DIR, 'val', 'real'), os.path.join(DATA_DIR, 'val', 'fake')],
    'val_adv_root_list': [os.path.join(DATA_DIR, 'val', 'adv')],
    # need modify
    'train_filter': ['epoch2'],
    'val_filter': None,
    'adv_max_size_train':  20000,
    'normal_max_size_train': None,
    'adv_max_size_val': 500,
    'normal_max_size_val': 1000,

    ################### training settings ###################
    'epoch': 10,
    'lr': 1e-6,
    'warmup': 500,
    'weight_decay': 1e-6,
    ################### data augmentation ###################
    'crop_size': 336,
    'resize_size':None,
    'data_augmentation':['RandomCrop', 'RandomHorizontalFlip'],
    ################### loss ###################
    # need modify
    'use_contrastive_loss': False,
}

#######################################################################################

# create dataloaders
def create_dataloaders(normal_root_list, adv_root_list, normal_batch_size=96, adv_batch_size=32, num_workers=32, 
                       model='cnn', train=False, crop_size=224, adv_max_size=None, normal_max_size=None, filter=None):
    if train is True:
        normal_dataset = TrainDataset(root_list=normal_root_list, model=model, crop_size=crop_size, max_size_per_root=normal_max_size, filter=filter)
        adv_dataset = TrainDataset(root_list=adv_root_list, model=model, crop_size=crop_size, max_size_per_root=adv_max_size, filter=filter)
        
        normal_loader = DataLoader(normal_dataset, 
                                batch_size=normal_batch_size, 
                                shuffle=True, 
                                num_workers=num_workers)
        adv_loader = DataLoader(adv_dataset, 
                                batch_size=adv_batch_size, 
                                shuffle=True, 
                                num_workers=num_workers)
        return normal_loader, adv_loader
    else:
        normal_dataset = EvaluateDataset(root_list=normal_root_list, model=model, crop_size=crop_size, max_size=normal_max_size, filter=filter)
        adv_dataset = EvaluateDataset(root_list=adv_root_list, model=model, crop_size=crop_size, max_size=adv_max_size, filter=filter)
        
        normal_loader = DataLoader(normal_dataset, 
                                batch_size=normal_batch_size, 
                                shuffle=False, 
                                num_workers=num_workers)
        adv_loader = DataLoader(adv_dataset, 
                                batch_size=normal_batch_size, 
                                shuffle=False, 
                                num_workers=num_workers)
        return normal_loader, adv_loader


class Trainer:
    def __init__(self, model, normal_loader, adv_loader, val_normal_loader, val_adv_loader, hypers, log_dir=None, val_normal_loader_list=None):
        # hyperparameters
        self.hypers = hypers
        self.output_dir = os.path.dirname(os.path.abspath(log_dir)) if log_dir else os.path.join(BASE_DIR, "outputs")
        os.makedirs(self.output_dir, exist_ok=True)
        #device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # detector
        self.model = model.to(self.device)
        # dataloaders
        self.normal_loader = normal_loader # train 
        self.adv_loader = adv_loader # train
        self.val_normal_loader = val_normal_loader # val
        self.val_adv_loader = val_adv_loader # val
        if val_normal_loader_list is not None:
            self.val_normal_loader_list = val_normal_loader_list
        else:
            self.val_normal_loader_list = None
        # loss function
        # classify loss function 
        pos_weight = torch.tensor(1.0, device=self.device)
        self.criterion_normal = nn.BCEWithLogitsLoss(reduction='mean', pos_weight=pos_weight)
        self.criterion_adv = nn.BCEWithLogitsLoss(reduction='mean', pos_weight=pos_weight)
        # contrast loss function distance metric:LpDistance
        self.contrast_criterion = None
        if self.hypers['use_contrastive_loss'] is True:
            try:
                from pytorch_metric_learning import losses
            except ImportError as exc:
                raise ImportError("Install pytorch-metric-learning to enable contrastive loss") from exc
            self.contrast_criterion = losses.ContrastiveLoss(pos_margin=0.0, neg_margin=1.0)
            self.cls_loss_weight = 0.7
            self.contrastive_loss_weight = 0.3
        else:
            self.cls_loss_weight = 1.0
        # optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.hypers['lr'], weight_decay=self.hypers['weight_decay'])
        self.save_optimizer_state = False
        self.scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.hypers['warmup'],
        )
        
        # record
        self.training_step = 0
        self.training_epoch = 0
        self.writer = SummaryWriter(log_dir=log_dir) if log_dir else None
        self.best_val_acc = 0 
        self.val_normal_weight = 1.0
        self.validate_iterval = int(len(self.adv_loader)) 
        
        
    def smooth_labels(self, labels, epsilon=0.05):
        return labels * (1 - epsilon) + 0.5 * epsilon
        
        
    def train_epoch(self):
        self.model.train()
        
        total_normal_loss = 0.0
        total_adv_loss = 0.0
        total_loss = 0.0
        total_contrastive_loss = 0.0
        total_normal_acc = 0.0
        total_adv_acc = 0.0
        
        batch_step = self.training_epoch * len(self.normal_loader)
        
        adv_iter = iter(self.adv_loader)
        for batch_idx, (normal_paths, normal_image_tensors, normal_labels) in enumerate(self.normal_loader):
            # match adv and normal batch
            try:
                adv_paths, adv_image_tensors, adv_labels = next(adv_iter)
            except StopIteration:
                adv_iter = iter(self.adv_loader)
                adv_paths, adv_image_tensors, adv_labels = next(adv_iter)
            
            normal_image_tensors, normal_labels = normal_image_tensors.to(self.device), normal_labels.float().to(self.device)
            adv_image_tensors, adv_labels = adv_image_tensors.to(self.device), adv_labels.float().to(self.device)
            
            # smooth_adv_labels = self.smooth_labels(adv_labels)
            # smooth_normal_labels = self.smooth_labels(normal_labels)
            smooth_adv_labels = adv_labels
            smooth_normal_labels = normal_labels

            # w_normal = self.hypers['normal_batch_size'] / (self.hypers['normal_batch_size'] + self.hypers['adv_batch_size'])
            # w_adv = self.hypers['adv_batch_size'] / (self.hypers['normal_batch_size'] + self.hypers['adv_batch_size'])
            w_normal = 0.7
            w_adv = 0.3
            
            lambda_adv = max(1.0 - 0.05*(self.training_step // len(self.adv_loader)), 0.1)
            # lambda_adv = 1.0
            
            self.optimizer.zero_grad()
            
            # calculate classify loss
            normal_logits, normal_features = self.model(normal_image_tensors, return_feature=True)
            normal_loss = self.criterion_normal(normal_logits.squeeze(1), smooth_normal_labels)
            adv_logits, adv_features = self.model(adv_image_tensors, return_feature=True)
            adv_loss = self.criterion_adv(adv_logits.squeeze(1), smooth_adv_labels)
            cls_loss = w_normal*normal_loss + lambda_adv*w_adv*adv_loss

            # calculate contrastive loss
            if self.hypers['use_contrastive_loss'] is True:
                features = torch.cat([normal_features, adv_features], dim=0)
                labels = torch.cat([normal_labels, adv_labels], dim=0)
                contrastive_loss = self.contrast_criterion(features, labels)
            else:
                contrastive_loss = torch.tensor([0.0], device=self.device)
                self.contrastive_loss_weight = 0.0

            loss = self.cls_loss_weight * cls_loss + self.contrastive_loss_weight * contrastive_loss

            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            
            # batch statistics
            total_normal_loss += normal_loss.item()
            total_adv_loss += adv_loss.item()
            total_contrastive_loss += contrastive_loss.item()
            total_loss += loss.item()
            
            normal_preds = np.array(normal_logits.sigmoid().flatten().tolist())
            normal_true = np.array(normal_labels.flatten().tolist())
            adv_preds = np.array(adv_logits.sigmoid().flatten().tolist())
            adv_true = np.array(adv_labels.flatten().tolist())
            
            normal_acc = accuracy_score(normal_true, normal_preds > 0.5)
            adv_acc = accuracy_score(adv_true, adv_preds > 0.5)
            total_normal_acc += normal_acc
            total_adv_acc += adv_acc
            
            # Log batch metrics to TensorBoard
            if self.writer:
                current_step = self.training_step  # <-- NEW: Calculate current global step
                self.writer.add_scalar('Loss/Batch/Normal', normal_loss.item(), current_step)
                self.writer.add_scalar('Loss/Batch/Adversarial', adv_loss.item(), current_step)
                self.writer.add_scalar('Loss/Batch/Contrastive', contrastive_loss.item(), current_step)
                self.writer.add_scalar('Loss/Batch/Total', loss.item(), current_step)
                self.writer.add_scalar('Accuracy/Batch/Normal', normal_acc, current_step)
                self.writer.add_scalar('Accuracy/Batch/Adversarial', adv_acc, current_step)
            
            
            # print loss
            if (batch_idx + 1) % 20 == 0:
                logging.info((f"Epoch: {self.training_epoch} | Batch: {batch_idx+1}/{len(self.normal_loader)} | "
                        f"Normal Loss: {normal_loss.item():.4f} | Adv Loss: {adv_loss.item():.4f} | Contrastive Loss: {contrastive_loss.item():.4f}"
                        f"Total Loss: {loss.item():.4f}"))
                
            # print accuracy
            if (batch_idx + 1) % 20 == 0:
                logging.info(f"Epoch: {self.training_epoch} | Batch: {batch_idx+1}/{len(self.normal_loader)} | "
                    f"Normal Acc : {normal_acc:.4f} | Adv Acc: {adv_acc:.4f}")
            
            # validate
            if (self.training_step+1) % self.validate_iterval == 0:
                (normal_acc, _), (adv_acc, _) = self.validate(self.val_normal_loader, is_epoch=False, eval_adv=True)
                if self.val_normal_loader_list is not None:
                    normal_acc = 0
                    for loader in self.val_normal_loader_list:
                        (tmp_acc, _) = self.validate(loader, is_epoch=False, eval_adv=False)
                        logging.info(f'validation: benchmark_acc:{tmp_acc}')
                        normal_acc += tmp_acc
                    normal_acc /= len(self.val_normal_loader_list)

                acc = self.val_normal_weight*normal_acc + (1-self.val_normal_weight)*adv_acc
                logging.info(f'validation: normal_acc:{normal_acc} | adv_acc:{adv_acc} | acc:{acc}')
                if self.writer:
                    self.writer.add_scalar('ACC/Validation/Step', acc, self.training_step)
                if acc > self.best_val_acc:
                    self.best_val_acc = acc
                    self.save_model(os.path.join(self.output_dir, f'best_model_step_{self.training_step}.pth'))
                    logging.info(f"Saved best model with accuracy: {acc*100:.2f}%")
                self.model.train()
                
            self.training_step += 1
        
        # epoch statistics    
        avg_normal_loss = total_normal_loss / len(self.normal_loader)
        avg_adv_loss = total_adv_loss / len(self.normal_loader)
        avg_loss = total_loss / len(self.normal_loader)
        avg_normal_acc = total_normal_acc / len(self.normal_loader)
        avg_adv_acc = total_adv_acc / len(self.normal_loader)
        
        logging.info(f"\nEpoch {self.training_epoch} Summary:")
        logging.info(f"Normal Loss: {avg_normal_loss:.4f} | Adv Loss: {avg_adv_loss:.4f} | "
              f"Total Loss: {avg_loss:.4f}")
        logging.info(f"Normal Acc: {avg_normal_acc*100:.2f}% | Adv Acc: {avg_adv_acc*100:.2f}%")
        
        # (normal_acc, _), (adv_acc, _) = self.validate(is_epoch=False, eval_adv=True)
        # acc = self.val_normal_weight*normal_acc + (1-self.val_normal_weight)*adv_acc
        # logging.info(f'validation: normal_acc:{normal_acc} | adv_acc:{adv_acc} | acc:{acc}')
        # self.writer.add_scalar('ACC/Validation/Epoch', acc, self.training_epoch)
        # # if acc > self.best_val_acc:
        # # self.best_val_acc = acc
        # self.save_model(f'{folder_path}/model_epoch_{self.training_epoch}.pth')
        # logging.info(f"Saved best model with accuracy: {acc*100:.2f}%")
        # self.model.train()
        
        self.training_epoch += 1
    
    
    def validate(self, normal_loader, is_epoch=True, eval_adv=False):
        self.model.eval()
        # evluate normal samples
        with torch.no_grad():
            y_true, y_pred, losses = [], [], []
            for data in normal_loader:
                _, image_tensors, labels = data
                labels = labels.float().to(self.device)
                image_tensors = image_tensors.to(self.device)
                logits = self.model(image_tensors)
                loss = self.criterion_normal(logits.squeeze(1), labels)
                y_pred.extend(logits.sigmoid().flatten().tolist())
                y_true.extend(labels.flatten().tolist())
                losses.append(loss.item())
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        normal_acc = accuracy_score(y_true, y_pred > 0.5)
        normal_ap = average_precision_score(y_true, y_pred)
        
        if is_epoch is not True:
            if self.writer:
                self.writer.add_scalar('Normal_Loss/Validation/Step', sum(losses)/len(losses), self.training_step)
            if self.writer:
                self.writer.add_scalar('Normal_ACC/Validation/Step', normal_acc, self.training_step)
            if self.writer:
                self.writer.add_scalar('Normal_AP/Validation/Step', normal_ap, self.training_step)
        else:
            if self.writer:
                self.writer.add_scalar('Normal_Loss/Validation/Epoch', sum(losses)/len(losses), self.training_epoch)
            if self.writer:
                self.writer.add_scalar('Normal_ACC/Validation/Epoch', normal_acc, self.training_epoch)
            if self.writer:
                self.writer.add_scalar('Normal_AP/Validation/Epoch', normal_ap, self.training_epoch)
        
        if eval_adv is True:
            # evluate adv samples
            with torch.no_grad():
                y_true, y_pred, losses = [], [], []
                for data in self.val_adv_loader:
                    _, image_tensors, labels = data
                    labels = labels.float().to(self.device)
                    image_tensors = image_tensors.to(self.device)
                    logits = self.model(image_tensors)
                    loss = self.criterion_normal(logits.squeeze(1), labels)
                    y_pred.extend(logits.sigmoid().flatten().tolist())
                    y_true.extend(labels.flatten().tolist())
                    losses.append(loss.item())
            y_true, y_pred = np.array(y_true), np.array(y_pred)
            adv_acc = accuracy_score(y_true, y_pred > 0.5)
            adv_ap = average_precision_score(y_true, y_pred)
            
            if is_epoch is not True:
                if self.writer:
                    self.writer.add_scalar('Adv_Loss/Validation/Step', sum(losses)/len(losses), self.training_step)
                if self.writer:
                    self.writer.add_scalar('Adv_ACC/Validation/Step', adv_acc, self.training_step)
                if self.writer:
                    self.writer.add_scalar('Adv_AP/Validation/Step', adv_ap, self.training_step)
            else:
                if self.writer:
                    self.writer.add_scalar('Adv_Loss/Validation/Epoch', sum(losses)/len(losses), self.training_epoch)
                if self.writer:
                    self.writer.add_scalar('Adv_ACC/Validation/Epoch', adv_acc, self.training_epoch)
                if self.writer:
                    self.writer.add_scalar('Adv_AP/Validation/Epoch', adv_ap, self.training_epoch)
        
            return (normal_acc, normal_ap), (adv_acc, adv_ap)
        else:
            return (normal_acc, normal_ap)

    
    def save_model(self, path):
        if self.save_optimizer_state==True:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
            }, path)
        else:
            torch.save({'model_state_dict': self.model.state_dict(),}, path)
    

if __name__ == '__main__':
    # Argument parser
    parser = argparse.ArgumentParser(description='parser for training')
    parser.add_argument('--train_normal_root_list', type=str, nargs='+',
                        default=hypers['train_normal_root_list']
                        )
    parser.add_argument('--train_adv_root_list', type=str, nargs='+',
                        default=hypers['train_adv_root_list'],
                        )
    parser.add_argument('--val_normal_root_list', type=str, nargs='+',
                    default=hypers['val_normal_root_list'])
    parser.add_argument('--val_adv_root_list', type=str, nargs='+',
                        default=hypers['val_adv_root_list']
                         )
    parser.add_argument('--detector_name', choices=['resnet50', 'dino'], default=hypers['detector_name'])
    parser.add_argument('--detector_head', choices=['linear', 'mlp'], default=hypers['detector_head'])
    parser.add_argument('--checkpoint', default=None, help='Pretrained detector checkpoint containing model_state_dict')
    parser.add_argument('--backbone_path', default=None, help='Matching local or Hugging Face backbone for DINO')
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--benchmark_root', default=None, help='Optional root of the six benchmark datasets')
    parser.add_argument('--epochs', type=int, default=hypers['epoch'])
    parser.add_argument('--lr', type=float, default=hypers['lr'])
    parser.add_argument('--num_workers', type=int, default=hypers['num_workers'])
    parser.add_argument('--normal_batch_size', type=int, default=hypers['normal_batch_size'])
    parser.add_argument('--adv_batch_size', type=int, default=hypers['adv_batch_size'])
    parser.add_argument('--crop_size', type=int, default=hypers['crop_size'])
    parser.add_argument('--train_filter', nargs='*', default=hypers['train_filter'], help='Exclude matching path substrings; pass no values to disable')
    parser.add_argument('--use_contrastive_loss', action='store_true', default=hypers['use_contrastive_loss'])
    args = parser.parse_args()
    hypers.update(detector_name=args.detector_name, detector_head=args.detector_head, epoch=args.epochs,
                  lr=args.lr, num_workers=args.num_workers, normal_batch_size=args.normal_batch_size,
                  adv_batch_size=args.adv_batch_size, crop_size=args.crop_size, train_filter=args.train_filter,
                  use_contrastive_loss=args.use_contrastive_loss)
    hypers.update(train_normal_root_list=args.train_normal_root_list, train_adv_root_list=args.train_adv_root_list,
                  val_normal_root_list=args.val_normal_root_list, val_adv_root_list=args.val_adv_root_list)
    checkpoint_path = args.checkpoint or os.path.join(WEIGHT_DIR, args.detector_name + '.pth')
    if not os.path.isfile(checkpoint_path):
        parser.error('Provide --checkpoint or place detector weights in weights/<detector_name>.pth')
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder_path = args.output_dir or os.path.join(BASE_DIR, 'outputs', hypers['detector_name'], hypers['detector_head'] + '_' + current_time)
    os.makedirs(folder_path, exist_ok=True)
    tensorboard_log = os.path.join(folder_path, 'tensorboard')
    logger_path = os.path.join(folder_path, 'training_log.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', filename=logger_path)
    for key, value in hypers.items():
        logging.info(f'{key}: {value}')
    torch.manual_seed(hypers['seed'])
    random.seed(hypers['seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    # create dataloaders
    train_normal_loader, train_adv_loader = create_dataloaders(args.train_normal_root_list, args.train_adv_root_list, hypers['normal_batch_size'], hypers['adv_batch_size'], hypers['num_workers'], 
                                                               model=hypers['detector_type'], train=True, 
                                                               adv_max_size=hypers['adv_max_size_train'], 
                                                               normal_max_size=hypers['normal_max_size_train'], 
                                                               crop_size=hypers['crop_size'],
                                                               filter=hypers['train_filter']
                                                               )
    val_normal_loader, val_adv_loader = create_dataloaders(args.val_normal_root_list, args.val_adv_root_list, hypers['normal_batch_size'], hypers['adv_batch_size'], hypers['num_workers'], 
                                                           model=hypers['detector_type'], train=False, 
                                                           crop_size=hypers['crop_size'], 
                                                           adv_max_size=hypers['adv_max_size_val'], 
                                                           normal_max_size=hypers['normal_max_size_val'], 
                                                           filter=hypers['val_filter'],
                                                           )
    benchmark_loader_list = None
    if args.benchmark_root:
        # create data_loader for each benchmark
        genimage_dataset = EvaluateDataset(root_list=[
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/ADM/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/BigGAN/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/Glide/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/VQDM/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/Midjourney/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/stable_diffusion_v_1_4/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/stable_diffusion_v_1_5/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/wukong/1_fake'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/ADM/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/BigGAN/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/Glide/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/VQDM/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/Midjourney/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/stable_diffusion_v_1_4/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/stable_diffusion_v_1_5/0_real'),
                                                    os.path.join(args.benchmark_root, 'genimage_test_compressed/wukong/0_real'),]
                                                    , model=hypers['detector_type'], crop_size=hypers['crop_size'], max_size=hypers['normal_max_size_val'], filter=None)
        genimage_loader = DataLoader(genimage_dataset, batch_size=hypers['normal_batch_size'], shuffle=False, num_workers=hypers['num_workers'])

        demo_dataset = EvaluateDataset(root_list=[
                                                    os.path.join(args.benchmark_root, 'demo/FLUX.1_dev'),
                                                    os.path.join(args.benchmark_root, 'demo/Infinity'),
                                                    os.path.join(args.benchmark_root, 'demo/PA_alpha'),
                                                    os.path.join(args.benchmark_root, 'demo/SDXL_1.0'),
                                                    os.path.join(args.benchmark_root, 'demo/SD_2.1'),
                                                    os.path.join(args.benchmark_root, 'demo/SD_3'),
                                                    os.path.join(args.benchmark_root, 'demo/real'),
                                                    os.path.join(args.benchmark_root, 'demo/real'),
                                                    os.path.join(args.benchmark_root, 'demo/real'),
                                                    os.path.join(args.benchmark_root, 'demo/real'),
                                                    os.path.join(args.benchmark_root, 'demo/real'),
                                                    os.path.join(args.benchmark_root, 'demo/real'),]
                                                    , model=hypers['detector_type'], crop_size=hypers['crop_size'], max_size=hypers['normal_max_size_val'], filter=None)
        demo_loader = DataLoader(demo_dataset, batch_size=hypers['normal_batch_size'], shuffle=False, num_workers=hypers['num_workers'])

        synthbuster_dataset = EvaluateDataset(root_list=[
                                                    os.path.join(args.benchmark_root, 'synthbuster/dalle2'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/dalle3'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/firefly'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/glide'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/midjourney-v5'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/stable-diffusion-1-3'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/stable-diffusion-1-4'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/stable-diffusion-2'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/stable-diffusion-xl'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),
                                                    os.path.join(args.benchmark_root, 'synthbuster/real-crop'),]
                                                    , model=hypers['detector_type'], crop_size=hypers['crop_size'], max_size=hypers['normal_max_size_val'], filter=None)
        synthbuster_loader = DataLoader(synthbuster_dataset, batch_size=hypers['normal_batch_size'], shuffle=False, num_workers=hypers['num_workers'])

        chameleon_dataset = EvaluateDataset(root_list=[
                                                    os.path.join(args.benchmark_root, 'chameleon/test/1_fake'),
                                                    os.path.join(args.benchmark_root, 'chameleon/test/0_real'),]
                                                    , model=hypers['detector_type'], crop_size=hypers['crop_size'], max_size=None, filter=None, fake_equal_real=False)
        chameleon_loader = DataLoader(chameleon_dataset, batch_size=hypers['normal_batch_size'], shuffle=False, num_workers=hypers['num_workers'])

        synthwildx_dataset = EvaluateDataset(root_list=[
                                                    os.path.join(args.benchmark_root, 'synthwildx/dalle3'),
                                                    os.path.join(args.benchmark_root, 'synthwildx/firefly'),
                                                    os.path.join(args.benchmark_root, 'synthwildx/midjourney_v5'),
                                                    os.path.join(args.benchmark_root, 'synthwildx/real'),
                                                    os.path.join(args.benchmark_root, 'synthwildx/real'),
                                                    os.path.join(args.benchmark_root, 'synthwildx/real')]
                                                    , model=hypers['detector_type'], crop_size=hypers['crop_size'], max_size=hypers['normal_max_size_val'], filter=None)
        synthwildx_loader = DataLoader(synthwildx_dataset, batch_size=hypers['normal_batch_size'], shuffle=False, num_workers=hypers['num_workers'])

        wildrf_dataset = EvaluateDataset(root_list=[
                                                    os.path.join(args.benchmark_root, 'WildRF/test/facebook/1_fake'),
                                                    os.path.join(args.benchmark_root, 'WildRF/test/facebook/0_real'),
                                                    os.path.join(args.benchmark_root, 'WildRF/test/reddit/1_fake'),
                                                    os.path.join(args.benchmark_root, 'WildRF/test/reddit/0_real'),
                                                    os.path.join(args.benchmark_root, 'WildRF/test/twitter/1_fake'),
                                                    os.path.join(args.benchmark_root, 'WildRF/test/twitter/0_real'),]
                                                    , model=hypers['detector_type'], crop_size=hypers['crop_size'], max_size=hypers['normal_max_size_val'], filter=None)
        wildrf_loader = DataLoader(wildrf_dataset, batch_size=hypers['normal_batch_size'], shuffle=False, num_workers=hypers['num_workers'])

        benchmark_loader_list = [genimage_loader, demo_loader, synthbuster_loader, chameleon_loader, synthwildx_loader, wildrf_loader]


    # load detector
    if hypers['detector_name'] == 'resnet50':
        model_path = checkpoint_path
        checkpoint = torch.load(model_path, map_location='cpu')
        if hypers['detector_head'] == 'mlp':
            detector = resnet50(num_classes=1, classifier_type='mlp')
            detector.load_state_dict(checkpoint['model_state_dict'],strict=False)
        else:
            detector = resnet50(num_classes=1)
            detector.load_state_dict(checkpoint['model_state_dict'],strict=True)
            
    elif hypers['detector_name'] == 'dino':
        backbone_path = args.backbone_path or 'facebook/dinov2-with-registers-large'
        detector = dino_classifier(model_name=backbone_path, classifier_type=hypers['detector_head'])
        checkpoint_path = args.checkpoint or os.path.join(WEIGHT_DIR, args.detector_name + ".pth")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        detector.load_state_dict(checkpoint['model_state_dict'],strict=True)
        
    # create trainer
    trainer = Trainer(detector, 
                      train_normal_loader, 
                      train_adv_loader, 
                      val_normal_loader, 
                      val_adv_loader, 
                      hypers,
                      log_dir=tensorboard_log,
                      val_normal_loader_list=benchmark_loader_list)
    
     # training loop
    for epoch in range(hypers['epoch']):
        trainer.train_epoch()
    
    if trainer.writer:
        trainer.writer.close()
    print('Training completed!')
            
                
