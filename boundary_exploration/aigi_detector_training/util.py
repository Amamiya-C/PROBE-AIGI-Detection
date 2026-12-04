import torch 
import torch.nn.functional as F

def float_int_float_simulate(image_tensor):
    # [0,1] -> [0,255]
    image_tensor = image_tensor * 255.0
    # float -> int -> float
    image_tensor += image_tensor.round().detach() - image_tensor.detach()
    # [0,255] -> [0,1]
    image_tensor = image_tensor / 255.0
    return image_tensor

def process_wo_resize(image_tensor, crop_size=(224, 224), crop_mode='center', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    # image_tensor : [B, C, H, W]
    image_tensor = float_int_float_simulate(image_tensor)
    
    if crop_mode == 'center':
        height, width = image_tensor.shape[2], image_tensor.shape[3]
        top = (height - crop_size[0]) // 2
        left = (width - crop_size[1]) // 2
        cropped_tensor = image_tensor[:, :, top:top+crop_size[0], left:left+crop_size[1]]
    
    
    mean = torch.tensor(mean, device=image_tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=image_tensor.device).view(1, 3, 1, 1)
    normalized_tensor = (cropped_tensor - mean) / std
    return normalized_tensor

def process_w_resize(image_tensor, resize_size=(256,256), crop_size=None, crop_mode='center', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    # image_tensor : [B, C, H, W]
    image_tensor = float_int_float_simulate(image_tensor)
    
    resized_tensor = F.interpolate(
        image_tensor, 
        size=resize_size, 
        mode='bilinear', 
        align_corners=True
    )

    if crop_size is not None:
        assert crop_size[0] <= resized_tensor.shape[2], "crop 高度不能超过 resize 后的高度"
        assert crop_size[1] <= resized_tensor.shape[3], "crop 宽度不能超过 resize 后的宽度"
        
        if crop_mode=='center':
            height, width = resized_tensor.shape[2], resized_tensor.shape[3]
            top = (height - crop_size[0]) // 2
            left = (width - crop_size[1]) // 2
            cropped_tensor = resized_tensor[:, :, top:top+224, left:left+224]
            processed_tensor = cropped_tensor
        else:
            B, C, H, W = resized_tensor.shape
            top = torch.randint(0, H - crop_size[0] + 1, (B,), device=image_tensor.device)
            left = torch.randint(0, W - crop_size[1] + 1, (B,), device=image_tensor.device)
            
            cropped_tensor = []
            for i in range(B):
                crop = resized_tensor[i:i+1, :, top[i]:top[i]+crop_size[0], left[i]:left[i]+crop_size[1]]
                cropped_tensor.append(crop)
            processed_tensor = torch.cat(cropped_tensor, dim=0)
    else:
        processed_tensor = resized_tensor
    
    mean = torch.tensor(mean, device=image_tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=image_tensor.device).view(1, 3, 1, 1)
    normalized_tensor = (processed_tensor - mean) / std
    
    return normalized_tensor
