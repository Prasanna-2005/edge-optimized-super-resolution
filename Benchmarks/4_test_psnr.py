import os
import glob
import torch
import numpy as np
import cv2

from v9 import SPANMobilePlus

def calculate_psnr(img1, img2):
    # Standard PSNR on Y channel
    if img1.shape != img2.shape:
        raise ValueError(f'Image shapes are different: {img1.shape}, {img2.shape}.')
    img1_y = cv2.cvtColor(img1, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    img2_y = cv2.cvtColor(img2, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    
    mse = np.mean((img1_y - img2_y) ** 2)
    if mse == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_ssim(img1, img2):
    # Simplified SSIM for case where skimage is missing
    # In competitive benchmarks, skimage.metrics.ssim is preferred,
    # but we use a robust OpenCV implementation if skimage is gone.
    img1_y = cv2.cvtColor(img1, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    img2_y = cv2.cvtColor(img2, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    
    # Constants for SSIM
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    
    mu1 = cv2.filter2D(img1_y, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2_y, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = cv2.filter2D(img1_y**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2_y**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1_y * img2_y, -1, window)[5:-5, 5:-5] - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def evaluate_dataset(model, device, base_dir, dataset_name):
    hr_dir = os.path.join(base_dir, 'HR', dataset_name)
    lr_dir = os.path.join(base_dir, 'LR', dataset_name)
    
    hr_files = sorted(glob.glob(os.path.join(hr_dir, '*.png')))
    if not hr_files:
        print(f"Warning: No images found for {dataset_name} at {hr_dir}")
        return 0, 0
    
    psnr_list, ssim_list = [], []
    
    for hr_path in hr_files:
        basename = os.path.basename(hr_path)
        lr_path = os.path.join(lr_dir, basename)
        
        # Fallback for naming variations
        if not os.path.exists(lr_path):
            name, ext = os.path.splitext(basename)
            lr_path = os.path.join(lr_dir, f"{name}x4{ext}")
            
        hr_img = cv2.imread(hr_path)
        lr_img = cv2.imread(lr_path)
        
        if lr_img is None:
            continue
            
        lr_rgb = cv2.cvtColor(lr_img, cv2.COLOR_BGR2RGB)
        lr_tensor = torch.from_numpy(lr_rgb.transpose((2, 0, 1))).float() / 255.0
        lr_tensor = lr_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            sr_tensor = model(lr_tensor).clamp(0, 1)
            
        sr_rgb = (sr_tensor.squeeze(0).cpu().numpy().transpose((1, 2, 0)) * 255.0).round().astype(np.uint8)
        sr_bgr = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)
        
        h, w, _ = sr_bgr.shape
        hr_img = hr_img[:h, :w, :]
        
        # Shave 4 pixels from edges
        shave = 4
        hr_img = hr_img[shave:-shave, shave:-shave, :]
        sr_bgr = sr_bgr[shave:-shave, shave:-shave, :]
        
        psnr_list.append(calculate_psnr(hr_img, sr_bgr))
        ssim_list.append(calculate_ssim(hr_img, sr_bgr))
        
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    print(f"[{dataset_name}] PSNR: {avg_psnr:.2f} dB, SSIM: {avg_ssim:.4f}")
    return avg_psnr, avg_ssim

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    workspace = '/home/prasanna/Desktop/SEM_6/MPA/PROJECT/3-SR_EDGE'
    ckpt_path = os.path.join(workspace, 'trained_models/checkpoints_v9/best.pth')
    
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt.get('params_ema', ckpt.get('params', ckpt)))
    
    nf = 0
    if 'conv_1.sk.weight' in state_dict:
        nf = state_dict['conv_1.sk.weight'].shape[0]
    elif 'sfe.weight' in state_dict:
        nf = state_dict['sfe.weight'].shape[0]
    else:
        nf = 26 # Default
        
    model = SPANMobilePlus(feature_channels=nf).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    
    for m in model.modules():
        if hasattr(m, 'update_params'):
            m.update_params()
    
    test_base = os.path.join(workspace, 'TEST/SET_5_14_BSD100')
    
    datasets = ['Set5', 'Set14', 'BSD100']
    psnr_scores = []
    ssim_scores = []
    
    print("="*40)
    print("      SPAN-Mobile+ Metrics Benchmarking")
    print("="*40)
    
    for ds in datasets:
        p, s = evaluate_dataset(model, device, test_base, ds)
        if p > 0:
            psnr_scores.append(p)
            ssim_scores.append(s)
            
    if psnr_scores:
        final_psnr = np.mean(psnr_scores)
        final_ssim = np.mean(ssim_scores)
        print("="*40)
        print(f"★ FINAL AVERAGE PSNR: {final_psnr:.2f} dB")
        print(f"★ FINAL AVERAGE SSIM: {final_ssim:.4f}")
        print("="*40)

if __name__ == '__main__':
    main()

