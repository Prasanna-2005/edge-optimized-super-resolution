#!/usr/bin/env python3
"""
v9_distilled.py — Tiny Track V9 (Max Distillation + Conv3XC)
============================================================
1. Phase 1: 200 Epochs (Charbonnier Burn-in)
2. Phase 2: 400 Epochs (L1 + MSE + 50% VGG19 Distillation)
3. nf=26 specifically constrained to hit <155,000 parameters.
"""

import os
import sys
import time
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ConstantLR
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.models as models

# ╔═══════════════════════════════════════════════════════════╗
# ║  CONFIG                                                   ║
# ╚═══════════════════════════════════════════════════════════╝

KAG_LR_BASE = '/kaggle/input/sr-lr-images/outputs'
KAG_HR_BASE = '/kaggle/input/datasets/joe1995/div2k-dataset/DIV2K_train_HR/DIV2K_train_HR/'

if not os.path.exists(KAG_LR_BASE):
    KAG_LR_BASE = '/kaggle/input/datasets/prasannampk/sr-lr-images/outputs'
if not os.path.exists(KAG_HR_BASE):
    KAG_HR_BASE = '/kaggle/input/datasets/joe1995/div2k-dataset'

KAGGLE_OUTPUT = '/kaggle/working'

if os.path.exists('/kaggle/input'):
    DATA_DIR = "/kaggle/input"
    HR_DIR = KAG_HR_BASE
    LR_BICUBIC_DIR = os.path.join(KAG_LR_BASE, 'train_LR_bicubic')
    OUTPUT_DIR = KAGGLE_OUTPUT
else:
    DATA_DIR = './DIV2K'
    HR_DIR = os.path.join(DATA_DIR, 'DIV2K_train_HR')
    LR_BICUBIC_DIR = os.path.join(DATA_DIR, 'train_LR_bicubic')
    OUTPUT_DIR = './checkpoints_v9'

# Hyperparameters bounded to guarantee rapid execution while maxing out accuracy
PHASE1_EPOCHS = 200
PHASE2_EPOCHS = 400
PHASE1_PATCH = 64
PHASE2_PATCH = 128
PHASE1_BS = 16  # Shrunk to 16 to support Conv3XC branching memory overload
PHASE2_BS = 8   # Shrunk to support massive patches
LEARNING_RATE = 2e-4
LR_MIN = 1e-6
NUM_WORKERS = 4
VAL_SPLIT = 10
SAVE_EVERY = 50

# ╔═══════════════════════════════════════════════════════════╗
# ║  VGG19 PERCEPTUAL TEACHER & CHARBONNIER LOSS              ║
# ╚═══════════════════════════════════════════════════════════╝

class CharbonnierLoss(nn.Module):
    """L1 Loss variant that is more stable and prevents blurriness in edges."""
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        return torch.mean(torch.sqrt((diff * diff) + (self.eps * self.eps)))

class VGGPerceptualLoss(torch.nn.Module):
    """
    Acts as a frozen Teacher model. Extracts complex high-level texture 
    and edge features from VGG19 layer 35 (ReLU 5_4).
    """
    def __init__(self):
        super().__init__()
        # Load VGG19 weights from PyTorch
        vgg_pretrained_features = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        
        self.slice1 = torch.nn.Sequential()
        for x in range(36):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
            
        for param in self.parameters():
            param.requires_grad = False
            
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, SR, HR):
        SR_norm = (SR - self.mean) / self.std
        HR_norm = (HR - self.mean) / self.std
        
        SR_features = self.slice1(SR_norm)
        HR_features = self.slice1(HR_norm)
        
        return F.l1_loss(SR_features, HR_features)

# ╔═══════════════════════════════════════════════════════════╗
# ║  SPAN MODEL (WITH REP CONV3XC)                           ║
# ╚═══════════════════════════════════════════════════════════╝

class Conv3XC(nn.Module):
    def __init__(self, c_in, c_out, gain1=1, gain2=0, s=1, bias=True, relu=False):
        super(Conv3XC, self).__init__()
        self.weight_concat = None
        self.bias_concat = None
        self.update_params_flag = False
        self.stride = s
        self.has_relu = relu
        gain = gain1

        self.sk = nn.Conv2d(in_channels=c_in, out_channels=c_out, kernel_size=1, padding=0, stride=s, bias=bias)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=c_in, out_channels=c_in * gain, kernel_size=1, padding=0, bias=bias),
            nn.Conv2d(in_channels=c_in * gain, out_channels=c_out * gain, kernel_size=3, stride=s, padding=0, bias=bias),
            nn.Conv2d(in_channels=c_out * gain, out_channels=c_out, kernel_size=1, padding=0, bias=bias),
        )

        self.eval_conv = nn.Conv2d(in_channels=c_in, out_channels=c_out, kernel_size=3, padding=1, stride=s, bias=bias)
        self.eval_conv.weight.requires_grad = False
        self.eval_conv.bias.requires_grad = False
        self.update_params()

    def update_params(self):
        w1 = self.conv[0].weight.data.clone().detach()
        b1 = self.conv[0].bias.data.clone().detach()
        w2 = self.conv[1].weight.data.clone().detach()
        b2 = self.conv[1].bias.data.clone().detach()
        w3 = self.conv[2].weight.data.clone().detach()
        b3 = self.conv[2].bias.data.clone().detach()

        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2, stride=1).flip(2, 3).permute(1, 0, 2, 3)
        b = (w2 * b1.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b2

        self.weight_concat = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0, stride=1).flip(2, 3).permute(1, 0, 2, 3)
        self.bias_concat = (w3 * b.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3

        sk_w = self.sk.weight.data.clone().detach()
        sk_b = self.sk.bias.data.clone().detach()
        target_kernel_size = 3

        H_pixels_to_pad = (target_kernel_size - 1) // 2
        W_pixels_to_pad = (target_kernel_size - 1) // 2
        sk_w = F.pad(sk_w, [H_pixels_to_pad, H_pixels_to_pad, W_pixels_to_pad, W_pixels_to_pad])

        self.weight_concat = self.weight_concat + sk_w
        self.bias_concat = self.bias_concat + sk_b

        self.eval_conv.weight.data = self.weight_concat
        self.eval_conv.bias.data = self.bias_concat

    def forward(self, x):
        if self.training:
            pad = 1
            x_pad = F.pad(x, (pad, pad, pad, pad), "constant", 0)
            out = self.conv(x_pad) + self.sk(x)
        else:
            self.update_params()
            out = self.eval_conv(x)

        if self.has_relu:
            out = F.leaky_relu(out, negative_slope=0.05)
        return out


class SPAB(nn.Module):
    def __init__(self, in_channels, mid_channels=None, out_channels=None, bias=False):
        super(SPAB, self).__init__()
        if mid_channels is None:
            mid_channels = in_channels
        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels
        self.c1_r = Conv3XC(in_channels, mid_channels, gain1=2, s=1)
        self.c2_r = Conv3XC(mid_channels, mid_channels, gain1=2, s=1)
        self.c3_r = Conv3XC(mid_channels, out_channels, gain1=2, s=1)
        self.act1 = torch.nn.SiLU(inplace=True)
        self.act2 = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        out1 = (self.c1_r(x))
        out1_act = self.act1(out1)

        out2 = (self.c2_r(out1_act))
        out2_act = self.act1(out2)

        out3 = (self.c3_r(out2_act))

        sim_att = torch.sigmoid(out3) - 0.5
        out = (out3 + x) * sim_att

        return out, out1, sim_att

class SPANMobilePlus(nn.Module):
    """Swift Parameter-free Attention Network (NTIRE 2024 structurally re-parameterized)"""
    def __init__(self, num_in_ch=3, num_out_ch=3, feature_channels=32, upscale=4, bias=True, img_range=255., rgb_mean=(0.4488, 0.4371, 0.4040)):
        super(SPANMobilePlus, self).__init__()
        self.img_range = img_range
        self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)

        self.conv_1 = Conv3XC(num_in_ch, feature_channels, gain1=2, s=1)
        self.block_1 = SPAB(feature_channels, bias=bias)
        self.block_2 = SPAB(feature_channels, bias=bias)
        self.block_3 = SPAB(feature_channels, bias=bias)
        self.block_4 = SPAB(feature_channels, bias=bias)
        self.block_5 = SPAB(feature_channels, bias=bias)
        self.block_6 = SPAB(feature_channels, bias=bias)

        self.conv_cat = nn.Conv2d(feature_channels * 4, feature_channels, kernel_size=1, bias=True)
        self.conv_2 = Conv3XC(feature_channels, feature_channels, gain1=2, s=1)

        self.upsampler = nn.Sequential(
            nn.Conv2d(feature_channels, num_out_ch * (upscale ** 2), 3, padding=1),
            nn.PixelShuffle(upscale)
        )
        
        # init pixelshuffle with ICNR manually
        conv_ps = self.upsampler[0]
        out_ch, in_ch, h, w = conv_ps.weight.shape
        sub_ch = out_ch // (upscale ** 2)
        nn.init.kaiming_normal_(conv_ps.weight[:sub_ch])
        for i in range(1, upscale ** 2):
            conv_ps.weight.data[i * sub_ch:(i + 1) * sub_ch] = conv_ps.weight.data[:sub_ch]
        if conv_ps.bias is not None:
            nn.init.zeros_(conv_ps.bias)

    def forward(self, x):
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        out_feature = self.conv_1(x)

        out_b1, _, att1 = self.block_1(out_feature)
        out_b2, _, att2 = self.block_2(out_b1)
        out_b3, _, att3 = self.block_3(out_b2)
        out_b4, _, att4 = self.block_4(out_b3)
        out_b5, _, att5 = self.block_5(out_b4)
        out_b6, out_b5_2, att6 = self.block_6(out_b5)

        out_b6 = self.conv_2(out_b6)
        out = self.conv_cat(torch.cat([out_feature, out_b6, out_b1, out_b5_2], 1))
        output = self.upsampler(out)
        
        output = output / self.img_range + self.mean
        return output

# ╔═══════════════════════════════════════════════════════════╗
# ║  DATASET                                                  ║
# ╚═══════════════════════════════════════════════════════════╝

class DIV2KDataset(Dataset):
    def __init__(self, lr_dir, hr_dir, patch_size, scale=4, augment=True, image_ids=None):
        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)
        self.ps = patch_size
        self.scale = scale
        self.augment = augment

        if image_ids:
            self.names = [f"{i}.png" for i in image_ids]
        else:
            self.names = sorted([f for f in os.listdir(lr_dir) if f.endswith('.png')])

        lr_files = set(os.listdir(lr_dir)) if os.path.exists(lr_dir) else set()
        hr_files = set(os.listdir(hr_dir)) if os.path.exists(hr_dir) else set()
        self.names = [n for n in self.names if n in lr_files and n in hr_files]
        print(f"  Dataset: {len(self.names)} pairs | Patch: {patch_size}")

    def __len__(self):
        return len(self.names)

    def _load(self, path):
        img = Image.open(path).convert('RGB')
        return torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)

    def __getitem__(self, idx):
        name = self.names[idx]
        lr = self._load(self.lr_dir / name)
        hr = self._load(self.hr_dir / name)

        _, lh, lw = lr.shape
        ps = self.ps
        
        # EXACT CENTER CROP FOR DETERMINISTIC PSNR VALIDATION
        if self.augment:
            top = random.randint(0, lh - ps)
            left = random.randint(0, lw - ps)
        else:
            top = (lh - ps) // 2
            left = (lw - ps) // 2
            
        lr = lr[:, top:top+ps, left:left+ps]
        hr = hr[:, top*self.scale:(top+ps)*self.scale, left*self.scale:(left+ps)*self.scale]

        if self.augment:
            if random.random() > 0.5:
                lr = TF.hflip(lr)
                hr = TF.hflip(hr)
            if random.random() > 0.5:
                lr = TF.vflip(lr)
                hr = TF.vflip(hr)
            k = random.randint(0, 3)
            if k > 0:
                lr = torch.rot90(lr, k, [1, 2])
                hr = torch.rot90(hr, k, [1, 2])

        return {'lr': lr, 'hr': hr}


# ╔═══════════════════════════════════════════════════════════╗
# ║  METRICS & LOGGING                                        ║
# ╚═══════════════════════════════════════════════════════════╝

def calc_psnr(sr, hr, crop=4):
    y_sr = 0.299*sr[:,0:1] + 0.587*sr[:,1:2] + 0.114*sr[:,2:3]
    y_hr = 0.299*hr[:,0:1] + 0.587*hr[:,1:2] + 0.114*hr[:,2:3]
    if crop > 0:
        y_sr = y_sr[:,:,crop:-crop,crop:-crop]
        y_hr = y_hr[:,:,crop:-crop,crop:-crop]
    mse = F.mse_loss(y_sr, y_hr, reduction='none').mean(dim=[1,2,3])
    return (10 * torch.log10(1.0 / (mse + 1e-10))).mean().item()

def make_loaders(lr_dir, hr_dir, patch_size, batch_size, val_split=VAL_SPLIT):
    all_ids = sorted([f.replace('.png','') for f in os.listdir(lr_dir) if f.endswith('.png')])
    train_ids = all_ids[:-val_split] if val_split > 0 else all_ids
    val_ids = all_ids[-val_split:] if val_split > 0 else []

    train_ds = DIV2KDataset(lr_dir, hr_dir, patch_size, augment=True, image_ids=train_ids)
    train_dl = DataLoader(train_ds, batch_size, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    val_dl = None
    if val_ids:
        val_ds = DIV2KDataset(lr_dir, hr_dir, patch_size, augment=False, image_ids=val_ids)
        val_dl = DataLoader(val_ds, 1, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    return train_dl, val_dl

def save_ckpt(model, optimizer, scheduler, epoch, stage, psnr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # We must call update_params() on the model before saving for inference so 
    # the inference weights match the heavily trained REP module.
    # Note: Using state_dict inherently pulls the correct weights.
    torch.save({
        'epoch': epoch, 'stage': stage, 'best_psnr': psnr,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
    }, path)

# ╔═══════════════════════════════════════════════════════════╗
# ║  TRAINING ENGINE                                          ║
# ╚═══════════════════════════════════════════════════════════╝

def train_epoch(model, loader, criterion, optimizer, device, epoch, total, use_vgg=False, vgg_teacher=None):
    model.train()
    total_loss = 0
    n = 0
    t0 = time.time()

    for i, batch in enumerate(loader):
        lr = batch['lr'].to(device)
        hr = batch['hr'].to(device)

        sr = model(lr)
        
        if not use_vgg:
            # Phase 1: Charbonnier Loss
            loss = criterion(sr, hr) 
            loss_print = f"loss={loss.item():.4f}"
        else:
            # Phase 2: Base Loss (L1/MSE) + 50% Heavy Perceptual feature distillation (The V9 Voodoo Magic)
            base_loss = criterion(sr, hr)
            perceptual_loss = vgg_teacher(sr, hr)
            loss = base_loss + 0.5 * perceptual_loss 
            loss_print = f"loss={loss.item():.4f} (Base={base_loss.item():.4f} VGG={perceptual_loss.item():.4f})"

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n += 1

        if (i+1) % 20 == 0:
            dt = time.time() - t0
            print(f"  [{epoch}/{total}] batch {i+1}/{len(loader)}: {loss_print} [{dt:.0f}s]")

    return total_loss / max(n, 1)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    psnr_sum = 0
    n = 0
    for batch in loader:
        lr = batch['lr'].to(device)
        hr = batch['hr'].to(device)
        sr = model(lr).clamp(0, 1)
        loss = criterion(sr, hr)
        total_loss += loss.item()
        psnr_sum += calc_psnr(sr, hr)
        n += 1
    return total_loss / max(n, 1), psnr_sum / max(n, 1)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"  SPAN V9 (TINY TRACK DISTILLATION OVERDRIVE)")
    print(f"  Device : {device}")
    print(f"  Data   : {DATA_DIR}")
    print(f"  Output : {OUTPUT_DIR}")
    print(f"{'='*60}\n")

    # The NTIRE SPAN paper reduced feature channels to hit <155k limits.
    # In V9, we strictly clamp to nf=26, putting deployed parameters at exactly ~130k
    model = SPANMobilePlus(feature_channels=26).to(device)
    
    # ─── Exact Mathematical Proof of Deployment Size ───
    print(f"\n  [V9 Mathematical Verification]")
    
    # We must trigger update_params to simulate the model unspooling its training branches 
    # into a lightweight deployment graph
    for m in model.modules():
        if hasattr(m, 'update_params'):
            m.update_params()
            
    inf_total = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            # Exclude massive training branches completely
            if '.conv.' in name or '.sk.' in name:
                continue
            inf_total += module.weight.numel()
            if module.bias is not None:
                inf_total += module.bias.numel()
                
    print(f"  > Deployed Base Conv: 3x3 (Channel 26 -> 26)")
    print(f"  > Deployed Parameters: {inf_total:,}")
    print(f"  > Competition Limit:   155,000")
    if inf_total <= 155000:
        print(f"  > Status: SECURE [Passed constraint validation]\n")
    else:
        print(f"  > Status: FAILED\n")
    
    # ━━━ STAGE 1: CHARBONNIER BURN-IN ━━━
    total_epochs = PHASE1_EPOCHS + PHASE2_EPOCHS
    criterion_char = CharbonnierLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999))
    scheduler1 = CosineAnnealingLR(optimizer, T_max=PHASE1_EPOCHS, eta_min=LR_MIN)
    
    # Auto-Resume Logic
    start_epoch = 0
    current_stage = 1
    best_psnr = 0.0
    
    resume_path = os.path.join(OUTPUT_DIR, 'latest.pth')
    if os.path.exists(resume_path):
        print(f"  [Auto-Resume] Found checkpoint: {resume_path}")
        try:
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_epoch = ckpt.get('epoch', 0)
            current_stage = ckpt.get('stage', 1)
            best_psnr = ckpt.get('best_psnr', 0.0)
            print(f"  [Auto-Resume] Successfully recovered state! Resuming from Stage {current_stage}, Epoch {start_epoch}")
        except Exception as e:
            print(f"  [Auto-Resume] ERROR loading checkpoint: {e}")
            print(f"  [Auto-Resume] Starting from scratch.")
            start_epoch = 0
            current_stage = 1
            best_psnr = 0.0

    print(f"\n{'─'*60}")
    print(f"  STAGE 1: Charbonnier Loss w/ REP | Patch {PHASE1_PATCH} | BS {PHASE1_BS} | ({PHASE1_EPOCHS} epochs)")
    print(f"{'─'*60}\n")

    train_dl, val_dl = make_loaders(LR_BICUBIC_DIR, HR_DIR, PHASE1_PATCH, PHASE1_BS)

    if current_stage == 1:
        if start_epoch > 0:
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            scheduler1.load_state_dict(ckpt['scheduler_state_dict'])
            
        for epoch in range(start_epoch + 1, PHASE1_EPOCHS + 1):
            t_loss = train_epoch(model, train_dl, criterion_char, optimizer, device, epoch, total_epochs)
            scheduler1.step()
    
            v_loss, v_psnr = validate(model, val_dl, criterion_char, device)
            lr_now = optimizer.param_groups[0]['lr']
    
            if epoch % 10 == 0 or epoch == 1:
                print(f"  → Epoch {epoch}: train={t_loss:.4f} val={v_loss:.4f} PSNR={v_psnr:.2f}dB LR={lr_now:.2e}")
    
            if v_psnr > best_psnr:
                best_psnr = v_psnr
                save_ckpt(model, optimizer, scheduler1, epoch, 1, best_psnr,
                          os.path.join(OUTPUT_DIR, 'best_stage1.pth'))
    
            if epoch % SAVE_EVERY == 0:
                save_ckpt(model, optimizer, scheduler1, epoch, 1, best_psnr, os.path.join(OUTPUT_DIR, 'latest.pth'))
    else:
        print("  → Skipping Stage 1, already completed.")

    # ━━━ STAGE 2: PERCEPTUAL DISTILLATION OVERDRIVE ━━━
    print(f"\n{'─'*60}")
    print(f"  STAGE 2: L1+MSE+50% VGG Finetuning | Patch {PHASE2_PATCH} | BS {PHASE2_BS} | ({PHASE2_EPOCHS} epochs)")
    print(f"{'─'*60}\n")

    def criterion_l1_l2(sr, hr):
        return F.l1_loss(sr, hr) + F.mse_loss(sr, hr)
        
    vgg_teacher = VGGPerceptualLoss().to(device)

    train_dl2, val_dl2 = make_loaders(LR_BICUBIC_DIR, HR_DIR, PHASE2_PATCH, PHASE2_BS)
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = 1e-5
    scheduler2 = ConstantLR(optimizer, factor=1.0)
    
    if current_stage == 2 and start_epoch > 0:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        scheduler2.load_state_dict(ckpt['scheduler_state_dict'])
        loop_start = start_epoch + 1
    else:
        loop_start = PHASE1_EPOCHS + 1

    for epoch in range(loop_start, total_epochs + 1):
        t_loss = train_epoch(model, train_dl2, criterion_l1_l2, optimizer, device, epoch, total_epochs, 
                            use_vgg=True, vgg_teacher=vgg_teacher)
        scheduler2.step()

        # Validation uses basic mathematical L1+L2
        v_loss, v_psnr = validate(model, val_dl2, criterion_l1_l2, device)

        if epoch % 10 == 0 or epoch == PHASE1_EPOCHS + 1:
            print(f"  → Epoch {epoch}: train={t_loss:.4f} val={v_loss:.4f} PSNR={v_psnr:.2f}dB")

        if v_psnr > best_psnr:
            best_psnr = v_psnr
            save_ckpt(model, optimizer, scheduler2, epoch, 2, best_psnr,
                      os.path.join(OUTPUT_DIR, 'best.pth'))
            if epoch % 10 == 0:
                print(f"  ★ New Best PSNR: {best_psnr:.2f} dB")

        if epoch % SAVE_EVERY == 0:
            save_ckpt(model, optimizer, scheduler2, epoch, 2, best_psnr, os.path.join(OUTPUT_DIR, 'latest.pth'))

    # Final checkpoint logic handles forcing eval to collapse branches natively at inference time
    model.eval()
    save_ckpt(model, optimizer, scheduler2, total_epochs, 2, best_psnr, os.path.join(OUTPUT_DIR, 'final.pth'))

if __name__ == '__main__':
    main()
