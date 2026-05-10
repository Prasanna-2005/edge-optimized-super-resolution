import os
import torch
import torch.nn as nn
from v9 import SPANMobilePlus

def count_flops(model, input_size=(1, 3, 256, 256), device="cpu"):
    """
    Count FLOPs (multiply-accumulate ops) for all deployed Conv2d layers.
    FLOPs per Conv2d = 2 * Cout * Hout * Wout * (Cin/groups * Kh * Kw)
    """
    hooks = []
    flops_list = []

    def hook_fn(module, inp, out, name):
        if isinstance(module, nn.Conv2d):
            # Skip training-only sub-convolutions inside Conv3XC
            if ".conv." in name or ".sk." in name:
                return
            batch, cout, hout, wout = out.shape
            cin = module.in_channels
            kh, kw = module.kernel_size
            groups = module.groups
            # FLOPs = 2 * Cout * Hout * Wout * (Cin/groups * Kh * Kw)
            flops = 2 * cout * hout * wout * (cin // groups) * kh * kw
            if module.bias is not None:
                flops += cout * hout * wout 
            flops_list.append((name, flops))

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            h = module.register_forward_hook(lambda m, i, o, n=name: hook_fn(m, i, o, n))
            hooks.append(h)

    dummy = torch.randn(*input_size).to(device)
    with torch.no_grad():
        model(dummy)

    for h in hooks:
        h.remove()

    total_flops = sum(f for _, f in flops_list)
    return total_flops, flops_list

def main():
    # Model configuration
    feature_channels = 26 # Standard for v9
    device = torch.device("cpu")
    
    print(f"Initializing SPAN-Mobile+ (nf={feature_channels})...")
    model = SPANMobilePlus(feature_channels=feature_channels).to(device)
    model.eval()

    # Re-parameterize for deployment (merging branches)
    for m in model.modules():
        if hasattr(m, "update_params"):
            m.update_params()

    # Calculate for standard 256x256 input
    input_resolution = (256, 256)
    input_size = (1, 3, *input_resolution)
    
    print(f"Calculating FLOPs for input resolution: {input_resolution}...")
    total_flops, details = count_flops(model, input_size, device)

    print("\n" + "="*50)
    print(f"{'Layer Name':<35} {'FLOPs':>12}")
    print("="*50)
    for name, f in details:
        if f > 1e6:
            print(f"{name:<35} {f/1e6:>10.2f} M")
        else:
            print(f"{name:<35} {f:>12,}")
    
    print("-" * 50)
    print(f"{'TOTAL FLOPs':<35} {total_flops/1e9:>10.3f} G")
    print("="*50)

if __name__ == "__main__":
    main()
