import torch
from v9 import SPANMobilePlus

print("\nCalculating nf=26")
model2 = SPANMobilePlus(feature_channels=26)
total2 = 0
for name, module in model2.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        if '.conv.' in name or '.sk.' in name:
            continue
        p = module.weight.numel()
        if module.bias is not None:
            p += module.bias.numel()
        print(f"{name.ljust(30)} : {p:,}")
        total2 += p
print(f"Total Deployed (nf=26): {total2:,}")
