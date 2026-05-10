import torch
import numpy as np

from v9 import SPANMobilePlus

def get_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('params_ema', ckpt.get('params', ckpt.get('model_state_dict', ckpt)))
    
    nf = 0
    if 'conv_1.sk.weight' in state_dict:
        nf = state_dict['conv_1.sk.weight'].shape[0]
    elif 'sfe.weight' in state_dict:
        nf = state_dict['sfe.weight'].shape[0]
        
    model = SPANMobilePlus(feature_channels=nf).to(device)
    model.load_state_dict(state_dict)
    
    # CRITICAL: Prepare for actual deployment measurement
    model.eval()
    for m in model.modules():
        if hasattr(m, 'update_params'):
            m.update_params()
    print(nf)
    return model, nf

def main():
    if not torch.cuda.is_available():
        print("WARNING: GPU is not available. Runtime benchmarks MUST be done on a GPU server (like T4 or A100). CPU timing is wildly inaccurate for SOTA papers.")
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
        
    our_v9_path = './trained_models/checkpoints_v9/best.pth'
    print(f"Loading Edge Model... ({our_v9_path})")
    model, nf = get_model(our_v9_path, device)
    
    # NTIRE Standard Benchmarking uses LR arrays of size 256x256 
    print("\nInitializing standard LR tensor (1, 3, 256, 256) on GPU...")
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    
    # Warmup runs (Pushing data to GPU memory cache so early runs don't skew the timing)
    # print("Executing 50 warm-up cycles...")
    # with torch.no_grad():
    #     for _ in range(50):
    #         _ = model(dummy_input)
            
    # if device.type == 'cuda':
    #     torch.cuda.synchronize()
        
    iterations = 100
    print(f"Measuring latency over {iterations} inference cycle drops...")
    
    import time
    
    start_time = time.time()
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
            
        if device.type == 'cuda':
            torch.cuda.synchronize()
            
    # elapsed_time calculation
    total_time_ms = (time.time() - start_time) * 1000.0
    avg_latency_ms = total_time_ms / iterations
    
    print("\n" + "="*40)
    print("         RUNTIME BENCHMARK         ")
    print("="*40)
    print(f"Model Channels   : {nf}")
    print(f"HW Device        : {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"Total Time       : {total_time_ms:.2f} ms")
    print(f"Iterations       : {iterations}")
    print("-" * 40)
    print(f"★ Average Latency : {avg_latency_ms:.2f} ms")
    print("="*40)

if __name__ == '__main__':
    main()
