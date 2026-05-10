import os
import sys
import torch
import cv2
import numpy as np
import base64
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

# Add parent directory to path to import v9
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
from v9 import SPANMobilePlus

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NF = 26  # fallback if auto-detect fails

# Auto-detect model path relative to this script (works regardless of MMP/MPA)
_BASE = os.path.dirname(os.path.abspath(__file__)) + "/.."
_CANDIDATES = [
    os.path.join(_BASE, "trained_models/checkpoints_v9/best.pth"),
    "/home/prasanna/Desktop/SEM_6/MPA/PROJECT/3-SR_EDGE/trained_models/checkpoints_v9/best.pth"
]
MODEL_PATH = next((p for p in _CANDIDATES if os.path.exists(p)), None)
if MODEL_PATH:
    print(f"  Found model at: {MODEL_PATH}")
else:
    print("  WARNING: Could not find model checkpoint!")

# ── Load Model (matches evaluate_v9.py exactly) ─────────────────────────────
model = None
try:
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    # Try key priority exactly like evaluate_v9.py
    state_dict = ckpt.get("params_ema", ckpt.get("params", ckpt.get("model_state_dict", ckpt)))

    # Auto-detect feature channels from checkpoint
    if "conv_1.sk.weight" in state_dict:
        nf = state_dict["conv_1.sk.weight"].shape[0]
    else:
        nf = NF
    print(f"  Detected feature_channels: {nf}")

    model = SPANMobilePlus(feature_channels=nf).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    for m in model.modules():
        if hasattr(m, "update_params"):
            m.update_params()
    print(f"✓ Model loaded successfully  [{nf}ch | {DEVICE}]")

except Exception as e:
    print(f"✗ Error loading model: {e}")
    import traceback; traceback.print_exc()


def image_to_base64(img_bgr):
    _, buffer = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buffer).decode("utf-8")


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/upscale")
async def upscale(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    h, w, _ = img.shape

    # ── 1. Bicubic baseline ──────────────────────────────────────────────────
    bic_img = cv2.resize(img, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)

    # ── 2. V9 Super-Resolution ───────────────────────────────────────────────
    # BGR→RGB then [0,1] — exactly matches evaluate_v9.py preprocessing
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(
        img_rgb.transpose((2, 0, 1))
    ).float().div(255.0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        sr_tensor = model(img_tensor).clamp(0, 1)

    # ── Diagnostics (printed to terminal) ────────────────────────────────────
    r_m = sr_tensor[0, 0].mean().item()
    g_m = sr_tensor[0, 1].mean().item()
    b_m = sr_tensor[0, 2].mean().item()
    print(f"  SR channel means → R:{r_m:.4f}  G:{g_m:.4f}  B:{b_m:.4f}  "
          f"range:[{sr_tensor.min().item():.4f}, {sr_tensor.max().item():.4f}]")

    # Convert back: [0,1] tensor → uint8 BGR
    sr_np = sr_tensor.squeeze(0).cpu().numpy().transpose((1, 2, 0))
    sr_rgb = (sr_np * 255.0).clip(0, 255).round().astype(np.uint8)
    sr_bgr = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)

    return {
        "original": image_to_base64(img),
        "bicubic":  image_to_base64(bic_img),
        "ours":     image_to_base64(sr_bgr),
        "width":    w,
        "height":   h,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
