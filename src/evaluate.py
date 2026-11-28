"""Evaluate a trained checkpoint on full-resolution GoPro pairs with the SAME metrics as the Wiener baseline.

Protocol (to keep the comparison fair):
  * choose settings such as --tile on the VALIDATION split:   --split val
  * then run the TEST split ONCE with the chosen settings:    --split test
Examples (from the repo root):
  python3 -m src.evaluate --checkpoint checkpoints/small_best.pth --split val --limit 10
  python3 -m src.evaluate --checkpoint checkpoints/small_best.pth --split test
  python3 -m src.evaluate --checkpoint checkpoints/small_best.pth --split test --tile 256   (tiled inference)

Writes results/tables/eval_<tag>_<split>.csv/.json and results/figures/qualitative_<tag>_<split>.png
(blurred | Wiener | model | sharp for the first 3 pairs).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.image_ops import load_rgb_uint8, tiled_apply
from src.metrics import psnr, ssim

TABLES, FIGURES = Path("results/tables"), Path("results/figures")


def load_predictor(ckpt_path, device):
    """Return (predict, checkpoint dict). predict: float32 (H, W, 3) in [0, 1] -> same shape."""
    import torch
    from src.model import build_model

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["model_name"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    @torch.no_grad()
    def predict(img):
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].to(device)
        return model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()

    return predict, ck


def wiener_predictor(summary_path=TABLES / "wiener_summary.json"):
    """The tuned Wiener baseline as a function, or None if its results file is missing."""
    if not Path(summary_path).exists():
        return None
    from src.wiener_baseline import deconvolve, make_filter, motion_kernel

    best = json.load(open(summary_path))["gopro_test"]["best_config"]
    psf = motion_kernel(best["length"], best["angle_deg"])

    def predict(img):
        G, pad = make_filter(psf, img.shape[:2], best["K"])
        return deconvolve(img, G, pad)

    return predict


def evaluate(predict, split, tag, tile=0, overlap=32, limit=0, json_path="data/subsets/gopro_subset.json",
             with_wiener=True):
    cfg = json.load(open(json_path))
    root = Path(cfg["root"])
    pairs = cfg[split][:limit] if limit else cfg[split]
    wiener = wiener_predictor() if with_wiener else None
    rows, examples, t0 = [], [], time.time()
    for i, p in enumerate(pairs):
        blur = load_rgb_uint8(root / p["blur"]).astype(np.float32) / 255
        sharp = load_rgb_uint8(root / p["sharp"]).astype(np.float32) / 255
        pred = np.clip(tiled_apply(blur, predict, tile, overlap), 0, 1)
        rows.append({"blur": p["blur"], "psnr_blurred": psnr(sharp, blur), "ssim_blurred": ssim(sharp, blur),
                     "psnr_model": psnr(sharp, pred), "ssim_model": ssim(sharp, pred)})
        if i < 3:
            cols = [blur] + ([wiener(blur)] if wiener else []) + [pred, sharp]
            examples.append(np.concatenate([cv2.resize(c, (640, 360), interpolation=cv2.INTER_AREA) for c in cols], axis=1))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)}")
    seconds = time.time() - t0
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"eval_{tag}_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    strip = (np.concatenate(examples, axis=0) * 255).round().astype(np.uint8)
    cv2.imwrite(str(FIGURES / f"qualitative_{tag}_{split}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    summary = {"tag": tag, "split": split, "n": len(rows), "tile": tile, "overlap": overlap if tile else None,
               "blur_dir": cfg.get("blur_dir"), "seconds_per_image": seconds / len(rows),
               "mean_psnr_blurred": mean("psnr_blurred"), "mean_ssim_blurred": mean("ssim_blurred"),
               "mean_psnr_model": mean("psnr_model"), "mean_ssim_model": mean("ssim_model")}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--tile", type=int, default=0, help="0 = whole image at once; N = N x N tiles")
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (QUICK TEST; do not report)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predict, ck = load_predictor(args.checkpoint, device)
    tag = args.tag or Path(args.checkpoint).stem
    print(f"{tag}: model '{ck['model_name']}', {ck['params']:,} parameters, trained {ck['epoch']} epochs, on {device}")
    summary = evaluate(predict, args.split, tag, args.tile, args.overlap, args.limit)
    summary.update({"checkpoint": args.checkpoint, "model": ck["model_name"], "parameters": ck["params"],
                    "trained_epochs": ck["epoch"], "limit": args.limit})
    if device.type == "cuda":
        summary["peak_gpu_memory_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (TABLES / f"eval_{tag}_{args.split}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
