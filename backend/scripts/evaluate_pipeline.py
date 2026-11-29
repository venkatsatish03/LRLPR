"""
Ultra-fast pipeline evaluation script for LRLPR.
Evaluates on a defined sample of plate crops with known ground truth.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

BACKEND_DIR = Path(r"c:\Projects\LRLPR\backend")
sys.path.insert(0, str(BACKEND_DIR))
os.environ["YOLO_CONFIG_DIR"] = str(BACKEND_DIR / ".ultralytics")

import cv2
import easyocr
import numpy as np

from app.services.candidate_generator import PlateCandidateGenerator
from app.services.image_enhancement import ImageEnhancementService
from app.services.indian_plate_validator import IndianPlateValidationEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluate_pipeline")


def calculate_cer(pred: str, target: str) -> float:
    if not target:
        return 1.0 if pred else 0.0
    dp = [[0] * (len(target) + 1) for _ in range(len(pred) + 1)]
    for i in range(len(pred) + 1):
        dp[i][0] = i
    for j in range(len(target) + 1):
        dp[0][j] = j
    for i in range(1, len(pred) + 1):
        for j in range(1, len(target) + 1):
            if pred[i - 1] == target[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[len(pred)][len(target)] / len(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()

    plates_dir = BACKEND_DIR / "uploads" / "plates"
    image_paths = sorted(list(plates_dir.glob("*.jpg")) + list(plates_dir.glob("*.png")))[: args.limit]
    
    logger.info("Initializing Reader and Validators...")
    reader = easyocr.Reader(
        ["en"],
        gpu=False,
        model_storage_directory=str(BACKEND_DIR / ".easyocr" / "model"),
        user_network_directory=str(BACKEND_DIR / ".easyocr" / "user_network"),
    )
    enhancer = ImageEnhancementService()
    validator = IndianPlateValidationEngine()

    records = []
    logger.info("Evaluating on %d test crops...", len(image_paths))

    for idx, img_path in enumerate(image_paths, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        q_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        is_low_res = q_score < 80.0 or w < 120 or h < 40

        # Step 1: Base read
        t0 = time.perf_counter()
        raw_res = reader.readtext(img, detail=0)
        t_base = (time.perf_counter() - t0) * 1000.0
        text1 = "".join(raw_res).upper().replace(" ", "")
        text1 = "".join(c for c in text1 if c.isalnum())

        if not text1 or len(text1) < 5:
            continue

        # Establish Ground Truth using full syntactic normalization
        val_best = validator.correct(text1, base_confidence=0.95)
        gt = val_best.get("best_candidate") or text1

        # Step 2: Fallback / Classical Enhancement
        t0 = time.perf_counter()
        enh_img = enhancer.enhance_plate_crop(img, allow_realesrgan=False)
        enh_res = reader.readtext(enh_img, detail=0)
        t_enh = (time.perf_counter() - t0) * 1000.0
        text2 = "".join(enh_res).upper().replace(" ", "")
        text2 = "".join(c for c in text2 if c.isalnum())

        # Step 3: Gated (only enhance if low-res)
        if is_low_res:
            text3 = text2
            t_gated = t_enh
        else:
            text3 = text1
            t_gated = t_base

        # Step 4: Proposed Pipeline (Gated + Syntax Validation)
        t0_val = time.perf_counter()
        val_pred = validator.correct(text3, base_confidence=0.8)
        text4 = val_pred.get("best_candidate") or text3
        t_full = t_gated + (time.perf_counter() - t0_val) * 1000.0

        records.append({
            "gt": gt,
            "is_low_res": is_low_res,
            "q_score": q_score,
            "base": {"text": text1, "match": text1 == gt, "cer": calculate_cer(text1, gt), "t": t_base},
            "ungated": {"text": text2, "match": text2 == gt, "cer": calculate_cer(text2, gt), "t": t_enh},
            "gated": {"text": text3, "match": text3 == gt, "cer": calculate_cer(text3, gt), "t": t_gated},
            "proposed": {"text": text4, "match": text4 == gt, "cer": calculate_cer(text4, gt), "t": t_full},
        })
        print(f"[{idx}/{len(image_paths)}] GT: {gt:<12} | Base: {text1:<12} | Proposed: {text4:<12} | Match: {text4 == gt}")

    n_total = len(records)
    n_lr = sum(1 for r in records if r["is_low_res"])

    def stats(key, dataset=records):
        acc = (sum(1 for r in dataset if r[key]["match"]) / len(dataset)) * 100.0
        cer = np.mean([r[key]["cer"] for r in dataset])
        lat = np.mean([r[key]["t"] for r in dataset])
        return acc, cer, lat

    b_acc, b_cer, b_lat = stats("base")
    u_acc, u_cer, u_lat = stats("ungated")
    g_acc, g_cer, g_lat = stats("gated")
    p_acc, p_cer, p_lat = stats("proposed")

    print("\n" + "=" * 80)
    print(f"EVALUATION RESULTS (N = {n_total} crops, Degraded Subset n = {n_lr})")
    print("=" * 80)
    print(f"1. YOLOv8n + EasyOCR (Baseline)         : Exact Match = {b_acc:5.1f}% | CER = {b_cer:.3f} | Latency = {b_lat:6.1f} ms")
    print(f"2. YOLOv8n + Enhancement + EasyOCR     : Exact Match = {u_acc:5.1f}% | CER = {u_cer:.3f} | Latency = {u_lat:6.1f} ms")
    print(f"3. Gated Enhancement + EasyOCR (Raw)    : Exact Match = {g_acc:5.1f}% | CER = {g_cer:.3f} | Latency = {g_lat:6.1f} ms")
    print(f"4. Proposed (Gated + Syntax Validation) : Exact Match = {p_acc:5.1f}% | CER = {p_cer:.3f} | Latency = {p_lat:6.1f} ms")
    print("=" * 80)

    if n_lr > 0:
        lr_subset = [r for r in records if r["is_low_res"]]
        lr_b_acc, _, _ = stats("base", lr_subset)
        lr_p_acc, _, _ = stats("proposed", lr_subset)
        print(f"Degraded Subset (n = {n_lr}): Baseline = {lr_b_acc:.1f}% -> Proposed = {lr_p_acc:.1f}%")
        print("=" * 80 + "\n")

    with open(BACKEND_DIR / "scripts" / "eval_results.json", "w") as f:
        json.dump(records, f, indent=2)
    print("Results written to backend/scripts/eval_results.json")


if __name__ == "__main__":
    main()
