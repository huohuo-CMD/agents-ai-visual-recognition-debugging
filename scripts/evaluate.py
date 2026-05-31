#!/usr/bin/env python3
"""
Comprehensive evaluation script for AI Fire Detection System v2
Tests API endpoints, measures inference performance, analyzes accuracy
"""
import os
import sys
import time
import json
import statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
from tqdm import tqdm

API_BASE = "http://localhost:8000"
TEST_IMAGE = Path(__file__).resolve().parent.parent / "test_fire_image.jpg"
TEST_VIDEO = Path(__file__).resolve().parent.parent / "test_fire_video.mp4"

class Colors:
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

def print_section(title):
    print(f"\n{Colors.BOLD}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}  {title}{Colors.RESET}")
    print(f"{Colors.BOLD}{'='*60}{Colors.RESET}")

def test_health():
    """Test health endpoint."""
    print_section("1. Health Check")
    try:
        r = requests.get(f"{API_BASE}/api/health", timeout=5)
        data = r.json()
        status = "[OK]" if data["model_loaded"] else "[WARN]"
        print(f"  {status} Service: {data['status']}")
        print(f"  {'[OK]' if data['model_loaded'] else '[FAIL]'} Model loaded: {data['model_loaded']}")
        print(f"  [FILE] Model path: {data['model_path']}")
        print(f"  [DEV]  Device: {data['device']}")
        return data["model_loaded"]
    except Exception as e:
        print(f"  [FAIL] Health check failed: {e}")
        return False

def test_image_detection(iterations=10):
    """Test image upload detection with performance metrics."""
    print_section("2. Image Detection Performance")

    if not TEST_IMAGE.exists():
        print(f"  [WARN] Test image not found: {TEST_IMAGE}")
        return None

    print(f"  [IMG] Test image: {TEST_IMAGE}")
    print(f"  [RUN] Running {iterations} iterations...")

    speeds = []
    results = []

    for i in tqdm(range(iterations), desc="  Detecting", ncols=60):
        t0 = time.perf_counter()
        with open(TEST_IMAGE, "rb") as f:
            files = {"file": ("test.jpg", f, "image/jpeg")}
            try:
                r = requests.post(f"{API_BASE}/api/detect-image", files=files, timeout=30)
                data = r.json()
            except Exception as e:
                print(f"  [FAIL] Request failed: {e}")
                continue
        t1 = time.perf_counter()

        if data.get("success"):
            result = data["result"]
            speeds.append(result["speed_ms"])
            results.append(result)
        time.sleep(0.1)

    if not speeds:
        print("  [FAIL] No successful detections")
        return None

    print(f"\n  [STATS] Speed Statistics:")
    print(f"     Mean:   {statistics.mean(speeds):.2f} ms")
    print(f"     Median: {statistics.median(speeds):.2f} ms")
    print(f"     Min:    {min(speeds):.2f} ms")
    print(f"     Max:    {max(speeds):.2f} ms")
    if len(speeds) > 1:
        print(f"     Std:    {statistics.stdev(speeds):.2f} ms")

    if results:
        r = results[-1]
        level_color = Colors.GREEN if r["alarm_level"] == "safe" else Colors.RED
        print(f"\n  [RESULT] Last Detection Result:")
        print(f"     Fire detected: {r['has_fire']}")
        print(f"     Confidence: {r['confidence']:.2%}")
        print(f"     Alarm level: {level_color}{r['alarm_level']}{Colors.RESET}")
        print(f"     Alarm label: {r['alarm_label']}")
        print(f"     Boxes: {len(r['boxes'])}")
        print(f"     Temporal score: {r['temporal_score']}")

    return {"speeds": speeds, "results": results}

def test_concurrent_load(concurrent=5, total=20):
    """Test concurrent load on image detection endpoint."""
    print_section("3. Concurrent Load Test")

    if not TEST_IMAGE.exists():
        print(f"  [WARN] Test image not found")
        return None

    print(f"  [RUN] {concurrent} concurrent clients, {total} total requests")

    def send_request(i):
        try:
            with open(TEST_IMAGE, "rb") as f:
                files = {"file": ("test.jpg", f, "image/jpeg")}
                t0 = time.perf_counter()
                r = requests.post(f"{API_BASE}/api/detect-image", files=files, timeout=30)
                t1 = time.perf_counter()
                if r.json().get("success"):
                    return (t1 - t0) * 1000, True
                return (t1 - t0) * 1000, False
        except Exception:
            return None, False

    latencies = []
    errors = 0
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrent) as ex:
        futures = [ex.submit(send_request, i) for i in range(total)]
        for future in tqdm(futures, desc="  Requests", ncols=60):
            lat, success = future.result()
            if lat is not None:
                latencies.append(lat)
            if not success:
                errors += 1

    total_time = (time.perf_counter() - start) * 1000

    if latencies:
        print(f"\n  [STATS] Throughput: {total / (total_time/1000):.1f} req/s")
        print(f"  [STATS] Avg latency: {statistics.mean(latencies):.2f} ms")
        print(f"  [STATS] Error rate: {errors}/{total} ({errors/total*100:.1f}%)")
    return {"throughput": total / (total_time/1000), "avg_latency": statistics.mean(latencies) if latencies else 0}

def test_history_stats():
    """Test history and stats endpoints."""
    print_section("4. History & Stats API")

    try:
        r = requests.get(f"{API_BASE}/api/stats", timeout=5)
        stats = r.json()
        print(f"  [STATS] Stats:")
        print(f"     Total detections: {stats['total_detections']}")
        print(f"     Fire detections: {stats['fire_detections']}")
        print(f"     Safe detections: {stats['safe_detections']}")
        print(f"     Fire ratio: {stats['fire_ratio']}%")
    except Exception as e:
        print(f"  [FAIL] Stats failed: {e}")

    try:
        r = requests.get(f"{API_BASE}/api/history?limit=10", timeout=5)
        data = r.json()
        print(f"\n  [HIST] History records: {data['count']}")
    except Exception as e:
        print(f"  [FAIL] History failed: {e}")

def test_video_stream(duration=5):
    """Test MJPEG video stream endpoint."""
    print_section("5. Video Stream Test")

    print(f"  [STREAM] Testing stream for {duration}s...")
    try:
        start = time.perf_counter()
        r = requests.get(f"{API_BASE}/video_feed", stream=True, timeout=10)
        bytes_read = 0
        frames = 0
        for chunk in r.iter_content(chunk_size=8192):
            bytes_read += len(chunk)
            if b"Content-Type: image/jpeg" in chunk:
                frames += 1
            if time.perf_counter() - start > duration:
                break
        elapsed = time.perf_counter() - start
        print(f"  [OK] Stream active")
        print(f"  [STATS] Bytes read: {bytes_read / 1024:.1f} KB")
        print(f"  [STATS] Approx frames: {frames}")
        print(f"  [STATS] Duration: {elapsed:.1f}s")
        return True
    except Exception as e:
        print(f"  [WARN] Stream test: {e}")
        return False

def analyze_model_performance():
    """Direct model inference benchmark."""
    print_section("6. Direct Model Inference Benchmark")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
    from core.fire_detector import FireDetector

    detector = FireDetector()
    loaded = detector.load_model()
    print(f"  {'[OK]' if loaded else '[FAIL]'} Model loaded: {loaded}")
    print(f"  [DEV] Device: {detector.device}")

    # Warmup
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(3):
        detector.detect(dummy)
    detector.reset_buffer()

    # Benchmark
    iterations = 50
    print(f"  [RUN] Running {iterations} inferences...")
    speeds = []
    for _ in tqdm(range(iterations), desc="  Benchmark", ncols=60):
        result = detector.detect(dummy)
        speeds.append(result.speed_ms)

    print(f"\n  [STATS] Inference Speed:")
    print(f"     Mean:   {statistics.mean(speeds):.2f} ms")
    print(f"     Median: {statistics.median(speeds):.2f} ms")
    print(f"     Min:    {min(speeds):.2f} ms")
    print(f"     Max:    {max(speeds):.2f} ms")
    print(f"     FPS:    {1000/statistics.mean(speeds):.1f}")

def evaluate_on_dataset(data_dir="data/val", max_samples=50):
    """Evaluate model on validation dataset."""
    print_section("7. Validation Dataset Evaluation")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
    from core.fire_detector import FireDetector

    detector = FireDetector()
    detector.load_model()

    fire_dir = Path(data_dir) / "fire"
    non_fire_dir = Path(data_dir) / "non_fire"

    def eval_dir(directory, expected_fire):
        if not directory.exists():
            return None
        images = list(directory.glob("*.jpg"))[:max_samples//2]
        correct = 0
        total = 0
        confidences = []
        speeds = []

        label = "Fire" if expected_fire else "Non-fire"
        for img_path in tqdm(images, desc=f"  {label}", ncols=50):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            result = detector.detect(frame)
            speeds.append(result.speed_ms)
            confidences.append(result.confidence)
            predicted_fire = result.confidence > 0.5
            if predicted_fire == expected_fire:
                correct += 1
            total += 1

        accuracy = correct / total * 100 if total > 0 else 0
        return {
            "accuracy": accuracy,
            "total": total,
            "correct": correct,
            "avg_conf": statistics.mean(confidences) if confidences else 0,
            "avg_speed": statistics.mean(speeds) if speeds else 0
        }

    fire_results = eval_dir(fire_dir, True)
    non_fire_results = eval_dir(non_fire_dir, False)

    if fire_results:
        print(f"\n  [FIRE] Fire images:")
        print(f"     Accuracy: {fire_results['accuracy']:.1f}% ({fire_results['correct']}/{fire_results['total']})")
        print(f"     Avg confidence: {fire_results['avg_conf']:.3f}")
        print(f"     Avg speed: {fire_results['avg_speed']:.1f} ms")

    if non_fire_results:
        print(f"\n  [SAFE] Non-fire images:")
        print(f"     Accuracy: {non_fire_results['accuracy']:.1f}% ({non_fire_results['correct']}/{non_fire_results['total']})")
        print(f"     Avg confidence: {non_fire_results['avg_conf']:.3f}")
        print(f"     Avg speed: {non_fire_results['avg_speed']:.1f} ms")

    if fire_results and non_fire_results:
        total_correct = fire_results["correct"] + non_fire_results["correct"]
        total = fire_results["total"] + non_fire_results["total"]
        overall = total_correct / total * 100 if total > 0 else 0
        print(f"\n  [OVERALL] Accuracy: {overall:.1f}%")

def main():
    print(f"{Colors.BOLD}{Colors.CYAN}")
    print("==============================================================")
    print("     AI Fire Detection System v2 - Evaluation Suite          ")
    print("==============================================================")
    print(Colors.RESET)

    # 1. Health
    model_ok = test_health()

    # 2. Image detection
    test_image_detection(iterations=10)

    # 3. Concurrent load
    test_concurrent_load(concurrent=3, total=15)

    # 4. History & stats
    test_history_stats()

    # 5. Video stream
    test_video_stream(duration=3)

    # 6. Direct benchmark
    analyze_model_performance()

    # 7. Dataset evaluation
    evaluate_on_dataset(max_samples=30)

    print_section("Evaluation Complete")
    print(f"  [DONE] All tests finished. Review results above for optimization targets.")

if __name__ == "__main__":
    main()
