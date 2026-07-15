from itertools import product
import multiprocessing
import polars as pl
from pathlib import Path
from step_utils import *
import cv2
from tqdm import tqdm


def find_keyframes_01(video_path: Path, threshold: float) -> pl.DataFrame:
    cap = cv2.VideoCapture(video_path)
    former_frame = None
    idx = 0
    keyframes = []
    while True:
        ret, current_frame = cap.read()
        if not ret:
            break
        item = {"idx": idx, "ssim": 0, "keyframe": False}
        
        if former_frame is None:
            former_frame = current_frame
            item["keyframe"] = True
        else:
            score = img_ssim(former_frame, current_frame)
            item["ssim"] = score
            if score <= threshold:
                item["keyframe"] = True
            former_frame = current_frame
        keyframes.append(item)
        idx += 1
    return pl.DataFrame(keyframes)

def find_keyframes_02(video_path: Path, threshold: float) -> pl.DataFrame:
    cap = cv2.VideoCapture(video_path)
    former_frame = None
    idx = 0
    keyframes = []
    while True:
        ret, current_frame = cap.read()
        if not ret:
            break
        item = {"idx": idx, "ssim": 0, "keyframe": False}
        
        if former_frame is None:
            former_frame = current_frame
            item["keyframe"] = True
        else:
            score = img_ssim(former_frame, current_frame)
            item["ssim"] = score
            if score < threshold:
                former_frame = current_frame
                item["keyframe"] = True
        keyframes.append(item)
        idx += 1
    return pl.DataFrame(keyframes)

# 你自定义的error_callback函数
def print_error(value):
    print("error: ", value)

def worker(video_path: Path, threshold: float, results_dir: Path):
    # print(f"start: {video_path} {threshold}")
    name = video_path.stem
    os.makedirs(results_dir / name, exist_ok=True)
    keyframes = find_keyframes_01(video_path, threshold)
    keyframes.write_excel(results_dir / name / f"ssim_{threshold}.xlsx")
    # print(f"end: {video_path} {threshold}")

if __name__ == "__main__":
    video_dir = Path("bdd100k_sample_2")
    video_paths = list(video_dir.glob('*.mov'))
    print(video_paths)
    
    ssim_thresholds = [0.5, 0.6, 0.7]
    
    results_dir = Path("./results_03")
    os.makedirs(results_dir, exist_ok=True)

    with multiprocessing.Pool(processes=64) as pool:
        with tqdm(total=len(video_paths) * len(ssim_thresholds)) as pbar:
            ts = []
            for video_path, ssim_threshold in product(video_paths, ssim_thresholds):
                t = pool.apply_async(worker, (video_path, ssim_threshold, results_dir), 
                            callback= lambda _ : pbar.update(1),
                            error_callback=print_error)
                ts.append(t)
                # worker(video_path, ssim_threshold)
            for t in ts:
                t.wait()