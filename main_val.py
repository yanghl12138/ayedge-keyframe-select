from keyframe import *
from keyframe.input_adapter import *
from pathlib import Path
import polars as pl
import orjson
from tqdm import tqdm
from itertools import product
from contextlib import ExitStack
from multiprocessing import Pool

def print_error(value):
    print("error: ", value)

def worker(config: KeyFrameDetectorConfig, save_dir: Path, save_file_name: str):
    save_dir.mkdir(exist_ok=True, parents=True)
    keyframe_detector = KeyFrameDetector.create(config)
    file_names = [ img_path.name for img_path in keyframe_detector.input_adapter.img_paths]
    file_names = pl.Series(file_names)
    df = keyframe_detector.find_keyframes()
    df = df.with_columns(file_names.alias('file_name'))
    df.write_parquet(save_dir / f'{save_file_name}.parquet')
    with open(save_dir / f'{save_file_name}.json', 'wb') as f:
        args = config['args']
        f.write(orjson.dumps(args))
    
if __name__ == '__main__':
    img_dir_path = Path('bdd100k/image/val')
    # input_adapter = ImageAdapter(img_dir_path)
    # file_names = [ img_path.name for img_path in input_adapter.img_paths]
    # file_names = pl.Series(file_names)
    # keyframe_detector = KeyFrameSSIMThreshold(input_adapter, 0.5)
    # df = keyframe_detector.find_keyframes()
    # df = df.with_columns(file_names.alias('file_name'))
    # print(df.select('keyframe').sum())
    
    tasks = []
    # SSIM
    input_args = InputArgs(type='image', input_path=img_dir_path)
    thresholds = [0.5, 0.6, 0.7]
    tasks.extend([
        (KeyFrameDetectorConfig(type='ssim_threshold', input_adapter=input_args, args={'threshold': threshold}),
        Path('results_val/ssim_threshold'), f'ssim_threshold_{threshold}')
        for threshold in thresholds
    ])
    
    # DIFFPEAK
    thresholds = [0.3, 0.5, 0.7]
    tasks.extend([
        (KeyFrameDetectorConfig(type='diff_peak', input_adapter=input_args, args={'threshold': threshold}),
        Path('results_val/diff_peak'), f'diff_peak_{threshold}')
        for threshold in thresholds
    ])
        
    with ExitStack() as stack:
        pool = stack.enter_context(Pool(16))
        pbar = stack.enter_context(tqdm(total=len(tasks)))
        
        ts = []
        
        for config, results_dir, save_filename in tasks:
            t = pool.apply_async(worker, (config, results_dir, save_filename), 
                             callback=lambda _: pbar.update(1), error_callback=print_error)
            ts.append(t)
        
        for t in ts:
            t.wait()