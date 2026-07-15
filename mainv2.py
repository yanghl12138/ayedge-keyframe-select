from keyframe import *
from keyframe.input_adapter import *
from pathlib import Path
import os
from contextlib import ExitStack
from multiprocessing import Pool
from tqdm import tqdm
import orjson
from itertools import product


def print_error(value):
    print("error: ", value)

def worker(keyframe_detector_config: KeyFrameDetectorConfig, results_dir: Path, save_filename: str):
    # print(keyframe_detector_config)
    keyframe_detector = KeyFrameDetector.create(keyframe_detector_config)
    # name = keyframe_detector.video_path.stem
    name = Path(keyframe_detector_config['input_adapter']['input_path']).stem
    os.makedirs(results_dir / name, exist_ok=True)
    keyframes = keyframe_detector.find_keyframes()
    keyframes.write_parquet(results_dir / name / f"{save_filename}.parquet")
    with open(results_dir / name / f"{save_filename}.json", 'w') as f:
        # args_dict['video'] = args_dict['video_path'].stem
        # del args_dict['video_path']
        # f.write(orjson.dumps(args_dict).decode())
        args = keyframe_detector_config['args']
        args['video'] = Path(keyframe_detector_config['input_adapter']['input_path']).stem
        # print(args)
        f.write(orjson.dumps(args).decode())

if __name__ == '__main__':
    video_dir = Path("subset_200/video")
    video_paths = list(video_dir.glob('*.mov'))
    print(video_paths)
    tasks = []
    # KeyFrameSSIMThreshold
    # kf_cls = KeyFrameSSIMThreshold
    # thresholds = [0.5, 0.6, 0.7]
    # args_dicts = [dict(video_path=video_path, threshold=threshold, frame2frame=f2f) 
    #               for video_path, threshold, f2f in product(video_paths, thresholds, [True, False])]
    # results_dir = Path("./results_ssimthreshold")
    # tasks.extend([(kf_cls, args_dict, results_dir, f"{args_dict['threshold']:.2f}_{args_dict['frame2frame']}") for args_dict in args_dicts])
    # configs = []
    # thresholds = [0.5, 0.6, 0.7]
    # for video_path, threshold, f2f in product(video_paths, thresholds, [True, False]):
    #     input_args: InputArgs = InputArgs(type='video', input_path=video_path)
    #     args = dict(threshold=threshold, frame2frame=f2f)
    #     config = KeyFrameDetectorConfig(type='ssim_threshold', input_adapter=input_args, args=args)
    #     configs.append(config)
    # results_dir = Path("./results_200/ssimthreshold")
    # results_dir.mkdir(exist_ok=True, parents=True)
    # tasks.extend([(config, results_dir, f"{config['args']['threshold']:.2f}_{config['args']['frame2frame']}") for config in configs])
    
    # KeyFrameShotDetector
    # kf_cls = KeyFrameShotDetector
    # factors = [3, 4, 5]
    # args_dicts = [dict(video_path=video_path, factor=factor) 
    #               for video_path, factor in product(video_paths, factors)]
    # results_dir = Path("./results_shotdetector")
    # tasks.extend([(kf_cls, args_dict, results_dir, f"{args_dict['factor']:.2f}") for args_dict in args_dicts])
    # configs = []
    # factors = [3, 4, 5]
    # for video_path, factor in product(video_paths, factors):
    #     input_args: InputArgs = InputArgs(type='video', input_path=video_path)
    #     args = dict(factor=factor)
    #     config = KeyFrameDetectorConfig(type='shotdetector', input_adapter=input_args, args=args)
    #     configs.append(config)
    # results_dir = Path("./results_200/shotdetector")
    # results_dir.mkdir(exist_ok=True, parents=True)
    # tasks.extend([(config, results_dir, f"{config['args']['factor']:.2f}") for config in configs])
    
    # KeyFrameDiffPeak
    # kf_cls = KeyFrameDiffPeak
    # thresholds = [0.3, 0.5, 0.7]
    # args_dicts = [dict(video_path=video_path, threshold=threshold) 
    #               for video_path, threshold in product(video_paths, thresholds)]
    # results_dir = Path("./results_diffpeak")
    # tasks.extend([(kf_cls, args_dict, results_dir, f"{args_dict['threshold']:.2f}") for args_dict in args_dicts ])
    configs = []
    thresholds = [0.3, 0.5, 0.7]
    for video_path, threshold in product(video_paths, thresholds):
        input_args: InputArgs = InputArgs(type='video', input_path=video_path)
        args = dict(threshold=threshold)
        config = KeyFrameDetectorConfig(type='diff_peak', input_adapter=input_args, args=args)
        configs.append(config)
    results_dir = Path("./results_200/diffpeak")
    results_dir.mkdir(exist_ok=True, parents=True)
    tasks.extend([(config, results_dir, f"{config['args']['threshold']:.2f}") for config in configs])
    
    # for config, results_dir, save_filename in tqdm(tasks):
    #     worker(config, results_dir, save_filename)
    
    
    
    with ExitStack() as stack:
        pool = stack.enter_context(Pool(16))
        pbar = stack.enter_context(tqdm(total=len(tasks)))
        
        ts = []
        # for kf_cls, args_dict, results_dir, save_filename in tasks:
        #     t = pool.apply_async(worker, (kf_cls, args_dict, results_dir, save_filename), 
        #                      callback=lambda _: pbar.update(1), error_callback=print_error)
        #     ts.append(t)
        # for t in ts:
        #     t.wait()
        for config, results_dir, save_filename in tasks:
            t = pool.apply_async(worker, (config, results_dir, save_filename), 
                             callback=lambda _: pbar.update(1), error_callback=print_error)
            ts.append(t)
        for t in ts:
            t.wait()