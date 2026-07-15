from keyframe import KeyFrameAbsDiff, KeyFrameSSIMThreshold, KeyFrameShotDetector, KeyFrameDiffPeak
import polars as pl

if __name__ == '__main__':
    kf_detector = KeyFrameSSIMThreshold(
        video_path='/home/kokomi/code/py/keyframe_select/bdd100k_sample/0048f391-2c5344eb.mov',
        threshold=0.7
    )
    df = kf_detector.find_keyframes()
    print(df)
    print(df.select('keyframe').filter(pl.col('keyframe') == True).count())