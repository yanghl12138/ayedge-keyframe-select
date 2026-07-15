import polars as pl
import orjson
from pathlib import Path

df1 = pl.scan_parquet("results_200/ssimthreshold/ssimthreshold.parquet")\
    .filter((pl.col("frame2frame") == True) & (pl.col('keyframe') == True))

output_dir = Path('keyframe_list_200/ssim')
output_dir.mkdir(parents=True, exist_ok=True)
for threshold in [0.5, 0.6, 0.7]:
    li = []
    for idx, video in df1.filter(pl.col("threshold") == threshold).select('idx', 'video').collect().iter_rows():
        name = f'{video}_{idx:04}.jpg'
        li.append(name)
    print(len(li))
    file_path = output_dir / f'threshold_{threshold:.2f}.json'
    print(file_path)
    with open(file_path, 'wb') as f:
        f.write(orjson.dumps(li))
df2 = pl.scan_parquet('results_200/diffpeak/diffpeak.parquet').filter((pl.col('keyframe') == True))
output_dir = Path('keyframe_list_200/dp')
output_dir.mkdir(parents=True, exist_ok=True)
for threshold in [0.5, 0.6, 0.7]:
    li = []
    for idx, video in df1.filter(pl.col("threshold") == threshold).select('idx', 'video').collect().iter_rows():
        name = f'{video}_{idx:04}.jpg'
        li.append(name)
    print(len(li))
    file_path = output_dir / f'threshold_{threshold:.2f}.json'
    print(file_path)
    with open(file_path, 'wb') as f:
        f.write(orjson.dumps(li))      