from pathlib import Path
import os
import orjson
import polars as pl
import shutil

def gather(result_dir: Path) -> pl.DataFrame:
    dataframes = []
    for video_dir in os.listdir(result_dir):
        video_dir_path = result_dir / video_dir
        for meta_file in video_dir_path.glob('*.json'):
            name = meta_file.stem
            with open(meta_file, 'rb') as f:
                meta_info = orjson.loads(f.read())
            df = pl.scan_parquet(video_dir_path / f'{name}.parquet')\
                .with_columns([pl.lit(v).alias(k) for k, v in meta_info.items()])
            dataframes.append(df)
    return pl.concat(dataframes).collect()

if __name__ == '__main__':
    results_dirs = ['results_200/diffpeak', 'results_200/shotdetector', 'results_200/ssimthreshold']
    for results_dir in results_dirs:
        results_dir = Path(results_dir)
        df = gather(results_dir)
        df = df.rename({"frame" : "idx"}, strict=False)
        print(df)
        df.write_parquet(results_dir / f'{results_dir.name}.parquet')
        df.write_excel(results_dir / f'{results_dir.name}.xlsx')