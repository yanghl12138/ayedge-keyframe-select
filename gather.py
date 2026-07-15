import polars as pl
from pathlib import Path 
import os

if __name__ == "__main__":
    
    results_dir = Path("results_03")
    dataframes = []
    for video_id in os.listdir(results_dir):
        video_path = results_dir / video_id
        for file_name in video_path.glob("*.xlsx"):
            ssim_threshold = file_name.stem.split("_")[-1]
            ssim_threshold = float(ssim_threshold)
            df = pl.read_excel(file_name)\
                    .with_columns(pl.lit(video_id).alias("video_id"), pl.lit(ssim_threshold).alias("ssim_threshold"))
            dataframes.append(df)
    df: pl.DataFrame = pl.concat(dataframes)
    df = df.with_columns(pl.col("ssim_threshold").cast(pl.Float64))
    
    df.write_parquet(results_dir / "keyframe_select.parquet")
    df.write_excel(results_dir / "keyframe_select.xlsx")