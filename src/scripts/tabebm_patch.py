import pandas as pd
import numpy as np

aug_df = pd.read_csv("data/augmented.csv")

# Original rows have non-null meta_timestamp_start; synthetic rows have NaN
synthetic_mask = aug_df["meta_timestamp_start"].isna()
print(f"Synthetic: {synthetic_mask.sum()}, Real: {(~synthetic_mask).sum()}")

# Match the format of existing dates
aug_df.loc[synthetic_mask, "meta_timestamp_start"] = "2000-01-01 00:00:00"
aug_df.loc[synthetic_mask, "meta_timestamp_end"] = "2000-01-01 00:00:00"
aug_df.loc[synthetic_mask, "track_id"] = [f"syn_{i}" for i in range(synthetic_mask.sum())]

aug_df.to_csv("data/augmented_patched.csv", index=False)
print("Patched synthetic rows with fake date 2000-01-01")