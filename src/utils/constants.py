from pathlib import Path

TARGET_COL = "bird_group"
TRACK_ID_COL = "track_id"
GROUP_COL = "meta_primary_obs_id"
TIMESTAMP_COL = "meta_timestamp_start"

CLASSES = [
    "Clutter",
    "Cormorants",
    "Pigeons",
    "Ducks",
    "Geese",
    "Gulls",
    "Birds of Prey",
    "Waders",
    "Songbirds",
]

N_CLASSES = len(CLASSES)
SEED = 42
ADV_VAL_FRAC = 0.15

TRAIN_DROP_COLS = {
    TARGET_COL,
    TRACK_ID_COL,
    GROUP_COL,
    TIMESTAMP_COL,
    # Privileged features
    "priv_n_birds_raw",
    "priv_n_birds_log",
    "priv_cotrack_count",
    "priv_cotrack_log",
    #"priv_flock_size_pred_exp",
    # --- PROTECTED FEATURES (Do NOT drop) ---
    # "priv_flock_size_pred", # Our golden flock size proxy (imputed)
}
