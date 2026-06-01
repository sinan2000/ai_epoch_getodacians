import pandas as pd
import numpy as np
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


def analyze_tabpfn_features(
    train_path, test_path, feature_cols, target_col="bird_group"
):
    """
    Performs a full diagnostic of features for TabPFN, focusing on class
    separability and temporal shift between train and test distributions.
    """
    print("Loading datasets...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Extract temporal context safely
    train["month"] = pd.to_datetime(train["meta_timestamp_start"]).dt.month
    test["month"] = pd.to_datetime(test["meta_timestamp_start"]).dt.month

    train_months = train["month"].unique()
    test_months = test["month"].unique()
    print(f"Train months: {train_months}")
    print(f"Test months: {test_months}")

    results = []

    print("\nEvaluating features...")
    for feat in feature_cols:
        if feat not in train.columns:
            continue

        feat_stats = {"Feature": feat}

        # ---------------------------------------------------------
        # 1. Class Separability (Discriminative Power) - Train Only
        # ---------------------------------------------------------
        # Kruskal-Wallis H-test: Non-parametric ANOVA to see if population medians differ
        groups = [
            group[feat].dropna().values for name, group in train.groupby(target_col)
        ]
        # Only run if we have enough valid data
        if all(len(g) > 5 for g in groups):
            h_stat, p_val = kruskal_safe(*groups)
            feat_stats["Class_Separability_Score"] = h_stat
        else:
            feat_stats["Class_Separability_Score"] = 0

        # ---------------------------------------------------------
        # 2. Temporal Shift (Train vs Test) - Covariate Shift
        # ---------------------------------------------------------
        if feat in test.columns:
            train_clean = train[feat].dropna()
            test_clean = test[feat].dropna()

            # Kolmogorov-Smirnov test for distribution drift (only if both have data!)
            if len(train_clean) > 0 and len(test_clean) > 0:
                ks_stat, ks_pval = stats.ks_2samp(train_clean, test_clean)
                feat_stats["Train_Test_KS_Drift"] = ks_stat  # Higher = more shift (Bad)
            else:
                feat_stats["Train_Test_KS_Drift"] = (
                    np.nan
                )  # Mark as NaN if missing in either
        else:
            feat_stats["Train_Test_KS_Drift"] = np.nan

        # ---------------------------------------------------------
        # 3. Hidden Temporal Context (Train Month-to-Month Variation)
        # ---------------------------------------------------------
        # Does the feature vary wildly just between train months?
        month_groups = [
            group[feat].dropna().values for name, group in train.groupby("month")
        ]
        if len(month_groups) > 1 and all(len(g) > 5 for g in month_groups):
            h_stat_time, _ = kruskal_safe(*month_groups)
            feat_stats["Temporal_Instability"] = (
                h_stat_time  # Higher = leaks calendar date
            )
        else:
            feat_stats["Temporal_Instability"] = 0

        results.append(feat_stats)

    df_results = pd.DataFrame(results)

    # Normalize scores for easier ranking (0 to 1)
    df_results["Separability_Rank"] = df_results["Class_Separability_Score"].rank(
        pct=True
    )
    df_results["Shift_Penalty"] = df_results["Train_Test_KS_Drift"].rank(pct=True)

    # The "TabPFN Golden Score": High Separability, Low Shift
    df_results["TabPFN_Viability"] = (
        df_results["Separability_Rank"] - df_results["Shift_Penalty"]
    )

    df_results = df_results.sort_values(by="TabPFN_Viability", ascending=False)

    print("\n--- TOP 10 MOST VIABLE FEATURES FOR TABPFN ---")
    print(
        df_results.head(10)[
            [
                "Feature",
                "TabPFN_Viability",
                "Class_Separability_Score",
                "Train_Test_KS_Drift",
            ]
        ]
    )

    print("\n--- DANGER ZONE: HIGH TEMPORAL SHIFT (Covariate Leakage) ---")
    print(
        df_results.sort_values(by="Train_Test_KS_Drift", ascending=False).head(10)[
            ["Feature", "Train_Test_KS_Drift", "Temporal_Instability"]
        ]
    )

    return df_results, train, test


def analyze_confusing_classes(train, feature_cols, target_col="bird_group"):
    """
    Identifies which classes overlap completely in the feature space.
    """
    print("\n--- CLASS INDISTINGUISHABILITY ANALYSIS ---")
    centroids = train.groupby(target_col)[feature_cols].median()

    # Calculate pairwise distances between class centroids
    from scipy.spatial.distance import pdist, squareform

    # Standardize centroids first so large magnitude features don't dominate
    standardized_centroids = (centroids - centroids.mean()) / centroids.std()

    distances = pdist(standardized_centroids.values, metric="cosine")
    dist_matrix = pd.DataFrame(
        squareform(distances), index=centroids.index, columns=centroids.index
    )

    # Find the closest class pairs (lowest cosine distance)
    pairs = dist_matrix.unstack().reset_index()
    pairs.columns = ["Class A", "Class B", "Distance"]
    pairs = pairs[pairs["Class A"] != pairs["Class B"]]

    # Drop duplicates (A-B is same as B-A)
    pairs["pair_id"] = pairs.apply(
        lambda row: "-".join(sorted([row["Class A"], row["Class B"]])), axis=1
    )
    pairs = pairs.drop_duplicates(subset=["pair_id"]).sort_values("Distance")

    print("Most easily confused classes (based on feature medians):")
    print(pairs.head(5)[["Class A", "Class B", "Distance"]])


def weather_deep_dive(train, test):
    """
    Specific analysis for tailwind and crosswind.
    """
    print("\n--- WEATHER FEATURE DEEP DIVE (Tailwind & Crosswind) ---")
    weather_feats = ["wx_tailwind_ms", "wx_crosswind_ms"]

    for feat in weather_feats:
        if feat in train.columns and feat in test.columns:
            train_mean = train[feat].mean()
            test_mean = test[feat].mean()
            shift_pct = (
                abs(train_mean - test_mean) / abs(train_mean) * 100
                if train_mean != 0
                else 0
            )

            print(f"{feat}:")
            print(f"  Train Mean: {train_mean:.3f} | Test Mean: {test_mean:.3f}")
            print(f"  Absolute Shift: {shift_pct:.1f}%")
            if shift_pct > 25:
                print(
                    f"  WARNING: {feat} shifts massively in test months. Feeding this raw to TabPFN will likely distort distance calculations."
                )
            else:
                print(f"  SAFE: {feat} remains relatively stable across seasons.")


def kruskal_safe(*groups):
    """Kruskal-Wallis with guard for constant data."""
    groups = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        return 0.0, 1.0
    combined = np.concatenate(groups)
    if np.ptp(combined) < 1e-12:
        return 0.0, 1.0
    return stats.kruskal(*groups)


if __name__ == "__main__":
    # Example usage:
    # Compile a list of EVERY feature you want to test: v5 base, dropped, residualized, etc.
    all_features_to_test = [
        # current
        "rcs_db_std",
        "rcs_lin_median",
        "rcs_lin_p05",
        "rcs_lin_iqr",
        "rcs_lin_kurtosis",
        "rcs_lin_cv",
        "rcs_autocorr_lag3",
        "rcs_spectral_peak_ratio",
        "rcs_streak_above_mean",
        "kin_airspeed_raw",
        "kin_airspeed_ratio",
        "kin_climb_mean",
        "wx_tailwind_ms",
        "wx_crosswind_ms" "kin_climb_min",
        "kin_climb_abs_mean",
        "kin_frac_descending",
        "kin_turn_rate_std",
        "kin_turn_rate_max",
        "kin_heading_circ_std",
        "kin_turn_rate_entropy",
        "kin_hull_area_m2",
        "kin_katz_fd",
        "kin_gs_autocorr_lag1",
        "kin_accel_mean",
        "kin_alt_max",
        "kin_alt_slope",
        "kin_gs_zscore_std",
        "kin_alt_rel_position",
        "kin_gs_range_norm",
        "priv_radar_size_ordinal",
        "priv_is_flock",
        "priv_flock_size_pred",
        "kin_gs_std_resid",
        "kin_gs_median_resid",
        "kin_gs_p05_resid",
        "kin_step_mean_m_resid",
        "kin_alt_mean_resid",
        "kin_alt_std_resid",
        "kin_z_range_resid",
        "rcs_db_p25_resid",
        "rcs_db_p95_resid",
        "rcs_db_mean_resid",
        "rcs_db_min_resid",
        # dropped
        "priv_cotrack_count",
        "priv_cotrack_log",
        "priv_flock_size_pred_exp",
        # newly added just now lets check
        "eco_wing_loading_proxy",
        "eco_flap_cruise_ratio",
        "eco_maneuverability_index",
        # --- First Pass: Raw calendar proxies ---
        "wx_sunshine_h",
        "wx_visibility_code",
        "wx_wind_dir_cos",
        "wx_dewpoint_c",
        "wx_pressure_hpa",
        "wx_wind_gust_ms",
        "wx_temp_c",
        "wx_adverse_score",
        "wx_radiation_jcm2",
        "wx_rel_humidity_pct",
        "wx_wind_dir_deg",
        "wx_wind_dir_sin",
        "wx_is_raining",
        "wx_wind_speed_ms",
        "wx_cloud_cover_octants",
        "wx_dewpoint_depression_c",
        "wx_precip_intensity",
        "wx_thermal_potential",
        "wx_cloud_fraction",
        "wx_precip_mm",
        "wx_precip_duration_h",
        "wx_is_fog",
        "wx_is_snow",
        "wx_air_density",
        "wx_tailwind_ms",
        "wx_wind_support_ms",
        "wx_crosswind_ms",
        "wx_tailwind_fraction",
        "wx_hours_from_sunset",
        "wx_sunset_sin",
        "wx_sunset_cos",
        # THESE BELOW WERE REMOVED BECAUSE OF LGBM LODO TEMPORAL CONTEXT LEAKING
        # TO SEE IF THEY IMPACT TABPFN AS WELL
        # AND CHECK WHETHER RESIDUALIZATION SHOULD REMAIN IN PLACE GIVEN TABPFN
        # NEGATIVE IMPACT
        "kin_frac_above_200m",
        "rcs_db_iqr",
        "rcs_log_lin_range",
        "rcs_db_p5_p95_range",
        "rcs_spectral_flatness",
        "rcs_log_lin_std",
        "rcs_hist_entropy",
        "rcs_db_skewness",
        "rcs_spectral_entropy",
        "kin_climb_kurtosis",
        "kin_frac_above_500m",
        "rcs_streak_above_max",
        "kin_net_disp_m",
        "kin_climb_asc_desc_ratio",
        "rcs_autocorr_lag1",
        "kin_climb_max",
        # LODO AFFECTING
        "kin_gs_p95_resid",  # -0.0045, SGKF rank 8 → LODO rank 76
        "rcs_dominant_freq",  # -0.0043
        "kin_gs_max_resid",  # -0.0040, SGKF rank 1 → LODO rank 74
        "rcs_autocorr_lag2",  # -0.0035
        "kin_total_dist_m",  # -0.0033
        "kin_min_z_rel",  # -0.0029
        "kin_climb_zscore_range",  # -0.0026
        "kin_frac_ascending",  # -0.0026
        "rcs_frac_above_mean",  # -0.0023
        "rcs_db_p75_rel",  # -0.0023
        "kin_alt_range",  # -0.0022
        "kin_step_cv",  # -0.0021
        "kin_hull_area_normed",  # -0.0020
        "kin_gs_mean_resid",  # -0.0020
        "rcs_db_zscore_range",  # -0.0018
        "kin_accel_max",  # -0.0016
        "rcs_db_max_resid",  # -0.0016
        "kin_accel_std",  # -0.0016
        "rcs_db_iqr_concentration",  # -0.0016
        "kin_min_z_resid",  # -0.0016
        "rcs_db_kurtosis",  # -0.0015
        "kin_gs_iqr_resid",  # -0.0013
        "kin_turn_rate_mean",  # -0.0012
        "kin_alt_zscore_range",  # -0.0011
        "rcs_lin_mean",  # -0.0010
        "rcs_lin_p95",  # -0.0009
        "rcs_lin_std",  # -0.0009
        "rcs_spectral_centroid",  # -0.0009
        "rcs_db_cv",  # -0.0009
        "kin_alt_min",  # -0.0006
        "rcs_streak_below_max",  # -0.0006
        "rcs_db_range",  # -0.0005
        "kin_climb_skewness",  # -0.0005
        "rcs_lin_mean_db_resid",  # -0.0004
        "kin_climb_std",  # -0.0002
        "kin_step_norm",  # -0.0001
        "rcs_db_zscore_iqr",  # -0.0000
    ]

    df_results, train_df, test_df = analyze_tabpfn_features(
        "features/6/train_features.csv",
        "features/6/test_features.csv",
        all_features_to_test,
    )
    analyze_confusing_classes(
        train_df, df_results.head(45)["Feature"].tolist()
    )  # Analyze top 45 features
    weather_deep_dive(train_df, test_df)
