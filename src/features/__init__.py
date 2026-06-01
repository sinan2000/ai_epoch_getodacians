from .base import BaseFeatureSet, TrackData
from .post_process import add_ornithological_priors
from .rcs import RcsFeatures
from .kinematics import KinematicsFeatures
from .weather import WeatherFeatures, WeatherLookup
from .privileged import PrivilegedFeatures
from .tidal import TidalLookup

# ── Registry ─────────────────────────────────────────────────────────
# build_features.py calls get_feature_sets() to get the list.


def get_feature_sets(
    weather_csv: str = "data/weather_hourly.csv", tidal_csv: str = "data/tidal.csv"
):
    """Build the feature set list.  Call once per pipeline run."""
    lookup = WeatherLookup(weather_csv)
    tidal = TidalLookup(tidal_csv)
    return [
        RcsFeatures(),
        KinematicsFeatures(),
        WeatherFeatures(lookup, tidal),
        PrivilegedFeatures(),
    ]
