"""Study-area definitions shared by every script.

Bounds are grid-cell edges in degrees (longitude in [-180, 180]). OISST v2.1 cell
centres sit at .125/.375/.625/.875, so a box with integer edges gives exactly
4 cells per degree.
"""

REGIONS = {
    # name: (lon_min, lon_max, lat_min, lat_max)
    "SCS": (104.0, 124.0, 2.0, 26.0),
    "CT": (115.0, 141.0, -11.0, 5.0),
    "GBR": (142.0, 158.0, -26.0, -8.0),
    "CAR": (-90.0, -58.0, 8.0, 28.0),
}

START_YEAR = 1982
END_YEAR = 2025

# Chronological split (inclusive years). Climatology/MMM use the training span only.
TRAIN_YEARS = (1982, 2012)
VAL_YEARS = (2013, 2015)
TEST_YEARS = (2016, 2025)
