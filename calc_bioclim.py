# get the climatic envelope from the iNat distribution data

#!/usr/bin/env python3
"""
Reticulated python climatic envelope model (global projection).

Steps:
1. Load iNaturalist records (lat/lon).
2. Extract climate values from WorldClim rasters (Bio1,5,6,12,15).
3. Compute strict min/max for each variable and pad by 5% of the range.
4. Apply this envelope globally to create a 0/1 suitability raster.

Assumptions:
- All Bio rasters are single-band, same CRS, same extent, same resolution.
- Units are whatever WorldClim uses (no transformation done here).
"""
from glob import glob
from os import path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

# =========================
# CONFIG
# =========================

# PARAMS!!!!
SUBDIR = "./trim_alb_north"

# trimmed, strict, or padded:
ENVELOPE_TYPE = "strict"  # options: "trimmed", "strict", "padded"

# Column names in your CSV for latitude and longitude
LAT_COL = "latitude"
LON_COL = "longitude"

# WorldClim Bioclim raster paths (global)
# Replace these with your actual filenames
BIO_FILES = {
    "bio1":  "wc2.1_5m_bio_1.tif",
    "bio5":  "wc2.1_5m_bio_5.tif",
    "bio6":  "wc2.1_5m_bio_6.tif",
    "bio12": "wc2.1_5m_bio_12.tif",
    "bio15": "wc2.1_5m_bio_15.tif",
}

# theres only one csv in the subdir, get it
csv_files = glob(f"{SUBDIR}/*.csv")
if len(csv_files) != 1:
    raise RuntimeError(f"Expected exactly one CSV in {SUBDIR}, found {len(csv_files)}")
INAT_CSV = csv_files[0]

# Output suitability raster (0/1)
OUT_TIF = path.join(SUBDIR, f"climatic_envelope_global_{ENVELOPE_TYPE}.tif")

# Padding fraction for envelope; 0.05 = 5% of the observed range on each side
fractions = {
    "trimmed": -0.05,
    "strict": 0.0,
    "padded": 0.05,
}
PADDING_FRACTION = fractions[ENVELOPE_TYPE]

# =========================
# HELPER FUNCTIONS
# =========================

def open_bio_rasters(bio_files):
    """Open bioclim rasters and return list of datasets in consistent order."""
    keys = ["bio1", "bio5", "bio6", "bio12", "bio15"]
    datasets = [rasterio.open(f'./wc2.1_5m_bio/{bio_files[k]}') for k in keys]
    # Basic consistency check
    ref = datasets[0]
    for ds in datasets[1:]:
        if (ds.width != ref.width or ds.height != ref.height or
            ds.transform != ref.transform or ds.crs != ref.crs):
            raise ValueError("Bioclim rasters differ in size/transform/CRS. "
                             "Align them before running this script.")
    return datasets

def extract_at_points(lat_lon_array, datasets):
    """
    Extract environmental values at each (lat, lon) point.

    lat_lon_array: shape (n, 2) => [ [lat, lon], ... ]
    datasets: list of open rasterio datasets (same grid).
    Returns: env_values (n, n_vars) with any rows containing nodata removed.
    """
    env_values = []
    valid_idx = []

    # Assume nodata value from first dataset; others should match
    nodata_vals = [ds.nodata for ds in datasets]

    for idx, (lat, lon) in enumerate(lat_lon_array):
        try:
            # rasterio uses (lon, lat) for index()
            row, col = datasets[0].index(lon, lat)
        except IndexError:
            # Point outside raster bounds
            continue

        vals = []
        nodata_flag = False
        for ds, nd in zip(datasets, nodata_vals):
            arr = ds.read(1, window=Window(col, row, 1, 1))
            v = arr[0, 0]
            if nd is not None and v == nd:
                nodata_flag = True
                break
            vals.append(v)

        if nodata_flag:
            continue

        env_values.append(vals)
        valid_idx.append(idx)

    return np.array(env_values), np.array(valid_idx)


def compute_padded_envelope(env_values, padding_fraction=0.05):
    """
    Compute strict min/max per variable and pad by a fraction of the range.

    env_values: (n_points, n_vars)
    padding_fraction: e.g. 0.05 for 5% of range on each side.
    Returns: lower_bounds, upper_bounds arrays of shape (n_vars,)
    """
    vmin = np.min(env_values, axis=0)
    vmax = np.max(env_values, axis=0)
    vrange = vmax - vmin

    lower = vmin - padding_fraction * vrange
    upper = vmax + padding_fraction * vrange
    return lower, upper


def apply_envelope_globally(datasets, lower, upper, out_path):
    """
    Apply climatic envelope globally using block-wise processing.

    datasets: list of rasterio datasets for the bioclim variables
    lower, upper: arrays of shape (n_vars,) with envelope bounds
    out_path: output GeoTIFF path (0/1 uint8)
    """
    ref = datasets[0]
    n_vars = len(datasets)

    profile = ref.profile
    profile.update(
        dtype=rasterio.uint8,
        count=1,
        compress="deflate",
    )

    # Set a valid nodata for uint8 (and override the float one from WorldClim)
    profile["nodata"] = 255  # 255 will mean "no data" in the output

    with rasterio.open(out_path, "w", **profile) as dst:
        # Iterate over blocks/windows for memory efficiency
        for ji, window in ref.block_windows(1):
            # Read this window from each variable
            stack = []
            for ds in datasets:
                data = ds.read(1, window=window)
                stack.append(data)
            # stack shape: (n_vars, rows, cols)
            stack = np.array(stack)

            # Create mask where all vars within [lower, upper]
            # Broadcast lower/upper over rows/cols
            within_lower = stack >= lower[:, None, None]
            within_upper = stack <= upper[:, None, None]
            suitable = np.logical_and(within_lower, within_upper).all(axis=0)

            # Convert to uint8 (1 = suitable, 0 = unsuitable)
            out_block = suitable.astype(np.uint8)

            # Write the block
            dst.write(out_block, 1, window=window)


# =========================
# MAIN WORKFLOW
# =========================

def main():
    # 1. Load iNat data
    df = pd.read_csv(INAT_CSV)
    if LAT_COL not in df.columns or LON_COL not in df.columns:
        raise ValueError(f"CSV must contain '{LAT_COL}' and '{LON_COL}' columns.")

    occ = df[[LAT_COL, LON_COL]].dropna().to_numpy()

    # Optional: drop duplicate coordinates
    occ = np.unique(occ, axis=0)

    print(f"Loaded {len(occ)} unique occurrence points.")

    # 2. Open rasters
    bio_datasets = open_bio_rasters(BIO_FILES)
    print("Opened bioclim rasters:", ", ".join(BIO_FILES.keys()))

    # 3. Extract climate at occurrence points
    env_values, valid_idx = extract_at_points(occ, bio_datasets)
    print(f"Extracted climate values for {env_values.shape[0]} points "
          f"(some may be outside raster extent or nodata).")

    if env_values.shape[0] == 0:
        raise RuntimeError("No valid points with climate data found. "
                           "Check CRS, extents, and coordinate columns.")

    # 4. Compute padded strict envelope
    lower, upper = compute_padded_envelope(env_values, padding_fraction=PADDING_FRACTION)

    print("Computed padded climatic envelope (min/max with 5% padding):")
    var_names = ["bio1", "bio5", "bio6", "bio12", "bio15"]
    for vname, lo, hi in zip(var_names, lower, upper):
        print(f"  {vname}: {lo:.3f} to {hi:.3f}")

    # 5. Apply envelope globally & write output
    print(f"Applying envelope globally and writing to {OUT_TIF} ...")
    apply_envelope_globally(bio_datasets, lower, upper, OUT_TIF)
    print("Done.")


if __name__ == "__main__":
    main()
