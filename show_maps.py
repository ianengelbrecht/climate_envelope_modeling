#!/usr/bin/env python3
"""
Plot reticulated python climatic envelope:
- Global view with country borders + occurrence points
- South Africa zoom with country borders

Uses cartopy shapereader (Natural Earth).
"""
from glob import glob
import os
import rasterio
from rasterio.windows import from_bounds, transform as window_transform
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-GUI backend
import matplotlib.pyplot as plt
import pandas as pd
import cartopy.io.shapereader as shpreader
import shapely.geometry as geom
from shapely.geometry.base import BaseGeometry
from matplotlib.colors import ListedColormap

# Light bluish-green for suitability (1)
# Transparent for 0
range_cmap = ListedColormap([
    (0, 0, 0, 0),           # value 0 → transparent
    (0.55, 0.85, 0.80, 1),  # value 1 → light bluish-green (RGB + full alpha)
])

# =========================
# CONFIG
# =========================

species = "Trimeresurus albolabris"
SUBDIR = "./trim_alb_north"
ENVELOPE_TYPE = "strict"  # options: "trimmed", "strict", "padded"

IN_TIF = f"{SUBDIR}/climatic_envelope_global_{ENVELOPE_TYPE}.tif"

# theres only one csv in the subdir, get it
csv_files = glob(f"{SUBDIR}/*.csv")
if len(csv_files) != 1:
    raise RuntimeError(f"Expected exactly one CSV in {SUBDIR}, found {len(csv_files)}")
INAT_CSV = csv_files[0]

LAT_COL = "latitude"
LON_COL = "longitude"

GLOBAL_PNG = f"{SUBDIR}/{SUBDIR}_envelope_global_{ENVELOPE_TYPE}.png"
SA_PNG = f"{SUBDIR}/{SUBDIR}_envelope_south_africa_{ENVELOPE_TYPE}.png"

SA_MIN_LON = 16.0
SA_MAX_LON = 33.0
SA_MIN_LAT = -35.0
SA_MAX_LAT = -22.0

# =========================
# HELPERS
# =========================

def raster_extent(transform, width, height):
    minx = transform.c
    maxx = transform.c + transform.a * width
    maxy = transform.f
    miny = transform.f + transform.e * height
    return (minx, maxx, miny, maxy)


def draw_geom(ax, g: BaseGeometry, **kwargs):
    """
    Draw a shapely geometry (Polygon, MultiPolygon, LineString, MultiLineString)
    on a Matplotlib axis.
    """
    if g.is_empty:
        return

    gtype = g.geom_type

    if gtype == "Polygon":
        xs, ys = g.exterior.xy
        ax.plot(xs, ys, **kwargs)
        # interiors (holes) are usually irrelevant for country borders
    elif gtype == "MultiPolygon":
        for poly in g.geoms:
            draw_geom(ax, poly, **kwargs)
    elif gtype in ("LineString", "LinearRing"):
        xs, ys = g.xy
        ax.plot(xs, ys, **kwargs)
    elif gtype == "MultiLineString":
        for line in g.geoms:
            xs, ys = line.xy
            ax.plot(xs, ys, **kwargs)
    else:
        # For any collection/other types, recurse if possible
        if hasattr(g, "geoms"):
            for part in g.geoms:
                draw_geom(ax, part, **kwargs)

# =========================
# MAIN
# =========================

def main():
    # Natural Earth country borders via cartopy
    shp_path = shpreader.natural_earth(
        resolution="110m",
        category="cultural",
        name="admin_0_countries",
    )
    reader = shpreader.Reader(shp_path)
    countries = list(reader.geometries())

    # Occurrence points
    occ = pd.read_csv(INAT_CSV)[[LAT_COL, LON_COL]].dropna().drop_duplicates()

    with rasterio.open(IN_TIF) as ds:
        data = ds.read(1)
        transform = ds.transform
        height = ds.height
        width = ds.width

        extent_global = raster_extent(transform, width, height)

        # ------------- GLOBAL -------------
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.imshow(
            data,                  # use raw 0/1 data
            extent=extent_global,
            origin="upper",
            cmap=range_cmap,
            vmin=0, vmax=1,        # IMPORTANT: fix the scaling
            interpolation="none"
        )

        # Country borders
        for g in countries:
            draw_geom(ax, g, color="black", linewidth=0.4)

        # Occurrence points
        ax.scatter(
            occ[LON_COL],
            occ[LAT_COL],
            s=4,
            c="#2a6460",    # darker teal
            alpha=0.9,
            linewidths=0
        )

        ax.set_title(f"{species} climatic envelope — Global")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        plt.tight_layout()
        plt.savefig(GLOBAL_PNG, dpi=300)
        print(f"Saved global map to {GLOBAL_PNG}")

        # ------------- SOUTH AFRICA -------------
        sa_window = from_bounds(
            SA_MIN_LON, SA_MIN_LAT,
            SA_MAX_LON, SA_MAX_LAT,
            transform
        )

        sa_data = ds.read(1, window=sa_window)
        sa_masked = np.ma.masked_where(sa_data == 0, sa_data)

        sa_transform = window_transform(sa_window, transform)
        sa_extent = raster_extent(sa_transform, sa_window.width, sa_window.height)

        fig2, ax2 = plt.subplots(figsize=(6, 8))

        ax2.imshow(
            sa_data,               # 0/1
            extent=sa_extent,
            origin="upper",
            cmap=range_cmap,
            vmin=0, vmax=1,
            interpolation="none"
        )

        # Clip borders to SA bbox just for neatness
        bbox_poly = geom.box(SA_MIN_LON, SA_MIN_LAT, SA_MAX_LON, SA_MAX_LAT)
        for g in countries:
            clipped = g.intersection(bbox_poly)
            if not clipped.is_empty:
                draw_geom(ax2, clipped, color="black", linewidth=0.4)

        ax2.set_xlim(SA_MIN_LON, SA_MAX_LON)
        ax2.set_ylim(SA_MIN_LAT, SA_MAX_LAT)

        ax2.set_title(f"{species} climatic envelope — South Africa")
        ax2.set_xlabel("Longitude")
        ax2.set_ylabel("Latitude")

        plt.tight_layout()
        plt.savefig(SA_PNG, dpi=300)
        print(f"Saved South Africa map to {SA_PNG}")

if __name__ == "__main__":
    main()
