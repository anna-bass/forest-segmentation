"""tile_cutter.py
=================
Slice a *massive* GeoTIFF (or any raster supported by GDAL) into square tiles while **preserving all geospatial metadata**.  Each tile is
written as a Cloud‑Optimised GeoTIFF with its own CRS + affine transform so
you can mosaic model predictions back to a georeferenced raster later.

Usage
-----
```bash
pip install rasterio tqdm

python tile_cutter.py /path/to/forest_big.tif ./tiles \
    --tile-size 1024 \
    --overlap 256 \
    --cog          # (optional) write Cloud‑Optimised GeoTIFFs
```

Output filenames look like `forest_big_x8192_y6144.tif`, where the
suffix encodes the *pixel* offsets in the original raster.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
from rasterio.enums import Resampling
from rasterio.shutil import copy as rio_copy
from tqdm import tqdm

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def _enumerate_windows(width: int, height: int, tile_size: int, overlap: int) -> List[Tuple[int, int]]:
    """Generate (col_off, row_off) pairs for the upper‑left corner of each tile."""
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("overlap must be < tile_size")

    positions = []
    for row_off in range(0, height, stride):
        if row_off + tile_size > height:  # shift window to stay inside image
            row_off = max(0, height - tile_size)
        for col_off in range(0, width, stride):
            if col_off + tile_size > width:
                col_off = max(0, width - tile_size)
            positions.append((col_off, row_off))
    # de‑duplicate (edges may produce duplicates after shifting)
    return list(dict.fromkeys(positions))


def _window_transform(src_transform: Affine, col_off: int, row_off: int) -> Affine:
    """Return the affine transform for a child window with top‑left offset."""
    return src_transform * Affine.translation(col_off, row_off)

# -----------------------------------------------------------------------------
# Main tiling routine
# -----------------------------------------------------------------------------

def save_geotiff_tiles(
    img_path: Path,
    out_dir: Path,
    tile_size: int = 1024,
    overlap: int = 256,
    cog: bool = False,
):
    """Cut a (potentially huge) GeoTIFF into georeferenced tiles.

    Args:
        img_path:  path to the input GeoTIFF.
        out_dir:   directory where tiles will be stored.
        tile_size: length of the square tile (pixels).
        overlap:   pixel overlap between adjacent tiles.
        cog:       if True, convert each output to a Cloud‑Optimised GeoTIFF.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = img_path.stem

    with rasterio.open(img_path) as src:
        positions = _enumerate_windows(src.width, src.height, tile_size, overlap)

        meta = src.meta.copy()
        meta.update({"height": tile_size, "width": tile_size, "transform": None})
        if cog:
            # we will write to a tmp file then COG‑optimise via rio_copy
            cog_opts = {
                "driver": "COG",
                "compress": "deflate",
                "overview_resampling": Resampling.average,
            }

        for col_off, row_off in tqdm(positions, desc="Tiling"):
            window = Window(col_off, row_off, tile_size, tile_size)
            transform = _window_transform(src.transform, col_off, row_off)
            meta["transform"] = transform

            tile_name = f"{prefix}_x{col_off}_y{row_off}.tif"
            tile_path = out_dir / tile_name

            with rasterio.open(tile_path, "w", **meta) as dst:
                dst.write(src.read(window=window))

            if cog:
                tmp = tile_path.with_suffix(".tmp.tif")
                os.rename(tile_path, tmp)
                rio_copy(tmp, tile_path, **cog_opts)
                os.remove(tmp)

    print(f"Wrote {len(positions)} tiles to {out_dir} (tile_size={tile_size}, overlap={overlap}).")

# -----------------------------------------------------------------------------
# CLI driver
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Slice a huge GeoTIFF into georeferenced tiles.")
    parser.add_argument("image", type=Path, help="Path to the input GeoTIFF.")
    parser.add_argument("output", type=Path, help="Destination directory for tiles.")
    parser.add_argument("--tile-size", "-s", type=int, default=1024, help="Tile size in pixels (default: 1024).")
    parser.add_argument("--overlap", "-o", type=int, default=256, help="Overlap between tiles in pixels (default: 256).")
    parser.add_argument("--cog", action="store_true", help="Write Cloud‑Optimised GeoTIFFs (adds a small processing overhead).")

    args = parser.parse_args()
    save_geotiff_tiles(args.image, args.output, args.tile_size, args.overlap, args.cog)

if __name__ == "__main__":
    main()
