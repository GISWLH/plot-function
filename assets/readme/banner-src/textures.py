"""Bake the data textures used by the 3D README banner.

Everything comes from files bundled in the repository:
  * data/ERA5temp_1978_monthly.nc  -> globe (July - January) and monthly temperature slabs
  * data/countries.geojson         -> coastline / border overlay
  * docs/gallery/fig3_era5_profile.png -> the "printed figure" card

Usage: python textures.py <repo-root> <out-dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402


def discrete(cmap_name: str, levels: np.ndarray) -> tuple[ListedColormap, BoundaryNorm]:
    """One colour per interval plus darker extend colours, like plot_function.journal."""
    base = plt.get_cmap(cmap_name)
    n = len(levels) - 1
    colors = base(np.linspace(0.06, 0.94, n + 2))
    cmap = ListedColormap(colors[1:-1])
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    return cmap, BoundaryNorm(levels, n)


def coast_segments(geojson: Path) -> list[np.ndarray]:
    """Natural Earth 50m coastlines via Cartopy; fall back to the bundled country outlines."""
    try:
        import cartopy.io.shapereader as shpreader

        segs = []
        for geom in shpreader.Reader(shpreader.natural_earth("50m", "physical", "coastline")).geometries():
            for line in getattr(geom, "geoms", [geom]):
                segs.append(np.asarray(line.coords, dtype=float))
        return segs
    except Exception as exc:  # offline and no cache
        print("coastlines unavailable, using country outlines:", exc)
    segs: list[np.ndarray] = []
    for feat in json.loads(geojson.read_text(encoding="utf-8"))["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            for ring in poly:
                segs.append(np.asarray(ring, dtype=float))
    return segs


def bake(field: np.ndarray, lon: np.ndarray, lat: np.ndarray, cmap, norm, segs, out: Path,
         size=(4096, 2048), line_alpha=0.55, line_width=0.9, extent=(-180, 180, -90, 90)) -> None:
    w, h = size
    dpi = 200
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.contourf(lon, lat, field, levels=norm.boundaries, cmap=cmap, norm=norm, extend="both",
                antialiased=True)
    ax.add_collection(LineCollection(segs, colors=(0.08, 0.11, 0.16, line_alpha),
                                     linewidths=line_width, capstyle="round", joinstyle="round"))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print("wrote", out, Image.open(out).size)


def main(repo: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ds = xr.open_dataset(repo / "data" / "ERA5temp_1978_monthly.nc")
    t2m = ds["t2m"] - 273.15
    # 0..360 -> -180..180, south-to-north, 0.5 degree is plenty for a texture
    t2m = t2m.assign_coords(longitude=((t2m.longitude + 180) % 360) - 180).sortby("longitude")
    t2m = t2m.sortby("latitude").coarsen(latitude=2, longitude=2, boundary="trim").mean()
    lon, lat = t2m.longitude.values, t2m.latitude.values
    # close the seam
    def wrap(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a, a[:, :1]], axis=1)
    lonw = np.append(lon, lon[0] + 360)

    segs = coast_segments(repo / "data" / "countries.geojson")

    # Globe: seasonal contrast, July minus January.
    jul = t2m.sel(time=t2m.time.dt.month == 7).squeeze().values
    jan = t2m.sel(time=t2m.time.dt.month == 1).squeeze().values
    s_cmap, s_norm = discrete("RdBu_r", np.arange(-40, 41, 8))
    bake(wrap(jul - jan), lonw, lat, s_cmap, s_norm, segs, out / "globe.png",
         size=(4096, 2048), line_alpha=0.5, line_width=1.1)

    # Monthly 2 m temperature: the time slices of the NetCDF "cube".
    cmap, norm = discrete("RdYlBu_r", np.arange(-28, 33, 4))
    for month in (1, 4, 7, 10):
        field = t2m.sel(time=t2m.time.dt.month == month).squeeze().values
        bake(wrap(field), lonw, lat, cmap, norm, segs, out / f"slab_{month:02d}.png",
             size=(2048, 1024), line_alpha=0.6, line_width=1.4)

    # Figure card: the real gallery output, padded onto a white sheet.
    fig3 = Image.open(repo / "docs" / "gallery" / "fig3_era5_profile.png").convert("RGB")
    pad = 60
    sheet = Image.new("RGB", (fig3.width + 2 * pad, fig3.height + 2 * pad), "white")
    sheet.paste(fig3, (pad, pad))
    sheet.save(out / "card.png")
    print("wrote", out / "card.png", sheet.size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
