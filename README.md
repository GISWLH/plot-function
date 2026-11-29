<p align="center">
  <img src="assets/readme/banner.svg" alt="plot-function: plot_map(&quot;era5.nc&quot;, &quot;t2m&quot;) next to a 3D globe of July minus January temperature, with faded chart accents" width="100%">
</p>

<p align="center">
  <a href="https://github.com/GISWLH/plot-function/actions/workflows/tests.yml"><img src="https://github.com/GISWLH/plot-function/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/version-0.5.0-0b1220" alt="Version 0.5.0">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/GISWLH/plot-function?color=2b6ca3" alt="MIT license"></a>
  <a href="https://github.com/GISWLH/plot-function/stargazers"><img src="https://img.shields.io/github/stars/GISWLH/plot-function?style=flat&logo=github&color=c21c27" alt="GitHub stars"></a>
  <a href="https://github.com/GISWLH/plot-function/commits/main"><img src="https://img.shields.io/github/last-commit/GISWLH/plot-function" alt="Last commit"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#gallery">Gallery</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#journal-toolkit">Journal toolkit</a> ·
  <a href="#command-line">CLI</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#citation">Cite</a>
</p>

**plot-function** turns NetCDF and xarray fields into map figures in the style of *Nature*, *Science* and *Nature Geoscience*. One call gives you a projected map with a discrete colour scale, significance stippling, a statistics inset and a zonal-mean profile **aligned with the map latitudes on any projection**. Every Matplotlib object stays yours to edit.

It is built on **xarray → Cartopy → Matplotlib** and exports 600 dpi raster or editable-text PDF/SVG.

## Highlights

| Feature | What you get |
| :--- | :--- |
| **One call, whole figure** | `plot_map("file.nc", "t2m")` selects the variable and dimensions, normalises coordinates, projects, adds the colour bar and exports. |
| **Journal typography** | `journal_style()` sets Arial/Helvetica (with open fallbacks), 7–9 pt text, 0.5 pt lines and editable PDF/SVG text. `figsize("single" \| "double")` gives 89 / 183 mm column widths. |
| **Discrete colour scales** | `discrete_cmap()` returns a `(cmap, norm)` pair, one colour per interval, with the darkest colours on the triangle ends, as in printed atlases. |
| **Significance & agreement** | `add_stippling()` and `add_hatching()` from a mask, or `Significance(p_values, correction="fdr_bh")` inside `plot_map`. |
| **Statistics insets** | `add_inset_bars()` with hatched low-agreement fractions; `add_inset_histogram()` with stacked groups, log bins and a cumulative curve; `add_inset_density()`. |
| **Aligned marginals** | `add_latitude_profile()`, `add_longitude_profile()` and `add_lat_lon_marginals()` push coordinates through the projection, so 40°N on the profile is level with 40°N on a Robinson or Equal Earth map. |
| **Three-component maps** | `ternary_colors()`, `plot_rgb()` and `add_ternary_legend()` draw RGB maps of three components, with a triangle colour key. |
| **Cartographic polish** | `geo_ticks()` (degree labels, light dashed graticule), `add_land()`, `add_size_legend()`, `add_panel_label()`, `save_figure(dpi=600)`. |

## Gallery

<table>
  <tr>
    <td width="50%" align="center"><a href="docs/gallery/fig1_regimes.png"><img src="docs/gallery/fig1_regimes.png" alt="Two-regime diverging map with stippling, stacked inset bars and aligned zonal profile"></a><br><sub><b>Regime map</b> · two diverging scales · stippling · hatched inset bars · ensemble zonal profile</sub></td>
    <td width="50%" align="center"><a href="docs/gallery/fig2_sites.png"><img src="docs/gallery/fig2_sites.png" alt="Site map with cream land, sized markers and a log histogram inset with cumulative curve"></a><br><sub><b>Site map</b> · cream land · sized markers · log histogram + cumulative curve</sub></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/gallery/fig3_era5_profile.png"><img src="docs/gallery/fig3_era5_profile.png" alt="ERA5 July anomaly on Robinson with aligned latitude profile and histogram"></a><br><sub><b>Robinson + aligned profile</b> · real ERA5 1978 · inter-month IQR and range bands</sub></td>
    <td align="center"><a href="docs/gallery/fig4_regional_significance.png"><img src="docs/gallery/fig4_regional_significance.png" alt="Two regional panels comparing stippling and hatching for significance"></a><br><sub><b>Regional panels</b> · one shared scale · stippling vs hatching · per-panel profiles</sub></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/gallery/fig5_water_marginals.png"><img src="docs/gallery/fig5_water_marginals.png" alt="Water map with a right latitude profile and a bottom longitude profile"></a><br><sub><b>Latitude + longitude marginals</b> · grey no-data · per-row/column area totals · gain/loss panel</sub></td>
    <td align="center"><a href="docs/gallery/fig6_ternary.png"><img src="docs/gallery/fig6_ternary.png" alt="Ternary RGB map with density inset and triangle colour key"></a><br><sub><b>Ternary RGB map</b> · density inset · triangle colour key with rotated edge labels</sub></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/assets/journal-global.png"><img src="docs/assets/journal-global.png" alt="ERA5 annual mean and July minus January on Robinson with land and ocean zonal profiles"></a><br><sub><b>Two-row Robinson</b> · real ERA5 1978 · land / ocean zonal profiles · area-per-class histograms</sub></td>
    <td align="center"><a href="docs/assets/journal-significance.png"><img src="docs/assets/journal-significance.png" alt="Stippling, hatching and outline significance with a Benjamini-Hochberg diagnostic"></a><br><sub><b>Significance, three ways</b> · stippling / hatching / FDR-vs-raw outlines · Benjamini–Hochberg diagnostic</sub></td>
  </tr>
</table>

<sub>Figures 1, 2, 4, 5, 6 and the significance figure use <b>synthetic example data</b> (seeded, and labelled as such in each figure). Figure 3 and the Robinson pair use the bundled ERA5 1978 monthly 2 m temperature file. Layouts 5 and 6 follow published Nature-style figures (Pekel et al. 2016; ternary feature-importance maps): only the layout is borrowed, not their data. Reproduce everything with <code>python examples/journal_figures.py</code> and <code>python examples/journal_gallery.py</code>.</sub>

## Installation

plot-function needs Python 3.10+ and is not on PyPI yet, so install it from a clone:

```bash
git clone https://github.com/GISWLH/plot-function.git
cd plot-function
python -m pip install -e .
```

Optional extras, installed as `python -m pip install -e '.[extra]'`:

- `notebook`: JupyterLab and ipykernel
- `legacy`: Salem, GeoPandas, rioxarray, cmaps and scikit-image for the original `utils.plot` helpers
- `dev`: pytest, ruff and build

## Quick start

A complete figure from the bundled NetCDF file:

```python
import numpy as np
from plot_function import plot_map, Profile, Distribution

result = plot_map(
    "data/ERA5temp_1978_monthly.nc", "t2m",
    reduce="time", offset=-273.15, units="°C",
    cmap="RdYlBu_r", levels=np.arange(-40, 41, 5),
    title="Annual-mean 2 m air temperature",
    profiles=Profile(style="band", reference=0, label="Zonal mean ± 1 s.d."),
    distribution=Distribution(style="bars", weights="coslat", color="map"),
    panel_label="a",
    output="annual_mean.png", dpi=600,
)
```

`plot_map` returns a `MapResult` with `.figure`, `.axes`, `.artist`, `.colorbar`, `.data`, `.profiles` and `.distribution`, so you can keep editing the figure.

For your own data, open a field first, then map it:

```python
from plot_function import open_field, plot_map

field = open_field("your-data.nc", variable="temperature", isel={"time": 0}, sel={"level": 850})
plot_map(field, projection="platecarree", extent=[90, 145, 5, 55], output="map.pdf")
```

Rectilinear lat/lon grids are supported; see the [data contract](docs/API.md#data-contract).

## Journal toolkit

`plot_function.journal` decorates *any* Cartopy axes, so you can build fully custom multi-panel figures. This is [`examples/journal_quickstart.py`](examples/journal_quickstart.py):

```python
import numpy as np, matplotlib.pyplot as plt, cartopy.crs as ccrs
import plot_function.journal as pj

lon, lat = np.arange(-179.5, 180, 1.0), np.arange(-59.5, 90, 1.0)
field = (8 * np.sin(np.deg2rad(2 * lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]
         + 4 * np.sin(np.deg2rad(3 * lat))[:, None])          # example data
low_agreement = np.abs(field) < 1.5

with pj.journal_style():
    fig = plt.figure(figsize=pj.figsize("double", 0.45))
    ax = fig.add_axes([0.06, 0.24, 0.78, 0.72], projection=ccrs.PlateCarree())
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    cmap, norm = pj.discrete_cmap("BrBG", np.arange(-10, 10.1, 2.5), extend="both")
    mesh = ax.pcolormesh(lon, lat, field, cmap=cmap, norm=norm, transform=ccrs.PlateCarree())
    ax.coastlines(lw=0.3)
    pj.geo_ticks(ax, xticks=range(-180, 181, 60), yticks=range(-40, 81, 20))
    pj.add_stippling(ax, lon, lat, low_agreement, stride=3)
    pj.add_inset_bars(ax, ["Drier", "Wetter"], [42, 58], hatched=[9, 12],
                      colors=["#a6611a", "#018571"], ylabel="Area [%]")
    pj.add_latitude_profile(ax, lat, field.mean(1), lower=np.percentile(field, 25, 1),
                            upper=np.percentile(field, 75, 1), xlabel="Zonal mean")
    pj.add_colorbar(mesh, ax, title="Example regime", label="Δ [units]")
    pj.add_panel_label(ax, "a")
    pj.save_figure(fig, "my_figure.png", dpi=600)      # or formats=("png", "pdf")
```

<details>
<summary><b>All journal helpers</b></summary>
<br>

| Helper | What it draws |
| :--- | :--- |
| `journal_style()`, `figsize()` | Temporary rcParams for 7–9 pt Arial-like figures; 89 / 120 / 183 mm widths |
| `discrete_cmap(cmap, levels, extend)` | One colour per interval, darkest colours on the triangle ends |
| `add_colorbar(mappable, ax, title=, label=)` | Slim bar with triangle ends, bold title above and label below |
| `geo_ticks(ax, xticks=, yticks=)` | `60°E` / `40°N` (or signed `−30°`) ticks and a light dashed graticule |
| `add_stippling`, `add_hatching`, `hatch_patch` | Low-agreement / significance overlays and their legend handles |
| `add_inset_bars(..., hatched=)` | Category bars with hatched uncertain fractions |
| `add_inset_histogram(groups, log=, cumulative=)` | Stacked histogram, total outline, cumulative curve on a twin axis |
| `add_inset_density(groups)` | Overlapping density histograms with a legend |
| `add_latitude_profile`, `add_longitude_profile` | Projection-aligned marginal profiles with IQR / range bands or members |
| `add_lat_lon_marginals`, `cell_area_km2`, `marginal_totals` | Right latitude + bottom longitude profiles locked to the map, with area totals |
| `ternary_colors`, `plot_rgb`, `add_ternary_legend` | Three-component RGB maps and the triangle colour key |
| `add_land`, `add_size_legend`, `add_panel_label`, `save_figure` | Cream land and borders, marker-size legend, **(a)** labels, 600 dpi export |

Full signatures: [API reference → `plot_function.journal`](docs/API.md#plot_functionjournal).

</details>

## Command line

```bash
plot-function inspect data/ERA5temp_1978_monthly.nc      # variables, dimensions, units
plot-function plot data/ERA5temp_1978_monthly.nc --variable t2m --isel '{"time": 6}' \
  --offset -273.15 --units '°C' --profile right --distribution bars --output july.png
```

Existing notebooks keep working through `from utils import plot`; see the [migration notes](docs/MIGRATION.md).

## Documentation

| Guide | Covers |
| :--- | :--- |
| [API reference](docs/API.md) | `open_field`, `plot_map`, `MapResult`, the data contract, offline use and troubleshooting |
| [Research-figure guide](docs/RESEARCH_FIGURES.md) | Profiles, distributions, weights, FDR-corrected significance in `plot_map` |
| [Migration notes](docs/MIGRATION.md) | Moving from the original notebook helpers to the new API |
| [Data provenance](docs/assets/README.md) | Bundled ERA5 sample, Natural Earth attribution, gallery data sources |
| [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) | Release notes and how to send a pull request |

## Development

```bash
python -m pip install -e '.[dev]'
pytest && ruff check plot_function utils tests examples
python examples/journal_figures.py --dpi 600 --pdf     # rebuild the gallery
```

The globe in the banner above is the July − January 2 m temperature contrast from the bundled ERA5 file, rendered with three.js; the faded chart accents are procedural. To rebuild it, see [`assets/readme/banner-src`](assets/readme/banner-src).

## Citation

If plot-function helped your paper, please cite it. GitHub's **“Cite this repository”** button reads [`CITATION.cff`](CITATION.cff).

```bibtex
@software{wang_plot_function,
  author  = {Wang, Longhao},
  title   = {plot-function: journal-grade maps from NetCDF with xarray, Cartopy and Matplotlib},
  url     = {https://github.com/GISWLH/plot-function},
  version = {0.5.0},
  license = {MIT}
}
```

If it saved you an afternoon of fiddling with Cartopy, a ⭐ helps other geoscientists find it.

## Related projects

- [IPCC](https://github.com/GISWLH/IPCC): IPCC-style climate visualisation
- [CAS-Canglong](https://github.com/GISWLH/CAS-Canglong)
- [WeatherAI](https://github.com/GISWLH/WeatherAI): a weather AI model zoo
- [GeoAreaWeight](https://github.com/GISWLH/GeoAreaWeight): area-weighted means
- [cartopy-robinson-lat-clip](https://github.com/GISWLH/cartopy-robinson-lat-clip)

**Author:** Longhao Wang · [homepage](https://giswlh.github.io/) · [GitHub](https://github.com/GISWLH) · [Google Scholar](https://scholar.google.com/citations?user=ei3oenUAAAAJ) · [ORCID](https://orcid.org/0000-0002-4642-4701) · [Hugging Face](https://huggingface.co/LonghaoWang)

## Star history

<a href="https://star-history.com/#GISWLH/plot-function&Date">
  <img src="https://api.star-history.com/svg?repos=GISWLH/plot-function&type=Date" alt="Star history chart" width="600">
</a>

## License

[MIT](LICENSE) © Longhao Wang. Source datasets keep their own terms; see [docs/assets/README.md](docs/assets/README.md) for the ERA5 sample and Natural Earth attribution.
