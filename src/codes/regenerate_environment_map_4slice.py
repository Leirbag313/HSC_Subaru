#!/usr/bin/env python3
"""Regenerate the ELAIS-N1 environment map from recovered inputs.

The original SDSS/FIREFLY tracer table and the environment-assignment code were
not recovered.  This script therefore queries a documented SDSS DR16 proxy
sample using the public SkyServer service and retains the frozen environment
labels only as legacy catalog categories.  The nominal 1 and 2.5 Mpc bands are
drawn for auditability, not as resolution-validated filament boundaries.
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import urllib.parse
import urllib.request

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/hsc-environment-map-mpl")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from astropy.cosmology import Planck15
from astropy.io import fits
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
AUDIT_INPUTS = HERE.parent / "phase2_science_audit_2026-08-24" / "input_snapshots"
FIGURE_DIR = HERE / "figures"
SOURCE_DIR = HERE / "figure_sources"
TRACER_CACHE = SOURCE_DIR / "sdss_dr16_tracer_proxy.csv"
AUDIT_REPORT = HERE / "ENVIRONMENT_MAP_AUDIT.md"

FILAMENT_FILE = AUDIT_INPUTS / "cosmic_fila_ELAIS-N1.fits"
CLUSTER_FILE = AUDIT_INPUTS / "swire_ELAIS-N1.fits"
GALAXY_FILE = AUDIT_INPUTS / "galaxies_env_DESI_updated.fits"


def fits_frame(path: Path) -> pd.DataFrame:
    with fits.open(path, memmap=False) as hdul:
        data = hdul[1].data
        out = {}
        for name in data.names:
            arr = np.asarray(data[name])
            if arr.dtype.kind in "SU":
                arr = arr.astype(str)
            elif not arr.dtype.isnative:
                arr = arr.byteswap().view(arr.dtype.newbyteorder("="))
            out[name] = arr
    return pd.DataFrame(out)


def query_sdss_tracers(
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    z_min: float,
    z_max: float,
) -> pd.DataFrame:
    """Return a reproducible proxy for the missing FIREFLY DR16 tracer table."""
    sql = f"""
SELECT specObjID,ra,dec,z,zErr,class,run2d
FROM SpecObjAll
WHERE ra BETWEEN {ra_min:.8f} AND {ra_max:.8f}
  AND dec BETWEEN {dec_min:.8f} AND {dec_max:.8f}
  AND z BETWEEN {z_min:.10f} AND {z_max:.10f}
  AND class='GALAXY'
  AND zErr>0
  AND z>zErr
  AND (run2d='26' OR run2d='v5_13_0')
""".strip()
    params = urllib.parse.urlencode({"cmd": sql, "format": "csv"})
    url = "https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch?" + params
    request = urllib.request.Request(url, headers={"User-Agent": "HSC-paper-environment-audit/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read().decode("utf-8")
    tracers = pd.read_csv(io.StringIO(payload), comment="#")
    if tracers.empty:
        raise RuntimeError("The bounded SDSS DR16 tracer-proxy query returned no rows.")

    # Multiple spectra of the same target are common.  Coordinates rounded to
    # 0.0001 degree merge the obvious repeats without affecting this map scale.
    tracers["ra_key"] = tracers["ra"].round(4)
    tracers["dec_key"] = tracers["dec"].round(4)
    tracers = (
        tracers.sort_values(["ra", "dec", "zErr"])
        .drop_duplicates(["ra_key", "dec_key"], keep="first")
        .drop(columns=["ra_key", "dec_key"])
        .reset_index(drop=True)
    )
    tracers.attrs["query_url"] = url
    return tracers


def physical_xy(ra, dec, ra0: float, dec0: float, distance_mpc: float):
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    x = np.deg2rad(ra - ra0) * np.cos(np.deg2rad(dec0)) * distance_mpc
    y = np.deg2rad(dec - dec0) * distance_mpc
    return x, y


def make_map(refresh_tracers: bool = False) -> dict:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    ridges = fits_frame(FILAMENT_FILE)
    clusters = fits_frame(CLUSTER_FILE)
    galaxies = fits_frame(GALAXY_FILE)

    z_min = float(ridges["z_low"].min())
    z_max = float(ridges["z_high"].max())
    z_ref = float(np.median((ridges["z_low"] + ridges["z_high"]) / 2))
    distance_mpc = float(Planck15.angular_diameter_distance(z_ref).value)

    ra_min = float(min(ridges["RA"].min(), galaxies["RA_2"].min()) - 0.10)
    ra_max = float(max(ridges["RA"].max(), galaxies["RA_2"].max()) + 0.10)
    dec_min = float(min(ridges["DEC"].min(), galaxies["Dec_2"].min()) - 0.10)
    dec_max = float(max(ridges["DEC"].max(), galaxies["Dec_2"].max()) + 0.10)

    query_url = ""
    if refresh_tracers or not TRACER_CACHE.exists():
        tracers = query_sdss_tracers(ra_min, ra_max, dec_min, dec_max, z_min, z_max)
        query_url = tracers.attrs.get("query_url", "")
        tracers.to_csv(TRACER_CACHE, index=False)
    else:
        tracers = pd.read_csv(TRACER_CACHE)

    z_cluster = clusters["zsp"].where(np.isfinite(clusters["zsp"]), clusters["zph"])
    cluster_mask = (
        (z_cluster >= z_min)
        & (z_cluster < z_max)
        & clusters["RAJ2000"].between(ra_min, ra_max)
        & clusters["DEJ2000"].between(dec_min, dec_max)
    )
    clusters_plot = clusters.loc[cluster_mask].copy()
    clusters_plot["z_used"] = z_cluster.loc[cluster_mask]

    # Common sky bounds.  The four SCONCE redshift slices are plotted
    # separately below; combining them in one sky plane produces apparent
    # intersections between structures that are separated along the line of
    # sight.
    ra0 = 0.5 * (ra_min + ra_max)
    dec0 = 0.5 * (dec_min + dec_max)
    grid_ra = np.linspace(ra_min, ra_max, 440)
    grid_dec = np.linspace(dec_min, dec_max, 320)
    grid_ra_2d, grid_dec_2d = np.meshgrid(grid_ra, grid_dec)

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 9.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.895, bottom=0.215, wspace=0.06, hspace=0.14)

    # Okabe--Ito colors, with opacity plus boundary style so the two nominal
    # bands remain distinct in grayscale.
    outer_band = "#D7E6EF"
    outer_edge = "#6C8FA6"
    inner_band = "#9ED9F2"
    inner_edge = "#2296C9"
    ridge_color = "#0072B2"
    env = galaxies["environment"].astype(str)
    category_styles = {
        "cl_int": ("Cluster interior", "o", "#D55E00", "#7A2D00", True),
        "cl_ext": ("Cluster outskirts", "s", "#E69F00", "#8C5E00", True),
        "fila_int": ("Ridge-proximate, ≤1 Mpc (legacy)", "^", "#009E73", "#005D45", True),
        "fila_ext": ("Ridge-proximate, 1–2.5 Mpc (legacy)", "v", "#0072B2", "#003F63", True),
        "field": ("Field", "o", "none", "#555555", False),
        "unclassified": ("Unclassified", "x", "#111111", "#111111", True),
    }

    slices = (
        ridges[["z_low", "z_high"]]
        .drop_duplicates()
        .sort_values(["z_low", "z_high"])
        .itertuples(index=False, name=None)
    )
    slice_members = np.zeros(len(galaxies), dtype=bool)
    for ax, (z_low, z_high) in zip(axes.flat, slices):
        ridge_mask = np.isclose(ridges["z_low"], z_low) & np.isclose(ridges["z_high"], z_high)
        tracer_mask = tracers["z"].between(z_low, z_high, inclusive="left")
        galaxy_mask = galaxies["z_2"].between(z_low, z_high, inclusive="left")
        cluster_slice_mask = clusters_plot["z_used"].between(z_low, z_high, inclusive="left")
        slice_members |= galaxy_mask.to_numpy()

        ridge_slice = ridges.loc[ridge_mask]
        z_mid = 0.5 * (float(z_low) + float(z_high))
        slice_distance = float(Planck15.angular_diameter_distance(z_mid).value)
        ridge_x, ridge_y = physical_xy(
            ridge_slice["RA"], ridge_slice["DEC"], ra0, dec0, slice_distance
        )
        tree = cKDTree(np.column_stack([ridge_x, ridge_y]))
        grid_x, grid_y = physical_xy(
            grid_ra_2d, grid_dec_2d, ra0, dec0, slice_distance
        )
        nearest_mpc = tree.query(
            np.column_stack([grid_x.ravel(), grid_y.ravel()]), k=1
        )[0].reshape(grid_ra_2d.shape)

        ax.contourf(
            grid_ra_2d,
            grid_dec_2d,
            nearest_mpc,
            levels=[0, 1.0, 2.5],
            colors=[inner_band, outer_band],
            alpha=0.55,
            antialiased=True,
            zorder=0,
        )
        ax.contour(
            grid_ra_2d,
            grid_dec_2d,
            nearest_mpc,
            levels=[1.0, 2.5],
            colors=[inner_edge, outer_edge],
            linewidths=[0.75, 0.65],
            linestyles=["-", "--"],
            alpha=0.9,
            zorder=1,
        )
        ax.scatter(
            tracers.loc[tracer_mask, "ra"],
            tracers.loc[tracer_mask, "dec"],
            s=8,
            marker=".",
            c="#777777",
            alpha=0.50,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            ridge_slice["RA"],
            ridge_slice["DEC"],
            s=5,
            marker="o",
            facecolors=ridge_color,
            edgecolors="none",
            alpha=0.95,
            zorder=3,
        )
        ax.scatter(
            clusters_plot.loc[cluster_slice_mask, "RAJ2000"],
            clusters_plot.loc[cluster_slice_mask, "DEJ2000"],
            s=82,
            marker="*",
            c="#F0E442",
            edgecolors="#111111",
            linewidths=0.75,
            zorder=7,
        )

        for code, (_, marker, face, edge, _) in category_styles.items():
            mask = galaxy_mask & env.eq(code)
            kwargs = dict(
                x=galaxies.loc[mask, "RA_2"],
                y=galaxies.loc[mask, "Dec_2"],
                s=30 if code != "unclassified" else 27,
                marker=marker,
                linewidths=0.8,
                zorder=6,
            )
            if marker == "x":
                kwargs.update(c=face)
            else:
                kwargs.update(facecolors=face, edgecolors=edge)
            ax.scatter(**kwargs)

        ax.set_xlim(ra_max, ra_min)  # Astronomical convention: RA increases leftward.
        ax.set_ylim(dec_min, dec_max)
        ax.set_aspect(1.0 / np.cos(np.deg2rad(dec0)))
        ax.set_title(
            rf"${float(z_low):.4f} \leq z < {float(z_high):.4f}$"
            + f"   (galaxies: {int(galaxy_mask.sum())})",
            pad=5,
        )
        ax.grid(color="#BDBDBD", linewidth=0.35, alpha=0.28, zorder=-1)
        ax.tick_params(direction="in", top=True, right=True)

    bandwidth_mpc = ridges["bw"].to_numpy(float) * distance_mpc
    uncertainty_mpc = ridges["unc_meas"].to_numpy(float) * distance_mpc
    galaxies_outside_slices = int((~slice_members).sum())

    fig.suptitle("ELAIS-N1 recovered environment structure by redshift slice", fontsize=14, y=0.965)
    fig.text(
        0.5,
        0.925,
        "Nominal ridge-distance bands are shown for audit only; they are not resolution-validated filament widths",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#444444",
    )
    fig.supxlabel("Right ascension, RA (deg; J2000)", fontsize=11, y=0.165)
    fig.supylabel("Declination, Dec (deg; J2000)", fontsize=11, x=0.018)

    handles = [
        Line2D([], [], linestyle="none", marker=".", markersize=7, color="#6E6E6E", alpha=0.65,
               label=f"SDSS DR16 tracer proxy (N={len(tracers)})"),
        Line2D([], [], linestyle="none", marker="o", markersize=4.3, color=ridge_color,
               label=f"SCONCE ridge samples (N={len(ridges)}; four slices)"),
        Patch(facecolor=inner_band, edgecolor=inner_edge, alpha=0.65, label="Nominal ≤1 Mpc band"),
        Patch(facecolor=outer_band, edgecolor=outer_edge, linestyle="--", alpha=0.65,
              label="Nominal 1–2.5 Mpc band"),
        Line2D([], [], linestyle="none", marker="*", markersize=11, markerfacecolor="#F0E442",
               markeredgecolor="#111111", label=f"WHL cluster centers (N={len(clusters_plot)})"),
    ]
    for code, (label, marker, face, edge, _) in category_styles.items():
        if marker == "x":
            handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=6,
                                  color=face, label=f"{label} (N={env.eq(code).sum()})"))
        else:
            handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=6,
                                  markerfacecolor=face, markeredgecolor=edge,
                                  label=f"{label} (N={env.eq(code).sum()})"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=4,
        frameon=False,
        handletextpad=0.55,
        columnspacing=1.05,
    )

    png_path = FIGURE_DIR / "environments.png"
    pdf_path = FIGURE_DIR / "environments.pdf"
    fig.savefig(png_path, dpi=320, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    legacy_inner = env.eq("fila_int")
    legacy_outer = env.eq("fila_ext")
    inner_bad = int((galaxies.loc[legacy_inner, "fila_dist"] > 1.0).sum())
    outer_bad = int(
        (
            (galaxies.loc[legacy_outer, "fila_dist"] <= 1.0)
            | (galaxies.loc[legacy_outer, "fila_dist"] > 2.5)
        ).sum()
    )
    results = {
        "z_min": z_min,
        "z_max": z_max,
        "z_ref": z_ref,
        "distance_mpc": distance_mpc,
        "tracer_n": int(len(tracers)),
        "ridge_n": int(len(ridges)),
        "cluster_n": int(len(clusters_plot)),
        "galaxies_in_slices": int(slice_members.sum()),
        "galaxies_outside_slices": galaxies_outside_slices,
        "bandwidth_min": float(bandwidth_mpc.min()),
        "bandwidth_median": float(np.median(bandwidth_mpc)),
        "bandwidth_max": float(bandwidth_mpc.max()),
        "uncertainty_median": float(np.median(uncertainty_mpc)),
        "uncertainty_p16": float(np.percentile(uncertainty_mpc, 16)),
        "uncertainty_p84": float(np.percentile(uncertainty_mpc, 84)),
        "inner_label_violations": inner_bad,
        "outer_label_violations": outer_bad,
        "query_url": query_url,
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
    }
    return results


def write_audit(results: dict) -> None:
    report = f"""# Environment map resolution audit

## Recovered inputs

- Frozen analysis sample: `galaxies_env_DESI_updated.fits` (171 galaxies).
- SCONCE ridge subset: `cosmic_fila_ELAIS-N1.fits` ({results['ridge_n']} ridge samples in four 20-comoving-Mpc slices, `{results['z_min']:.5f} <= z < {results['z_max']:.5f}`).
- Cluster-center subset: `swire_ELAIS-N1.fits`; {results['cluster_n']} WHL centers fall inside the plotted SCONCE redshift and sky bounds.
- Tracer proxy: {results['tracer_n']} de-duplicated SDSS DR16 spectra selected from `SpecObjAll` with the published SCONCE preprocessing conditions (`class='GALAXY'`, positive reliable redshift, and `run2d` equal to `26` or `v5_13_0`). This is a documented proxy because the original FIREFLY tracer table was not recovered.
- The map is split into the four SCONCE redshift slices. {results['galaxies_in_slices']} frozen-sample galaxies fall inside those slices; {results['galaxies_outside_slices']} lie outside the recovered SCONCE redshift coverage and are not plotted.

## Resolution test

At the median slice redshift `z={results['z_ref']:.5f}`, the Planck15 angular-diameter distance is {results['distance_mpc']:.1f} Mpc.

- Stored SCONCE angular bandwidth: {results['bandwidth_min']:.1f}--{results['bandwidth_max']:.1f} Mpc physical (median {results['bandwidth_median']:.1f} Mpc).
- Bootstrap ridge uncertainty: median {results['uncertainty_median']:.1f} Mpc, with a 16th--84th percentile range of {results['uncertainty_p16']:.1f}--{results['uncertainty_p84']:.1f} Mpc.
- Legacy membership radii: 1 Mpc for filament interiors and 2.5 Mpc for filament outskirts.

The stored SCONCE bandwidth is about nineteen times the 1-Mpc interior radius, and the median ridge uncertainty is also larger than both the 1-Mpc radius and the 2.5-Mpc outer boundary. The recovered product therefore does not resolve those membership radii.

## Frozen-label consistency check

- {results['inner_label_violations']} of 8 `fila_int` rows have stored `fila_dist > 1` Mpc.
- {results['outer_label_violations']} of 10 `fila_ext` rows fall outside the stated `1 < fila_dist <= 2.5` Mpc interval.

Because the ordered assignment code is missing, these discrepancies cannot be corrected safely by relabeling rows. The Phase 3 decision is therefore to keep the catalog values only as legacy ridge-proximity labels, show the nominal bands for auditability, and remove physical interpretation of filament interiors versus outskirts. Filament-specific conclusions are not supported until the tracer catalog, SCONCE configuration, ridge-to-galaxy distance code, and assignment order are recovered or rebuilt at a demonstrably finer scale.
"""
    AUDIT_REPORT.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-tracers", action="store_true")
    args = parser.parse_args()
    results = make_map(refresh_tracers=args.refresh_tracers)
    write_audit(results)
    for key, value in results.items():
        if key != "query_url":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
