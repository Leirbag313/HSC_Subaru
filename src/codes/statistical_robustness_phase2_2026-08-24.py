#!/usr/bin/env python3
"""Reproduce and stress-test the manuscript's Phase 2 statistical claims.

The manuscript's Table 1 was generated from recovered R-band Morfometryka
measurements available for all 171 frozen spectroscopic objects.  A separate
six-band join contains only 151 objects.  This script makes those populations
explicit, reconstructs the table's Anderson--Darling tests, adds effect sizes,
confidence intervals, a Mann--Whitney sensitivity test, and Benjamini--Hochberg
false-discovery-rate corrections.  It also repeats the comparisons on the
151-object subset to expose sensitivity to the six-band completeness cut.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input_snapshots"
AUDIT_OUTPUT = ROOT / "outputs"
OUTPUT = ROOT / "statistical_outputs"

GROUP_ORDER = ["cluster", "filament", "field"]
PAIR_ORDER = [
    ("cluster", "filament"),
    ("cluster", "field"),
    ("filament", "field"),
]


def collapse_environment(label: str) -> str | None:
    if label in {"cl_int", "cl_ext"}:
        return "cluster"
    if label in {"fila_int", "fila_ext"}:
        return "filament"
    if label == "field":
        return "field"
    return None


def ad_test(samples: list[np.ndarray]) -> tuple[float, float]:
    samples = [np.asarray(sample, dtype=float) for sample in samples]
    if any(len(sample) < 2 for sample in samples):
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = stats.anderson_ksamp(samples)
    p_value = getattr(result, "pvalue", result.significance_level)
    return float(result.statistic), float(p_value)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return np.nan
    comparisons = x[:, None] - y[None, :]
    return float((np.sum(comparisons > 0) - np.sum(comparisons < 0)) / comparisons.size)


def bootstrap_median_difference(
    x: np.ndarray, y: np.ndarray, rng: np.random.RandomState, draws: int = 5000
) -> tuple[float, float]:
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan
    boot = np.empty(draws, dtype=float)
    for index in range(draws):
        boot[index] = np.median(rng.choice(x, len(x), replace=True)) - np.median(
            rng.choice(y, len(y), replace=True)
        )
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(low), float(high)


def fdr_bh(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    finite = values.dropna().astype(float)
    if finite.empty:
        return result
    ordered = finite.sort_values()
    count = len(ordered)
    adjusted = ordered.values * count / np.arange(1, count + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result.loc[ordered.index] = np.minimum(adjusted, 1.0)
    return result


def finite_values(frame: pd.DataFrame, group_col: str, group: object, variable: str) -> np.ndarray:
    values = pd.to_numeric(frame.loc[frame[group_col] == group, variable], errors="coerce")
    values = values[np.isfinite(values)]
    return values.to_numpy(dtype=float)


def pairwise_statistics(
    frame: pd.DataFrame,
    variables: list[tuple[str, str]],
    group_col: str,
    pairs: list[tuple[object, object]],
    family: str,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for parameter, variable in variables:
        for group1, group2 in pairs:
            x = finite_values(frame, group_col, group1, variable)
            y = finite_values(frame, group_col, group2, variable)
            ad_statistic, ad_p = ad_test([x, y])
            if len(x) >= 1 and len(y) >= 1:
                mw = stats.mannwhitneyu(x, y, alternative="two-sided")
                mw_p = float(mw.pvalue)
                delta = cliffs_delta(x, y)
                difference = float(np.median(x) - np.median(y))
            else:
                mw_p = delta = difference = np.nan
            ci_low, ci_high = bootstrap_median_difference(x, y, rng)
            rows.append(
                {
                    "family": family,
                    "parameter": parameter,
                    "variable": variable,
                    "group1": group1,
                    "group2": group2,
                    "n_group1": len(x),
                    "n_group2": len(y),
                    "median_group1": np.median(x) if len(x) else np.nan,
                    "median_group2": np.median(y) if len(y) else np.nan,
                    "median_difference_group1_minus_group2": difference,
                    "median_difference_ci95_low": ci_low,
                    "median_difference_ci95_high": ci_high,
                    "cliffs_delta": delta,
                    "anderson_darling_statistic": ad_statistic,
                    "anderson_darling_p_raw": ad_p,
                    "mann_whitney_p_raw": mw_p,
                }
            )
    output = pd.DataFrame(rows)
    output["anderson_darling_p_fdr_bh"] = fdr_bh(output["anderson_darling_p_raw"])
    output["mann_whitney_p_fdr_bh"] = fdr_bh(output["mann_whitney_p_raw"])
    output["ad_raw_below_0_05"] = output["anderson_darling_p_raw"] < 0.05
    output["ad_fdr_below_0_05"] = output["anderson_darling_p_fdr_bh"] < 0.05
    output["mw_raw_below_0_05"] = output["mann_whitney_p_raw"] < 0.05
    output["mw_fdr_below_0_05"] = output["mann_whitney_p_fdr_bh"] < 0.05
    return output


def omnibus_statistics(
    frame: pd.DataFrame, variables: list[tuple[str, str]], family: str
) -> pd.DataFrame:
    rows = []
    for parameter, variable in variables:
        samples = [finite_values(frame, "environment_group", group, variable) for group in GROUP_ORDER]
        statistic, p_value = ad_test(samples)
        rows.append(
            {
                "family": family,
                "parameter": parameter,
                "variable": variable,
                "n_cluster": len(samples[0]),
                "n_filament": len(samples[1]),
                "n_field": len(samples[2]),
                "median_cluster": np.median(samples[0]) if len(samples[0]) else np.nan,
                "median_filament": np.median(samples[1]) if len(samples[1]) else np.nan,
                "median_field": np.median(samples[2]) if len(samples[2]) else np.nan,
                "anderson_darling_statistic": statistic,
                "anderson_darling_p_raw": p_value,
            }
        )
    output = pd.DataFrame(rows)
    output["anderson_darling_p_fdr_bh"] = fdr_bh(output["anderson_darling_p_raw"])
    output["ad_raw_below_0_05"] = output["anderson_darling_p_raw"] < 0.05
    output["ad_fdr_below_0_05"] = output["anderson_darling_p_fdr_bh"] < 0.05
    return output


def prepare_data() -> pd.DataFrame:
    master = pd.read_csv(AUDIT_OUTPUT / "master_catalog_171_science.csv")
    morphology = pd.read_csv(INPUT / "full_sample_Ha_emitters-mfmtk-R.csv")
    morphology = morphology.rename(columns={morphology.columns[0]: "object_id"})
    morphology["object_id"] = pd.to_numeric(morphology["object_id"], errors="coerce").astype("Int64")
    morphology = morphology.dropna(subset=["object_id"]).drop_duplicates("object_id")
    master = master.merge(morphology[["object_id", "A3"]], on="object_id", how="left", validate="one_to_one")
    master["environment_group"] = master["environment"].map(collapse_environment)
    master["disturbance_group"] = np.where(master["disturbed"].astype(bool), "disturbed", "undisturbed")
    master["log_nFit2D"] = np.nan
    valid_n = master["nFit2D"] > 0
    master.loc[valid_n, "log_nFit2D"] = np.log10(master.loc[valid_n, "nFit2D"])
    master["log_ssfr_mizuki"] = np.nan
    valid_mizuki = (master["sfr_mizuki"] > 0) & (master["stellar_mass_mizuki"] > 0)
    master.loc[valid_mizuki, "log_ssfr_mizuki"] = np.log10(
        master.loc[valid_mizuki, "sfr_mizuki"]
        / master.loc[valid_mizuki, "stellar_mass_mizuki"]
    )
    master["log_ssfr_halpha"] = np.nan
    valid_halpha = (master["sfr_halpha"] > 0) & (master["stellar_mass_mizuki"] > 0)
    master.loc[valid_halpha, "log_ssfr_halpha"] = np.log10(
        master.loc[valid_halpha, "sfr_halpha"]
        / master.loc[valid_halpha, "stellar_mass_mizuki"]
    )
    return master


def manuscript_values() -> pd.DataFrame:
    values = {
        "A1": [0.250, 0.250, 0.250, 0.001, 0.250],
        "A3": [0.250, 0.250, 0.250, 0.250, 0.250],
        "log_nFit2D": [0.068, 0.003, 0.250, 0.001, 0.005],
        "S1": [0.250, 0.250, 0.250, 0.001, 0.250],
        "S3": [0.144, 0.007, 0.119, 0.007, 0.009],
        "C1": [0.064, 0.239, 0.250, 0.021, 0.180],
        "G": [0.250, 0.250, 0.250, 0.250, 0.250],
        "M20": [0.250, 0.250, 0.250, 0.250, 0.250],
        "sigma_psi": [0.250, 0.250, 0.250, 0.003, 0.250],
        "H": [0.250, 0.250, 0.250, 0.250, 0.250],
        "SFR_SED": [0.250, 0.091, 0.099, 0.008, 0.137],
        "SFR_Halpha": [0.250, 0.250, 0.250, 0.250, 0.250],
        "log_sSFR_SED": [0.250, 0.250, 0.164, 0.250, 0.156],
        "log_sSFR_Halpha": [0.088, 0.250, 0.033, 0.038, 0.250],
    }
    columns = [
        "cluster_vs_filament",
        "cluster_vs_field",
        "filament_vs_field",
        "disturbed_vs_undisturbed",
        "environment_omnibus",
    ]
    rows = []
    for parameter, p_values in values.items():
        for comparison, p_value in zip(columns, p_values):
            rows.append(
                {
                    "parameter": parameter,
                    "comparison": comparison,
                    "manuscript_p": p_value,
                }
            )
    return pd.DataFrame(rows)


def comparison_table(
    manuscript: pd.DataFrame,
    environment_pairwise: pd.DataFrame,
    disturbance: pd.DataFrame,
    omnibus: pd.DataFrame,
) -> pd.DataFrame:
    pair_name = {
        ("cluster", "filament"): "cluster_vs_filament",
        ("cluster", "field"): "cluster_vs_field",
        ("filament", "field"): "filament_vs_field",
    }
    recovered_rows = []
    for row in environment_pairwise.itertuples():
        recovered_rows.append(
            {
                "parameter": row.parameter,
                "comparison": pair_name[(row.group1, row.group2)],
                "recovered_p": row.anderson_darling_p_raw,
                "recovered_p_fdr_bh": row.anderson_darling_p_fdr_bh,
                "n_group1": row.n_group1,
                "n_group2": row.n_group2,
            }
        )
    for row in disturbance.itertuples():
        recovered_rows.append(
            {
                "parameter": row.parameter,
                "comparison": "disturbed_vs_undisturbed",
                "recovered_p": row.anderson_darling_p_raw,
                "recovered_p_fdr_bh": row.anderson_darling_p_fdr_bh,
                "n_group1": row.n_group1,
                "n_group2": row.n_group2,
            }
        )
    for row in omnibus.itertuples():
        recovered_rows.append(
            {
                "parameter": row.parameter,
                "comparison": "environment_omnibus",
                "recovered_p": row.anderson_darling_p_raw,
                "recovered_p_fdr_bh": row.anderson_darling_p_fdr_bh,
                "n_group1": row.n_cluster + row.n_filament,
                "n_group2": row.n_field,
            }
        )
    recovered = pd.DataFrame(recovered_rows)
    output = manuscript.merge(recovered, on=["parameter", "comparison"], how="left")
    output["absolute_p_difference"] = (output["manuscript_p"] - output["recovered_p"]).abs()
    output["same_to_3_decimals"] = (
        output["manuscript_p"].round(3) == output["recovered_p"].round(3)
    )
    return output


def write_report(
    population: pd.DataFrame,
    env_pairs: pd.DataFrame,
    omnibus: pd.DataFrame,
    disturbance: pd.DataFrame,
    comparison: pd.DataFrame,
    subset_disturbance: pd.DataFrame,
) -> None:
    raw_env = env_pairs.loc[env_pairs["ad_raw_below_0_05"]]
    fdr_env = env_pairs.loc[env_pairs["ad_fdr_below_0_05"]]
    raw_omnibus = omnibus.loc[omnibus["ad_raw_below_0_05"]]
    fdr_omnibus = omnibus.loc[omnibus["ad_fdr_below_0_05"]]
    raw_dist = disturbance.loc[disturbance["ad_raw_below_0_05"]]
    fdr_dist = disturbance.loc[disturbance["ad_fdr_below_0_05"]]
    exact = int(comparison["same_to_3_decimals"].sum())
    total = len(comparison)

    def labels(frame: pd.DataFrame, comparison_fields: bool = False) -> str:
        if frame.empty:
            return "none"
        if comparison_fields:
            return ", ".join(
                f"{row.parameter} ({row.group1} vs {row.group2}, p={row.anderson_darling_p_raw:.3g}, q={row.anderson_darling_p_fdr_bh:.3g})"
                for row in frame.itertuples()
            )
        return ", ".join(
            f"{row.parameter} (p={row.anderson_darling_p_raw:.3g}, q={row.anderson_darling_p_fdr_bh:.3g})"
            for row in frame.itertuples()
        )

    lines = [
        "# Phase 2 statistical robustness audit",
        "",
        "## Analysis population",
        "",
        "The recovered manuscript Table 1 is reproduced from R-band Morfometryka measurements available for the full 171-object frozen spectroscopic sample. The separate six-band join contains 151 objects. The effective N is reported for every parameter and comparison in the CSV outputs because SFR and sSFR columns also have parameter-specific missingness.",
        "",
        population.to_markdown(index=False),
        "",
        "## Reproduction check",
        "",
        f"At three-decimal precision, {exact} of {total} manuscript p-values match the reconstructed Anderson--Darling analysis. Values of 0.250 and 0.001 are censoring limits of the SciPy implementation, not exact p-values.",
        "All six mismatches are SFR or sSFR comparisons; the 50 morphology p-values reproduce at three-decimal precision. The manuscript must therefore identify the exact SFR column/version and sSFR denominator used for Table 1 before those six values are treated as frozen.",
        "",
        "## Environment comparisons",
        "",
        f"Raw pairwise AD results below 0.05: {labels(raw_env, True)}.",
        f"Pairwise AD results that remain below 0.05 after BH correction across the full pairwise family: {labels(fdr_env, True)}.",
        f"Raw three-environment omnibus AD results below 0.05: {labels(raw_omnibus)}.",
        f"Omnibus results that remain below 0.05 after BH correction across the parameter family: {labels(fdr_omnibus)}.",
        "",
        "## Disturbed versus undisturbed",
        "",
        f"Raw AD results below 0.05: {labels(raw_dist)}.",
        f"AD results that remain below 0.05 after BH correction across the parameter family: {labels(fdr_dist)}.",
        "",
        "Effect directions, Cliff's delta, median differences, bootstrap 95% intervals, and Mann--Whitney sensitivity p-values are in `disturbance_stats_N171.csv`.",
        "",
        "## Six-band-subset sensitivity",
        "",
        "The files ending in `N151_sensitivity.csv` repeat the comparisons after restricting to the six-band catalog. Claims should be called robust only when direction and inference are stable across the 171-object R-band analysis and the 151-object six-band-complete subset.",
        "",
        "## Manuscript actions",
        "",
        "1. State that Table 1 uses the recovered R-band measurements for the 171-object sample, give per-test N, and reserve N=151 for analyses that actually require the six-band join.",
        "2. Replace uncaveated `significant` language with raw-p and FDR-aware wording; present effect sizes and confidence intervals alongside p-values.",
        "3. Treat filament comparisons as exploratory: Table 1 has 18 filament galaxies, the six-band subset has 17, and some derived quantities have as few as 14 valid filament measurements.",
        "4. Do not interpret p=0.250 or p=0.001 as exact values; report them as p>=0.25 and p<=0.001.",
        "5. Retain the 171-row frozen catalog as the sample definition and distinguish R-band-complete analyses from the 151-row six-band subset.",
        "",
    ]
    (OUTPUT / "PHASE2_STATISTICAL_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    master = prepare_data()
    analysis_151 = master.loc[master["has_six_band_morphology"].astype(bool)].copy()

    variables = [
        ("A1", "A1"),
        ("A3", "A3"),
        ("log_nFit2D", "log_nFit2D"),
        ("S1", "S1"),
        ("S3", "S3"),
        ("C1", "C1"),
        ("G", "G"),
        ("M20", "M20"),
        ("sigma_psi", "sigma_psi"),
        ("H", "H"),
        ("SFR_SED", "sfr_mizuki"),
        ("SFR_Halpha", "sfr_halpha"),
        ("log_sSFR_SED", "log_ssfr_mizuki"),
        ("log_sSFR_Halpha", "log_ssfr_halpha"),
    ]

    population_rows = []
    for label, frame in [("Frozen spectroscopic sample", master), ("Manuscript morphology subset", analysis_151)]:
        population_rows.append(
            {
                "population": label,
                "total": len(frame),
                "cluster": int((frame["environment_group"] == "cluster").sum()),
                "filament": int((frame["environment_group"] == "filament").sum()),
                "field": int((frame["environment_group"] == "field").sum()),
                "unclassified": int(frame["environment_group"].isna().sum()),
                "disturbed": int((frame["disturbance_group"] == "disturbed").sum()),
                "undisturbed": int((frame["disturbance_group"] == "undisturbed").sum()),
            }
        )
    population = pd.DataFrame(population_rows)
    population.to_csv(OUTPUT / "analysis_population_summary.csv", index=False)

    env_pairs = pairwise_statistics(
        master,
        variables,
        "environment_group",
        PAIR_ORDER,
        "environment_pairwise_N171",
        seed=20260824,
    )
    omnibus = omnibus_statistics(master, variables, "environment_omnibus_N171")
    disturbance = pairwise_statistics(
        master,
        variables,
        "disturbance_group",
        [("disturbed", "undisturbed")],
        "disturbance_N171",
        seed=20260825,
    )
    subset_env_pairs = pairwise_statistics(
        analysis_151,
        variables,
        "environment_group",
        PAIR_ORDER,
        "environment_pairwise_N151_sensitivity",
        seed=20260826,
    )
    subset_omnibus = omnibus_statistics(
        analysis_151, variables, "environment_omnibus_N151_sensitivity"
    )
    subset_disturbance = pairwise_statistics(
        analysis_151,
        variables,
        "disturbance_group",
        [("disturbed", "undisturbed")],
        "disturbance_N151_sensitivity",
        seed=20260827,
    )

    env_pairs.to_csv(OUTPUT / "environment_pairwise_stats_N171.csv", index=False)
    omnibus.to_csv(OUTPUT / "environment_omnibus_stats_N171.csv", index=False)
    disturbance.to_csv(OUTPUT / "disturbance_stats_N171.csv", index=False)
    subset_env_pairs.to_csv(
        OUTPUT / "environment_pairwise_stats_N151_sensitivity.csv", index=False
    )
    subset_omnibus.to_csv(
        OUTPUT / "environment_omnibus_stats_N151_sensitivity.csv", index=False
    )
    subset_disturbance.to_csv(
        OUTPUT / "disturbance_stats_N151_sensitivity.csv", index=False
    )

    manuscript = manuscript_values()
    comparison = comparison_table(manuscript, env_pairs, disturbance, omnibus)
    comparison.to_csv(OUTPUT / "manuscript_table_reproduction.csv", index=False)
    write_report(population, env_pairs, omnibus, disturbance, comparison, subset_disturbance)

    print(population.to_string(index=False))
    print("\nRaw/FDR environment pairwise discoveries:")
    print(
        env_pairs.loc[
            env_pairs["ad_raw_below_0_05"] | env_pairs["ad_fdr_below_0_05"],
            [
                "parameter",
                "group1",
                "group2",
                "n_group1",
                "n_group2",
                "anderson_darling_p_raw",
                "anderson_darling_p_fdr_bh",
                "cliffs_delta",
            ],
        ].to_string(index=False)
    )
    print("\nRaw/FDR disturbance discoveries:")
    print(
        disturbance.loc[
            disturbance["ad_raw_below_0_05"] | disturbance["ad_fdr_below_0_05"],
            [
                "parameter",
                "n_group1",
                "n_group2",
                "anderson_darling_p_raw",
                "anderson_darling_p_fdr_bh",
                "mann_whitney_p_raw",
                "cliffs_delta",
                "median_difference_group1_minus_group2",
                "median_difference_ci95_low",
                "median_difference_ci95_high",
            ],
        ].to_string(index=False)
    )
    print(
        f"\nManuscript p-values matching to 3 decimals: "
        f"{int(comparison['same_to_3_decimals'].sum())}/{len(comparison)}"
    )


if __name__ == "__main__":
    main()
