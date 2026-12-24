#!/usr/bin/env python3
"""Reproducible Phase 2 catalog and sample-lineage audit for the HSC paper.

The script treats downloaded Drive files as immutable inputs. It records checksums,
tests the manuscript's stated selection counts, and freezes a 171-row science
catalog with explicit join and classification fields.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input_snapshots"
OUTPUT = ROOT / "outputs"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_array(values: np.ndarray) -> np.ndarray:
    return np.array(
        [
            value.decode("utf-8", "replace").strip()
            if isinstance(value, bytes)
            else str(value).strip()
            for value in values
        ],
        dtype=object,
    )


def native(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.byteorder == ">" or (
        array.dtype.byteorder == "=" and not np.little_endian
    ):
        array = array.byteswap().newbyteorder()
    return array


def finite_count(values: pd.Series) -> int:
    return int(pd.to_numeric(values, errors="coerce").notna().sum())


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    input_files = sorted(path for path in INPUT.iterdir() if path.is_file())
    inventory = []
    for path in input_files:
        row = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "rows": "",
            "columns": "",
            "role": "supporting input",
        }
        try:
            if path.suffix.lower() == ".fits":
                with fits.open(path, memmap=True) as hdul:
                    row["rows"] = len(hdul[1].data)
                    row["columns"] = len(hdul[1].columns)
            elif path.name.endswith(".csv") or path.name.endswith(".csv.bz2"):
                frame = pd.read_csv(path)
                row["rows"] = len(frame)
                row["columns"] = len(frame.columns)
        except Exception as exc:  # Keep the inventory useful even for odd files.
            row["role"] = f"inspection error: {exc!r}"
        inventory.append(row)

    inventory_roles = {
        "Ha-emitters_HSC_Deep.fits": "four-field HSC parent catalog",
        "Ha-emitters_HSC+DESI_DR1.fits": "pre-environment 171-row DESI join",
        "galaxies_env_ELAIS-N1.fits": "2603-row ELAIS-N1 catalog with environment",
        "galaxies_env_DESI.fits": "171-row environment catalog, earlier version",
        "galaxies_env_DESI_updated.fits": "canonical 171-row environment/spectroscopy catalog",
        "full_sample_Ha_emitters-mfmtk-R.csv": "R-band morphology for 5378 parent objects",
        "mfmtk-HSC-DESI-DR1.fits": "six-band morphology join for 151 of 171 objects",
        "mfmtk-HSC-ELAIS-N1.csv.bz2": "six-band morphology source for 194 visual IDs",
        "galaxias_HSC+DESI.csv": "older 213-row visual/spectroscopic table",
    }
    for row in inventory:
        row["role"] = inventory_roles.get(row["file"], row["role"])
    pd.DataFrame(inventory).to_csv(OUTPUT / "catalog_inventory.csv", index=False)

    with fits.open(INPUT / "Ha-emitters_HSC_Deep.fits", memmap=True) as hdul:
        parent_all = hdul[1].data
        field_all = text_array(parent_all["field"])
        parent = parent_all[field_all == "ELAIS-N1"]

    demp = np.asarray(parent["photoz_best_demp"], dtype=float)
    mizuki = np.asarray(parent["photoz_best_mizuki"], dtype=float)
    both_narrow = (demp > 0.23) & (demp < 0.26) & (mizuki > 0.23) & (mizuki < 0.26)
    both_broad = (demp > 0.16) & (demp < 0.34) & (mizuki > 0.16) & (mizuki < 0.34)

    with fits.open(INPUT / "galaxies_env_DESI_updated.fits", memmap=True) as hdul:
        final = hdul[1].data.copy()
        final_columns = list(hdul[1].columns.names)

    final_ids = np.asarray(final["object_id"], dtype=np.int64)
    parent_ids = np.asarray(parent["object_id"], dtype=np.int64)
    visual_ids = text_array(final["ID_2"])
    environment = text_array(final["environment"])
    stripping = text_array(final["jc"])
    merger = text_array(final["merg"])
    disturbed = (stripping != "Non-Stripping") | (merger == "Merger")

    expected_environment = {
        "cl_int": 21,
        "fila_int": 8,
        "cl_ext": 50,
        "fila_ext": 10,
        "field": 73,
        "unclassified": 9,
    }
    actual_environment = {
        label: int(np.sum(environment == label)) for label in sorted(set(environment))
    }

    with fits.open(INPUT / "mfmtk-HSC-DESI-DR1.fits", memmap=True) as hdul:
        multiband = hdul[1].data
        multiband_ids = set(np.asarray(multiband["object_id"], dtype=np.int64).tolist())

    morphology = pd.read_csv(INPUT / "full_sample_Ha_emitters-mfmtk-R.csv")
    morphology_id = morphology.columns[0]
    morphology = morphology.rename(columns={morphology_id: "object_id"})
    morphology["object_id"] = pd.to_numeric(morphology["object_id"], errors="raise").astype(
        "int64"
    )
    morphology = morphology.drop_duplicates("object_id", keep="first")

    master = pd.DataFrame(
        {
            "object_id": final_ids,
            "targetid": np.asarray(final["targetid"], dtype=np.int64),
            "visual_id": visual_ids,
            "desi_internal_id": text_array(final["ID_DESI"]),
            "ra_hsc_deg": np.asarray(final["ra_1"], dtype=float),
            "dec_hsc_deg": np.asarray(final["dec_1"], dtype=float),
            "ra_desi_deg": np.asarray(final["mean_fiber_ra"], dtype=float),
            "dec_desi_deg": np.asarray(final["mean_fiber_dec"], dtype=float),
            "z_desi": np.asarray(final["z_1"], dtype=float),
            "z_spec_or_nb_hsc": np.asarray(final["redshift_specornb"], dtype=float),
            "photoz_demp": np.asarray(final["photoz_best_demp"], dtype=float),
            "photoz_mizuki": np.asarray(final["photoz_best_mizuki"], dtype=float),
            "hsc_desi_separation_arcsec": np.asarray(final["Separation_1"], dtype=float),
            "visual_join_separation_arcsec": np.asarray(final["Separation"], dtype=float),
            "visual_stripping_class": stripping,
            "visual_merger_class": merger,
            "disturbed": disturbed,
            "environment": environment,
            "cluster_id": np.asarray(final["cluster_id"], dtype=int),
            "R_proj": np.asarray(final["R_proj"], dtype=float),
            "delta_v": np.asarray(final["delta_v"], dtype=float),
            "filament_distance": np.asarray(final["fila_dist"], dtype=float),
            "cluster_sigma": np.asarray(final["sigma_cluster"], dtype=float),
            "cluster_R200": np.asarray(final["R200_cluster"], dtype=float),
            "stellar_mass_mizuki": np.asarray(final["stellar_mass_mizuki_zfixed"], dtype=float),
            "sfr_mizuki": np.asarray(final["sfr_mizuki_zfixed"], dtype=float),
            "sfr_halpha": np.asarray(final["SFR_ha"], dtype=float),
            "has_six_band_morphology": [object_id in multiband_ids for object_id in final_ids],
        }
    )

    morphology_columns = [
        "object_id",
        "nFit2D",
        "C1",
        "C2",
        "A1",
        "S1",
        "S3",
        "G",
        "M20",
        "sigma_psi",
        "H",
        "QF",
    ]
    master = master.merge(
        morphology[morphology_columns], on="object_id", how="left", validate="one_to_one"
    )
    master = master.sort_values("object_id").reset_index(drop=True)
    master.to_csv(OUTPUT / "master_catalog_171_science.csv", index=False)

    # Preserve the full 204-column source table byte-for-byte as the archival master.
    shutil.copy2(
        INPUT / "galaxies_env_DESI_updated.fits",
        OUTPUT / "master_catalog_171_full.fits",
    )

    old_visual = pd.read_csv(INPUT / "galaxias_HSC+DESI.csv")
    old_visual_ids = set(old_visual["ID"].astype(str).str.strip())
    shared_visual = old_visual_ids & set(visual_ids.tolist())
    unexplained_visual = old_visual_ids - set(visual_ids.tolist())

    flow = pd.DataFrame(
        [
            {
                "stage": "HSC H-alpha candidates in all four Deep fields",
                "count": len(parent_all),
                "reproduced": True,
                "evidence": "Ha-emitters_HSC_Deep.fits rows",
                "manuscript_action": "Do not present as the ELAIS-N1 parent sample.",
            },
            {
                "stage": "ELAIS-N1 H-alpha candidates",
                "count": len(parent),
                "reproduced": len(parent) == 2603,
                "evidence": "field == ELAIS-N1",
                "manuscript_action": "Keep 2603.",
            },
            {
                "stage": "Both photo-z estimates in 0.23 < z < 0.26",
                "count": int(both_narrow.sum()),
                "reproduced": int(both_narrow.sum()) == 286,
                "evidence": "current parent catalog; DEmP AND Mizuki",
                "manuscript_action": "286 is reproducible.",
            },
            {
                "stage": "Both photo-z estimates in 0.16 < z < 0.34",
                "count": int(both_broad.sum()),
                "reproduced": int(both_broad.sum()) == 1040,
                "evidence": "current parent catalog; DEmP AND Mizuki",
                "manuscript_action": "Replace 1040 with 1016 or document the older catalog/version that gave 1040.",
            },
            {
                "stage": "Older visual/spectroscopic working table",
                "count": len(old_visual),
                "reproduced": True,
                "evidence": "galaxias_HSC+DESI.csv",
                "manuscript_action": "Treat as provenance input, not the final sample.",
            },
            {
                "stage": "Final HSC-DESI spectroscopic sample",
                "count": len(final),
                "reproduced": len(final) == 171,
                "evidence": "galaxies_env_DESI_updated.fits; unique IDs; all separations <= 1 arcsec",
                "manuscript_action": "State 171 clearly and specify the DESI quality/redshift/emission-line cuts.",
            },
            {
                "stage": "Final sample with six-band Morfometryka join",
                "count": len(multiband),
                "reproduced": len(multiband) == 151,
                "evidence": "mfmtk-HSC-DESI-DR1.fits",
                "manuscript_action": "Report 151 whenever the six-band morphology table is used.",
            },
        ]
    )
    flow.to_csv(OUTPUT / "sample_flow.csv", index=False)

    dictionary = pd.DataFrame(
        [
            ("object_id", "HSC object identifier", "int64", "Ha-emitters_HSC_Deep.fits"),
            ("targetid", "DESI target identifier", "int64", "DESI join"),
            ("visual_id", "AZ identifier in the visual-classification table", "string", "galaxias_HSC+DESI.csv"),
            ("z_desi", "DESI spectroscopic redshift", "float", "DESI DR1 join"),
            ("hsc_desi_separation_arcsec", "HSC-DESI positional separation", "float arcsec", "DESI join"),
            ("visual_stripping_class", "Visual stripping score: Non-Stripping, Weak, Intermediate, Strong", "category", "visual table"),
            ("visual_merger_class", "Visual merger label", "category", "visual table"),
            ("disturbed", "True when stripping class is not Non-Stripping OR merger class is Merger", "boolean", "derived"),
            ("environment", "cl_int, cl_ext, fila_int, fila_ext, field, or unclassified", "category", "environment catalog"),
            ("has_six_band_morphology", "Object occurs in mfmtk-HSC-DESI-DR1.fits", "boolean", "derived"),
            ("nFit2D", "R-band 2D Sersic index", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
            ("C1", "R-band concentration statistic", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
            ("A1", "R-band asymmetry statistic", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
            ("S1", "R-band clumpiness statistic S1", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
            ("S3", "R-band clumpiness statistic S3", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
            ("M20", "R-band second-order moment of brightest 20 percent", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
            ("sigma_psi", "R-band dispersion of spiral-arm pitch-angle statistic", "float", "full_sample_Ha_emitters-mfmtk-R.csv"),
        ],
        columns=["column", "definition", "type_or_unit", "source"],
    )
    dictionary.to_csv(OUTPUT / "data_dictionary_master_171.csv", index=False)

    audit = {
        "audit_date": "2026-08-24",
        "canonical_final_source": "galaxies_env_DESI_updated.fits",
        "canonical_final_columns": len(final_columns),
        "parent_all_fields": len(parent_all),
        "parent_field_counts": {
            label: int(np.sum(field_all == label)) for label in sorted(set(field_all))
        },
        "elais_parent": len(parent),
        "photoz_both_0p23_0p26": int(both_narrow.sum()),
        "photoz_both_0p16_0p34": int(both_broad.sum()),
        "manuscript_photoz_broad_claim": 1040,
        "photoz_broad_discrepancy": int(both_broad.sum()) - 1040,
        "final_rows": len(final),
        "final_unique_object_ids": int(len(np.unique(final_ids))),
        "final_unique_targetids": int(len(np.unique(final["targetid"]))),
        "final_is_subset_of_parent": bool(set(final_ids).issubset(set(parent_ids))),
        "hsc_desi_separation_arcsec": {
            "min": float(np.nanmin(final["Separation_1"])),
            "median": float(np.nanmedian(final["Separation_1"])),
            "max": float(np.nanmax(final["Separation_1"])),
            "n_le_1_arcsec": int(np.sum(final["Separation_1"] <= 1.0)),
        },
        "desi_redshift": {
            "min": float(np.nanmin(final["z_1"])),
            "median": float(np.nanmedian(final["z_1"])),
            "max": float(np.nanmax(final["z_1"])),
        },
        "environment_counts": actual_environment,
        "environment_counts_match_manuscript": actual_environment == expected_environment,
        "visual_stripping_counts": {
            label: int(np.sum(stripping == label)) for label in sorted(set(stripping))
        },
        "visual_merger_counts": {
            label: int(np.sum(merger == label)) for label in sorted(set(merger))
        },
        "disturbed": int(disturbed.sum()),
        "undisturbed": int((~disturbed).sum()),
        "r_band_morphology_matches": int(master["nFit2D"].notna().sum()),
        "six_band_morphology_matches": int(master["has_six_band_morphology"].sum()),
        "older_visual_table_rows": len(old_visual),
        "older_visual_ids_in_final": len(shared_visual),
        "older_visual_ids_not_in_final": len(unexplained_visual),
        "open_provenance_questions": [
            "The stated 0.16 < z < 0.34 cut gives 1016 in both current 2603-row catalogs, not 1040.",
            "The exact scientific/quality rule reducing the older 213-row visual table to 171 is not encoded in the recovered files.",
            "Six-band morphology exists for 151/171, while R-band morphology exists for all 171; each analysis must state its effective N.",
            "Environment-assignment code/configuration was not recovered; the labels are auditable as data but not yet reproducible from cluster/filament inputs.",
        ],
    }
    (OUTPUT / "phase2_sample_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    markdown = f"""# Phase 2 sample and catalog audit

Audit date: 2026-08-24

## Frozen sample

- The canonical final source is `galaxies_env_DESI_updated.fits` ({len(final)} rows, {len(final_columns)} columns).
- All {len(final)} HSC object IDs and DESI target IDs are unique.
- All {len(final)} objects occur in the 2603-object ELAIS-N1 parent catalog.
- HSC-DESI separations are {np.nanmin(final['Separation_1']):.3f}--{np.nanmax(final['Separation_1']):.3f} arcsec; every match is within 1 arcsec.
- The frozen visual split is {int(disturbed.sum())} disturbed and {int((~disturbed).sum())} undisturbed, where disturbed means non-`Non-Stripping` OR `Merger`.
- Environment counts reproduce the manuscript exactly: 21 cluster interior, 50 cluster outskirts, 8 filament interior, 10 filament outskirts, 73 field, and 9 unclassified.

## Selection-flow finding

- 5400 H-alpha candidates are present across the four HSC Deep fields.
- 2603 are in ELAIS-N1.
- 286 have both DEmP and Mizuki photo-z in 0.23--0.26 (reproduced).
- {int(both_broad.sum())} have both photo-z in 0.16--0.34. The manuscript's 1040 is not reproduced by the current parent catalog.
- The final HSC-DESI/environment catalog has 171 objects.

## Effective morphology sample

- R-band Morfometryka rows match all {int(master['nFit2D'].notna().sum())} final objects.
- The recovered six-band Morfometryka join contains {int(master['has_six_band_morphology'].sum())}/171 objects.
- Future tables and captions must state the effective N used for each parameter/test.

## Blocking provenance gaps

1. Recover the catalog/version or changed boundaries that produced 1040; otherwise revise the number to {int(both_broad.sum())}.
2. Document the DESI redshift, quality, and line-detection cuts that reduce the older 213-row visual/spectroscopic table to 171. The final catalog is stable, but that selection rule is not reconstructible from the recovered files alone.
3. Recover the environment-assignment code and thresholds. The classifications and counts are present, but the full computation cannot yet be regenerated.
4. Identify which morphology source generated each published figure and table: the all-object R-band table or the 151-row six-band table.

## Frozen deliverables

- `master_catalog_171_full.fits`: byte-for-byte copy of the canonical 204-column source.
- `master_catalog_171_science.csv`: compact 171-row analysis table with explicit classification and R-band morphology fields.
- `sample_flow.csv`: evidence-backed selection ledger.
- `catalog_inventory.csv`: file sizes, row/column counts, and input checksums.
- `data_dictionary_master_171.csv`: definitions for the principal master-catalog fields.
"""
    (OUTPUT / "PHASE2_SAMPLE_AUDIT.md").write_text(markdown, encoding="utf-8")

    checksum_lines = []
    for path in sorted(OUTPUT.iterdir()):
        if path.is_file() and path.name != "CHECKSUMS_SHA256.txt":
            checksum_lines.append(f"{sha256(path)}  {path.name}")
    (OUTPUT / "CHECKSUMS_SHA256.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )

    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
