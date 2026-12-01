"""Frozen inputs for one-permutation and uniform-map MCS b=32 controls.

Only the 75 MCS subjects' high-dose *control* maps are simulated. The
zero-dose and real-map arms are reused from the completed b=32 first-order
hybrid bank. UWS retains b=40, so its earlier matched map-control runs can
also be reused after an exact subject-level PCI equality check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.sma8s_full100.common import atomic_json, sha256_file, validate_dataset
from experiments.sma8s_receptor_topography import common as old

ROOT = Path(__file__).resolve().parents[2]
TRIALS = old.TRIALS
EXPECTED_MAP_SHA256 = "cd0c5b49f38b6ea629096a837218e4fcc2eb7412e2db73b139ce0a2d770e2d50"
MAP_IDS = ("original", "uniform", "permutation_000")
CONTROL_IDS = ("uniform", "permutation_000")
SOURCE_FILES = (
    "scripts/sweep_split_leak_tep_drive.py",
    "scripts/b_sweep_publication_run.py",
    "scripts/run_adex_impulse_response.py",
    "scripts/first_order_amplitude_trials.py",
    "src/tvbtoolkit/workflows/pharmacology.py",
    "src/tvbtoolkit/whole_brain/simulation.py",
    "src/tvbtoolkit/whole_brain/legacy_engine/src/Zerlaut_gK_gNa.py",
    "experiments/sma8s_receptor_topography/common.py",
    "experiments/sma8s_receptor_topography/simulate.py",
)


def protocol() -> dict:
    result = dict(old.PROTOCOL)
    result["version"] = "sma8s_el62_mcs_b32_perm1_uniform_v1"
    result["b_pa_by_cohort"] = {"mcs": 32.0}
    result["baseline_reuse"] = "reuse exact b=32 zero-dose hybrid PCI scores"
    result["real_map_reuse"] = "reuse exact b=32 high-dose hybrid PCI scores"
    result["scope"] = "MCS high-dose permuted and uniform maps only"
    return result


def manifest_for(dataset: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    index = validate_dataset(dataset)
    with np.load(dataset / "atlas.npz") as atlas:
        labels = atlas["labels"].astype(str)
    names, maps, map_rows = old.build_maps(labels, n_spin=0, n_permutation=1)
    if tuple(names) != MAP_IDS:
        raise ValueError("Unexpected receptor-map order")
    map_hash = hashlib.sha256(np.ascontiguousarray(maps).tobytes()).hexdigest()
    if map_hash != EXPECTED_MAP_SHA256:
        raise ValueError("Receptor controls do not reproduce the previous exact map draw")
    subjects = sorted(index["cohorts"]["mcs"]["subject_ids"])
    if len(subjects) != 75:
        raise ValueError("Expected 75 MCS subjects")
    cases = [dict(cohort="mcs", group="MCS", subject=subject, b_pa=32.0,
                  occupancy=old.HIGHEST_OCCUPANCY, map_id=map_id)
             for subject in subjects for map_id in CONTROL_IDS]
    result = dict(protocol=protocol(), scope="mcs_b32_controls_only",
                  subjects={"mcs": subjects}, cases=cases, map_rows=map_rows,
                  map_ids=names, n_spin=0, n_permutation=1,
                  map_seed=old.MAP_SEED, master_seed=old.MASTER_SEED,
                  map_matrix_sha256=map_hash,
                  dataset_index_sha256=sha256_file(dataset / "index.json"),
                  receptor_csv_sha256=sha256_file(ROOT / "data/receptors/hansen_receptors_aal90.csv"),
                  centres_sha256=sha256_file(ROOT / "data/connectivity/average_aal90/centres.txt"),
                  model_source_sha256={name: sha256_file(ROOT / name)
                                       for name in SOURCE_FILES})
    assert len(cases) == 150
    return result, labels, maps


def validate_bank(bank: Path, dataset: Path, manifest: dict) -> None:
    if manifest["protocol"] != protocol() or manifest["scope"] != "mcs_b32_controls_only":
        raise ValueError("This is not the frozen MCS b=32 control protocol")
    index = validate_dataset(dataset)
    if sorted(index["cohorts"]["mcs"]["subject_ids"]) != manifest["subjects"]["mcs"]:
        raise ValueError("MCS subject set changed")
    for key, path in (
        ("dataset_index_sha256", dataset / "index.json"),
        ("receptor_csv_sha256", ROOT / "data/receptors/hansen_receptors_aal90.csv"),
        ("centres_sha256", ROOT / "data/connectivity/average_aal90/centres.txt"),
    ):
        if sha256_file(path) != manifest[key]:
            raise ValueError(f"Frozen input changed: {key}")
    for relative, digest in manifest["model_source_sha256"].items():
        if sha256_file(ROOT / relative) != digest:
            raise ValueError(f"Model source changed after prepare: {relative}")
    with np.load(bank / "maps.npz") as saved:
        if tuple(saved["map_ids"].astype(str)) != MAP_IDS:
            raise ValueError("Map IDs changed")
        maps = saved["rho"]
        if maps.shape != (3, 90):
            raise ValueError("Expected three 90-region maps")
        with np.load(dataset / "atlas.npz") as atlas:
            np.testing.assert_array_equal(saved["labels"].astype(str),
                                          atlas["labels"].astype(str))
    actual = hashlib.sha256(np.ascontiguousarray(maps).tobytes()).hexdigest()
    if actual != EXPECTED_MAP_SHA256 or actual != manifest["map_matrix_sha256"]:
        raise ValueError("Receptor map differs from the earlier permutation")
    if len(manifest["cases"]) != 150 or any(case["b_pa"] != 32.0 or
            case["map_id"] not in CONTROL_IDS for case in manifest["cases"]):
        raise ValueError("Case list is not MCS b=32 controls only")
