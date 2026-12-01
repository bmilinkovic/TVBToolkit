"""Score MCS b=32 map controls and plot the matched MCS/UWS comparison.

The zero-dose and real-map MCS scores are read from the completed b=32 hybrid
bank. UWS b=40 controls are reused from the earlier map-control analysis only
after their baseline and real-map scores match that bank *exactly* for every
subject. The one-permutation comparison is a paired map control, not a spatial
null distribution over possible permutations.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tvbtoolkit-mpl-cache")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.sma8s_full100.common import atomic_json, sha256_file
from experiments.sma8s_receptor_topography.analyze import _score_case, _stream_tables
from experiments.sma8s_mcs_b32_map_control.contract import (
    TRIALS, CONTROL_IDS, EXPECTED_MAP_SHA256, MAP_IDS as BANK_MAP_IDS, protocol,
)

GROUPS = ("MCS", "UWS")
MAP_IDS = ("original", "permutation_000", "uniform")
COLORS = {"MCS": "#A53A28", "UWS": "#751D2D"}


def paired_scores(controls: pd.DataFrame, reference: pd.DataFrame,
                  old_controls: pd.DataFrame) -> pd.DataFrame:
    if (len(controls) != 150 or set(controls.group) != {"MCS"} or
            set(controls.b_pa) != {32.0} or
            controls.groupby("map_id").size().to_dict() !=
            {"permutation_000": 75, "uniform": 75}):
        raise ValueError("Incomplete MCS b=32 control scores")
    if len(reference) != 716 or set(reference.method) != {"hybrid"}:
        raise ValueError("Reference must be the 716-case hybrid bank")
    expected_b = {"CNT": 5.0, "EMCS": 15.0, "MCS": 32.0, "UWS": 40.0}
    if {g: set(x.b_pa) for g, x in reference.groupby("group")} != {
            g: {value} for g, value in expected_b.items()}:
        raise ValueError("Reference adaptation values do not match the manuscript bank")
    if len(old_controls) != 504 or set(old_controls.group) != set(GROUPS):
        raise ValueError("Expected the completed 504-case earlier map-control bank")
    if set(old_controls.loc[old_controls.group.eq("UWS"), "b_pa"]) != {40.0}:
        raise ValueError("Earlier UWS controls must use b=40 pA")
    rows = []
    for group in GROUPS:
        base = reference.loc[(reference.group.eq(group)) &
                             (reference.occupancy.isin((0.0, 0.766)))].pivot(
            index="subject", columns="occupancy", values="mean_pci_lz")
        source = controls if group == "MCS" else old_controls.loc[old_controls.group.eq("UWS")]
        control = source.loc[source.map_id.isin(CONTROL_IDS)].pivot(
            index="subject", columns="map_id", values="mean_pci_lz")
        if len(base) != (75 if group == "MCS" else 51) or not base.index.equals(control.index):
            raise ValueError(f"Unmatched {group} subjects")
        if base.isna().any().any() or control.isna().any().any():
            raise ValueError(f"Missing {group} PCI values")
        if group == "UWS":
            previous = source.loc[source.map_id.isin(("baseline", "original"))].pivot(
                index="subject", columns="map_id", values="mean_pci_lz")
            if not previous.index.equals(base.index) or not np.array_equal(
                    previous.baseline.to_numpy(), base[0.0].to_numpy()) or not np.array_equal(
                    previous.original.to_numpy(), base[0.766].to_numpy()):
                raise ValueError("Earlier UWS baseline/real scores differ from b=32 reference")
        for subject in base.index:
            baseline = float(base.loc[subject, 0.0])
            row = dict(group=group, subject=subject, b_pa=32.0 if group == "MCS" else 40.0,
                       baseline=baseline, original=float(base.loc[subject, .766]),
                       permutation_000=float(control.loc[subject, "permutation_000"]),
                       uniform=float(control.loc[subject, "uniform"]))
            for map_id in MAP_IDS:
                row[f"delta_{map_id}"] = row[map_id] - baseline
            rows.append(row)
    return pd.DataFrame(rows)


def validate_trial_alignment(scored_trials: Path, reference_trials: Path) -> None:
    """Require every control trial to reuse its real-map trial seed and onset."""
    actual = pd.read_csv(scored_trials, usecols=["group", "subject", "trial",
                                                 "seed", "onset_ms"])
    reference = pd.read_csv(reference_trials, usecols=["group", "subject",
                                                       "occupancy", "trial", "seed",
                                                       "onset_ms"])
    reference = reference.loc[(reference.group.eq("MCS")) &
                              (reference.occupancy.eq(.766))].drop(columns="occupancy")
    if len(actual) != 15_000 or len(reference) != 7_500 or reference.duplicated(
            ["subject", "trial"]).any():
        raise ValueError("Control or reference trial table has the wrong size")
    paired = actual.merge(reference, on=["group", "subject", "trial"],
                          suffixes=("_control", "_real"), validate="many_to_one")
    if len(paired) != 15_000 or not np.array_equal(
            paired.seed_control.to_numpy(), paired.seed_real.to_numpy()) or not np.array_equal(
            paired.onset_ms_control.to_numpy(), paired.onset_ms_real.to_numpy()):
        raise ValueError("Control trials are not seed/onset-matched to the real-map bank")


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    draws = values[rng.integers(len(values), size=(10_000, len(values)))].mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, (.025, .975)))


def statistics(paired: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(20261130)
    rows, tests = [], {}
    for group in GROUPS:
        people = paired.loc[paired.group.eq(group)]
        for map_id in MAP_IDS:
            values = people[f"delta_{map_id}"].to_numpy(float)
            low, high = bootstrap_ci(values, rng)
            rows.append(dict(group=group, map_id=map_id, n_subjects=len(values),
                             mean_delta_pci=float(values.mean()),
                             median_delta_pci=float(np.median(values)),
                             ci_low=low, ci_high=high,
                             strong_responders=int(np.sum(values > .10))))
        for control in CONTROL_IDS:
            difference = (people.delta_original - people[f"delta_{control}"]).to_numpy(float)
            low, high = bootstrap_ci(difference, rng)
            # Two-sided paired subject-level sign-flip. This is not a test over
            # the space of possible receptor-map permutations.
            random = np.random.default_rng(20261201 + len(tests))
            extreme, draws, batch = 0, 1_000_000, 10_000
            observed = abs(float(difference.mean()))
            for _ in range(draws // batch):
                signs = 2 * random.integers(0, 2, size=(batch, len(difference)),
                                             dtype=np.int8) - 1
                extreme += int(np.count_nonzero(
                    np.abs((signs * difference).mean(axis=1)) >= observed - 1e-15))
            p = (extreme + 1) / (draws + 1)
            tests[f"{group}_real_vs_{control}"] = dict(
                group=group, control=control, n_subjects=len(difference),
                mean_real_minus_control_delta_pci=float(difference.mean()),
                ci95_subject_bootstrap=[low, high],
                p_two_sided_paired_sign_flip=p, n_sign_flips=draws,
                n_extreme_sign_flips=extreme)
    ordered = sorted(tests, key=lambda key: tests[key]["p_two_sided_paired_sign_flip"])
    running = 0.0
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered)-rank) *
                                   tests[key]["p_two_sided_paired_sign_flip"]))
        tests[key]["p_holm_four_tests"] = running
    return pd.DataFrame(rows), dict(
        scope="One fixed permuted map and one uniform map; paired subject-level tests, not a spatial-map null distribution",
        tests="Two-sided subject-level sign flip; Holm correction over four comparisons",
        comparisons=tests)


def figure(paired: pd.DataFrame, grouped: pd.DataFrame, tests: dict,
           output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "axes.labelsize": 15, "xtick.labelsize": 13,
                         "ytick.labelsize": 13, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.3), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.23, wspace=.20)
    rng = np.random.default_rng(20261130)
    maximum = float(paired[[f"delta_{name}" for name in MAP_IDS]].to_numpy().max())
    bracket_1 = max(.35, maximum + .026)
    bracket_2 = bracket_1 + .035
    for ax, group, letter in zip(axes, GROUPS, ("A", "B"), strict=True):
        people = paired.loc[paired.group.eq(group)]
        color = COLORS[group]
        for position, map_id in enumerate(MAP_IDS, 1):
            values = people[f"delta_{map_id}"].to_numpy(float)
            parts = ax.violinplot(values, positions=[position], widths=.66,
                                  showmeans=False, showmedians=False,
                                  showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(color if position == 1 else "#d4b9a9")
                body.set_edgecolor("none")
                body.set_alpha(.37 if position == 1 else .30)
            ax.scatter(position + rng.uniform(-.16, .16, len(values)), values,
                       s=15, color=color if position == 1 else "#73635d",
                       alpha=.48, edgecolors="none", zorder=2)
            stats = grouped.loc[(grouped.group.eq(group)) &
                                (grouped.map_id.eq(map_id))].iloc[0]
            mean = float(stats.mean_delta_pci)
            ax.errorbar(position, mean,
                        yerr=[[mean-stats.ci_low], [stats.ci_high-mean]],
                        fmt="o", color="#302239", ms=5.5, capsize=3,
                        elinewidth=1.6, zorder=5)
        for position, control, y in ((2, "permutation_000", bracket_1),
                                     (3, "uniform", bracket_2)):
            p = tests["comparisons"][f"{group}_real_vs_{control}"]["p_holm_four_tests"]
            label = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
            ax.plot([1, 1, position, position], [y-.006, y, y, y-.006],
                    color=color, lw=1.2)
            ax.text((1+position)/2, y+.004, label, ha="center", va="bottom",
                    fontsize=14, fontweight="bold", color=color)
        ax.axhline(0, color="#827985", lw=1.1, ls=(0, (4, 3)))
        ax.set(xticks=[1, 2, 3], xticklabels=["Real", "Permuted", "Uniform"],
               xlim=(.45, 3.55), ylim=(-.045, bracket_2+.045))
        ax.text(-.12, 1.07, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=21, fontweight="bold")
        ax.set_title(f"{group} (n={len(people)})", fontsize=17.5,
                     fontweight="bold", pad=16)
        ax.grid(False)
        ax.set_box_aspect(1)
    axes[0].set_ylabel("Mean ΔPCI from zero occupancy", fontsize=15)
    fig.suptitle(r"Receptor-map sensitivity ($b_{\mathrm{MCS}}=32$ pA; $b_{\mathrm{UWS}}=40$ pA)",
                 fontsize=16, y=.96)
    fig.supxlabel("5-HT$_{2A}$ receptor map", x=.54, y=.10, fontsize=15)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "receptor_map_controls_b32.pdf", bbox_inches="tight",
                transparent=True)
    fig.savefig(figures / "receptor_map_controls_b32.png", bbox_inches="tight",
                transparent=True, dpi=220)
    plt.close(fig)


def verify_and_delete_recordings(bank: Path, output: Path, cases: list[dict],
                                 bank_hash: str) -> None:
    if len(pd.read_csv(output / "subject_summary.csv")) != len(cases):
        raise ValueError("Subject scores incomplete; recordings retained")
    if len(pd.read_csv(output / "trial_scores.csv")) != len(cases)*TRIALS:
        raise ValueError("Trial scores incomplete; recordings retained")
    if not (output / "completion.json").is_file() or json.loads(
            (output / "completion.json").read_text())["bank_manifest_sha256"] != bank_hash:
        raise ValueError("Analysis completion mismatch; recordings retained")
    required = ("paired_subject_scores.csv", "group_summary.csv",
                "paired_map_tests.json", "figures/receptor_map_controls_b32.pdf",
                "transfer_bundle.tar.gz")
    if any(not (output / name).is_file() for name in required):
        raise ValueError("Missing final result; recordings retained")
    for index, case in enumerate(cases):
        path = output / "cases" / f"case_{index:05d}.json"
        mask_path = output / "masks" / f"case_{index:05d}.npz"
        if not path.is_file() or not mask_path.is_file():
            raise ValueError(f"Missing PCI case {index}; recordings retained")
        scored = json.loads(path.read_text())
        if scored["case"] != case or len(scored["trials"]) != TRIALS:
            raise ValueError(f"Incomplete PCI case {index}; recordings retained")
        with np.load(mask_path) as mask:
            if mask["binary"].shape != (TRIALS, 90, 300):
                raise ValueError(f"Incomplete PCI mask {index}; recordings retained")
    recordings = bank / "recordings"
    if recordings.is_symlink() or recordings.resolve().parent != bank.resolve():
        raise ValueError("Unsafe recordings path; nothing deleted")
    if recordings.is_dir():
        shutil.rmtree(recordings)
        atomic_json(bank / "recordings_deleted_after_pci.json",
                    dict(bank_manifest_sha256=bank_hash, cases=len(cases),
                         trials=len(cases)*TRIALS,
                         deleted_path=str(recordings.resolve())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path, required=True,
                        help="716-row b=32 combined hybrid subject_summary.csv")
    parser.add_argument("--reference-trials", type=Path, required=True,
                        help="71,600-row b=32 combined hybrid trial_scores.csv")
    parser.add_argument("--uws-control-summary", type=Path, required=True,
                        help="Earlier 504-row b=35/40 map-control subject_summary.csv")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--delete-recordings-after-analysis", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    manifest_path = args.bank / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("protocol") != protocol() or
            manifest.get("map_matrix_sha256") != EXPECTED_MAP_SHA256 or
            tuple(manifest.get("map_ids", ())) != BANK_MAP_IDS):
        raise ValueError("Wrong simulation protocol or receptor-map draw")
    with np.load(args.bank / "maps.npz") as saved:
        map_hash = hashlib.sha256(np.ascontiguousarray(saved["rho"]).tobytes()).hexdigest()
    if map_hash != EXPECTED_MAP_SHA256:
        raise ValueError("Saved receptor map differs from the frozen permutation")
    cases = manifest["cases"]
    missing = [index for index in range(len(cases)) if not
               (args.bank / "case_complete" / f"case_{index:05d}.json").is_file()]
    if missing:
        raise ValueError(f"Simulation bank incomplete: {len(missing)} cases")
    args.output.mkdir(parents=True, exist_ok=True)
    bank_hash = sha256_file(manifest_path)
    methods = dict(method="hybrid", bank_manifest_sha256=bank_hash,
                   reference_summary_sha256=sha256_file(args.reference_summary),
                   reference_trials_sha256=sha256_file(args.reference_trials),
                   uws_control_summary_sha256=sha256_file(args.uws_control_summary),
                   algorithm_sha256=sha256_file(Path(__file__)),
                   hybrid_algorithm_sha256=sha256_file(ROOT / "experiments/sma8s_full100/analyze.py"),
                   n_trials_per_case=TRIALS, bootstrap_draws=500,
                   nominal_alpha=.01, pre_ms=[-300, 0], post_ms=[0, 300],
                   no_high_rate_exclusion=True)
    method_path = args.output / "methods.json"
    if method_path.exists() and json.loads(method_path.read_text()) != methods:
        raise ValueError("Existing PCI output belongs to a different bank or code")
    atomic_json(method_path, methods)
    payloads = [(str(args.bank), str(args.output), index, case)
                for index, case in enumerate(cases)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_score_case, item) for item in payloads]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 25 == 0 or done == len(cases):
                print(f"Hybrid PCI: {done}/{len(cases)} control cases", flush=True)
    controls = _stream_tables(args.output, cases)
    validate_trial_alignment(args.output / "trial_scores.csv", args.reference_trials)
    reference = pd.read_csv(args.reference_summary)
    uws = pd.read_csv(args.uws_control_summary)
    paired = paired_scores(controls, reference, uws)
    paired.to_csv(args.output / "paired_subject_scores.csv", index=False)
    grouped, tests = statistics(paired)
    grouped.to_csv(args.output / "group_summary.csv", index=False)
    atomic_json(args.output / "paired_map_tests.json", tests)
    figure(paired, grouped, tests, args.output)
    atomic_json(args.output / "completion.json",
                dict(method="hybrid", cases=len(cases), trials=len(cases)*TRIALS,
                     mcs_subjects=75, uws_subjects=51,
                     bank_manifest_sha256=bank_hash,
                     reference_summary_sha256=methods["reference_summary_sha256"],
                     uws_control_summary_sha256=methods["uws_control_summary_sha256"]))
    bundle = args.output / "transfer_bundle.tar.gz"
    names = ("figures/receptor_map_controls_b32.pdf", "paired_subject_scores.csv",
             "group_summary.csv", "paired_map_tests.json", "completion.json")
    with tarfile.open(bundle, "w:gz") as archive:
        for name in names:
            archive.add(args.output / name, arcname=name)
    with tarfile.open(bundle, "r:gz") as archive:
        if sorted(archive.getnames()) != sorted(names):
            raise ValueError("Transfer bundle incomplete")
    if args.delete_recordings_after_analysis:
        verify_and_delete_recordings(args.bank, args.output, cases, bank_hash)
        print("Verified downstream products; removed this bank's raw recordings", flush=True)
    print(f"Figure: {args.output / names[0]}")
    print(f"Transfer bundle: {bundle}")


if __name__ == "__main__":
    main()
