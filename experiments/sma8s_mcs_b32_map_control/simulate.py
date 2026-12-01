"""Prepare and run the 150 MCS b=32 high-dose map-control cases.

One Slurm array task handles 100 trials for one subject and one control map.
The proven first-order/topography simulator is reused without changing its
source. Its module-level protocol is set inside each worker process so only
the adaptation value (35 -> 32 pA) and bank identity change.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np

from experiments.sma8s_mcs_b32_map_control.contract import (
    TRIALS, atomic_json, manifest_for, sha256_file, validate_bank,
)


def run_trial(payload: tuple) -> dict:
    from experiments.sma8s_receptor_topography import simulate as engine
    bank, dataset, manifest, case, trial = payload
    engine.PROTOCOL = manifest["protocol"]
    return engine.run_trial((bank, dataset, manifest, case, trial))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "case", "status"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--case-index", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-trials", type=int, default=TRIALS)
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.max_trials <= TRIALS:
        parser.error("workers must be positive and max-trials must be 1..100")
    manifest_path = args.bank / "manifest.json"
    if args.command == "prepare":
        manifest, labels, maps = manifest_for(args.dataset_root)
        manifest["workflow_sha256"] = sha256_file(Path(__file__))
        manifest["contract_sha256"] = sha256_file(Path(__file__).with_name("contract.py"))
        args.bank.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Existing bank has different inputs or code")
            validate_bank(args.bank, args.dataset_root, manifest)
        else:
            temporary = args.bank / "maps.tmp.npz"
            np.savez_compressed(temporary, map_ids=np.asarray(manifest["map_ids"]),
                                labels=labels, rho=maps)
            temporary.replace(args.bank / "maps.npz")
            atomic_json(manifest_path, manifest)
        print("MCS b=32: 75 subjects x 2 maps x 100 trials = 15,000 simulations; "
              "array=0-149", flush=True)
        return
    manifest = json.loads(manifest_path.read_text())
    validate_bank(args.bank, args.dataset_root, manifest)
    if (sha256_file(Path(__file__)) != manifest["workflow_sha256"] or
            sha256_file(Path(__file__).with_name("contract.py")) != manifest["contract_sha256"]):
        raise ValueError("Workflow changed since prepare")
    cases = manifest["cases"]
    if args.command == "status":
        complete = sum((args.bank / "case_complete" / f"case_{i:05d}.json").is_file()
                       for i in range(len(cases)))
        print(f"{complete}/{len(cases)} control cases complete")
        return
    if args.case_index is None or not 0 <= args.case_index < len(cases):
        parser.error("case requires --case-index in 0..149")
    case = cases[args.case_index]
    payloads = [(str(args.bank), str(args.dataset_root), manifest, case, trial)
                for trial in range(args.max_trials)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_trial, payload) for payload in payloads]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 10 == 0 or done == len(payloads):
                print(f"case {args.case_index}: {done}/{len(payloads)} trials", flush=True)
    if args.max_trials == TRIALS:
        atomic_json(args.bank / "case_complete" / f"case_{args.case_index:05d}.json",
                    dict(case_index=args.case_index, case=case, n_trials=TRIALS))


if __name__ == "__main__":
    main()
