# MCS b=32 receptor-map control

This separate first-order bank runs **75 MCS subjects x two high-dose map
controls x 100 trials = 15,000 new simulations**. The controls are one fixed
permutation and the uniform mean-density map. It uses the *same* permutation
draw as the earlier b=35/40 run, verified by the map-matrix SHA-256 at prepare.
It does not resimulate zero dose or the real receptor map. The hybrid PCI
analysis reuses those MCS scores from the completed b=32 bank, and reuses the
earlier UWS b=40 controls after verifying exact subject-level baseline and
real-map agreement. One permutation is a paired control, not a spatial-null
distribution over many possible maps.

Run from `/home/bmilinkovic/TVBToolkit` after `git pull` in the `tvbtoolkit`
Conda environment. Keep these exports in the same login shell for prepare and
submission (Slurm inherits them):

```bash
cd /home/bmilinkovic/TVBToolkit
export TVB_REPO=/home/bmilinkovic/TVBToolkit
export TVB_DATASET_ROOT=$TVB_REPO/data/doc_data/converted_structural_invnodevol_control_max
export SMA8S_MCS_B32_MAP_BANK=$TVB_REPO/results/sma8s_el62_mcs_b32_map_controls_v1
export SMA8S_MCS_B32_MAP_PCI=$TVB_REPO/results/sma8s_el62_mcs_b32_map_controls_hybrid_v1
export SMA8S_MCS_B32_COMBINED=$TVB_REPO/results/sma8s_el62_full100_mcs_b32_combined_hybrid_v1
export SMA8S_OLD_MAP_PCI=$TVB_REPO/results/sma8s_el62_b35_u40_receptor_perm1_hybrid_v1

/home/bmilinkovic/.conda/envs/tvbtoolkit/bin/python \
  experiments/sma8s_mcs_b32_map_control/simulate.py prepare \
  --dataset-root "$TVB_DATASET_ROOT" --bank "$SMA8S_MCS_B32_MAP_BANK"

SIM_JOB=$(sbatch --parsable hpc/submit_sma8s_mcs_b32_map_control_sim.sh)
echo "Simulation array: $SIM_JOB"
PCI_JOB=$(sbatch --parsable --dependency=afterok:"$SIM_JOB" \
  hpc/submit_sma8s_mcs_b32_map_control_pci.sh)
echo "Dependent PCI job: $PCI_JOB"
```

The PCI job waits until the **entire** simulation array succeeds. If any array
element fails, it will not run; fix/requeue only that case, then submit the PCI
job without a dependency after `status` reports 150/150.

```bash
/home/bmilinkovic/.conda/envs/tvbtoolkit/bin/python \
  experiments/sma8s_mcs_b32_map_control/simulate.py status \
  --dataset-root "$TVB_DATASET_ROOT" --bank "$SMA8S_MCS_B32_MAP_BANK"
sacct -j "$SIM_JOB,$PCI_JOB" --format=JobID,State,ExitCode,Elapsed
cat "$SMA8S_MCS_B32_MAP_PCI/completion.json"
```

The PCI step also verifies all 15,000 control trials have the same random seed
and stimulation onset as the corresponding b=32 real-map trial. The cluster
produces:

- `figures/receptor_map_controls_b32.pdf`: night-sky MCS/UWS real, permuted and
  uniform subject distributions, with 95% bootstrap intervals and Holm-corrected
  paired-test annotations;
- `paired_subject_scores.csv`: all 126 subjects' baseline, high-dose PCI, and
  three baseline-referenced changes;
- `group_summary.csv`, `paired_map_tests.json`, `completion.json`;
- `transfer_bundle.tar.gz`: only the PDF and those compact result files.

The full trial scores, masks and case outputs remain in the analysis directory.
Raw simulation recordings remain by default. To remove **only this new bank's**
recordings after all PCI products are verified, set
`export SMA8S_MCS_B32_MAP_DELETE_RECORDINGS=1` before submitting the PCI job.

Copy `transfer_bundle.tar.gz` through the established HPC -> institutional
machine -> laptop route; no raw recordings or masks are needed to redraw the
receptor-control figure. The cluster PDF itself can be used directly.
