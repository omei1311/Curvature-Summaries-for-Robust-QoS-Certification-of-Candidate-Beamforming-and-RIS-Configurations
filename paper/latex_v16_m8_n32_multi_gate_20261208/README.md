# Curvature Summaries for Robust QoS Certification

V16 builds on the V15 manuscript and reuses the frozen experiment records.
The base model has two cells, eight antennas per station, two served users
per cell, a shared 32-element two-bit RIS, and 12 fixed candidates per pool.
The primary linear SINR target is 1 (0 dB), and the secondary target is 0.5.
The base-network deadline and equal-workload comparisons use relative radius
0.30. The enlarged codebooks report the gates (1, 0.30) and (2, 0.20).

## Build

Run the paired build from this folder. Keep both output PDFs together for
cross-document hyperlinks.

    ./scripts/build.ps1

PowerShell accepts a Tectonic path through `-TectonicPath`. The source tree
also includes the Bash entry point `scripts/build.sh`. With Tectonic or
latexmk available, run `bash scripts/build.sh` from this folder. Both entry
points alternate `main.tex` and `supplement.tex` to resolve external
references and write the final paired PDFs beside their TeX sources.

## Data and provenance

- QoS_Certification_Reproducibility.zip contains the base implementation
  and exact witness audit tools.
- V13_M8_N32_20261207.zip contains the complete archived eight-antenna,
  32-element rerun and its source overrides. It provides both targets'
  static results and deadline timing, including the scaled-codebook gates.
  It also contains the target-0.5 ablation and guarded equal-workload run,
  the selection and Weber controls, and the reference and numerical audits.
- V15_Gamma1_Extension_20261207.zip adds the target-1 384-node ablation,
  guarded 48-gate equal-workload timing, and the figure 2 counts checked
  against the individual timing records. It contains the adapted runners,
  input hashes, per-pool results, and reproduction notes. The matched
  workload and archived deadline benchmark are separate timing sessions.

The extension preserves the original workspace-relative layout.
For reproducing simulations, recreate the staged guarded archive at
tmp/v13_m8_n32_20261207/archive using the base archive and the
source_overrides/archive overlay, as documented in the rerun archive.
Extract the archived rerun results so that results_v13_m8_n32_20261207
is at the same workspace root as paper and results_v14_gamma1_20261207.

## Figures

From the manuscript source directory, regenerate the three primary-target
figures from the extension records with NumPy and Matplotlib installed.

    $new = "../../results_v14_gamma1_20261207"
    python -B scripts/plot_moment_information.py "$new/moment_ablation/results" --out figures/moment_information
    python -B scripts/plot_shared_qr_deadlines.py --csv "$new/deadline/cold_delivery_gamma1.csv" --out figures/shared_qr_deadlines
    python -B scripts/plot_matched_workload.py . --results "$new/guarded_equal_workload/timing" --reference "$new/guarded_equal_workload/guarded_candidates_gamma1.csv" --out figures/matched_workload
