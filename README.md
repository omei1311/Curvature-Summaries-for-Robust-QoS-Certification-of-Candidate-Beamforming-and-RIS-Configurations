# Curvature Summaries for Robust QoS Certification of Candidate Beamforming and RIS Configurations

[Paper (PDF)](paper/latex_v16_m8_n32_multi_gate_20261208/main.pdf) · [Supplement (PDF)](paper/latex_v16_m8_n32_multi_gate_20261208/supplement.pdf) · [LaTeX and figure scripts](paper/latex_v16_m8_n32_multi_gate_20261208/)

This repository accompanies the V16 manuscript. It evaluates how curvature summaries certify robust quality of service for a fixed pool of beamforming and reconfigurable intelligent surface (RIS) configurations. The base experiment uses two cells, eight antennas per station, two users per cell, and a shared 32-element RIS with two-bit phases.

## Check the reported results

Run the following command from the repository root with Python 3. It uses the standard library to check static certification results and deadline counts against the candidate records and raw timing measurements.

```sh
python -B results_v13_m8_n32_20261207/check_core_results.py --timing results_v13_m8_n32_20261207/timing/five_methods
```

The checker writes `core_results_check.json` under [the base results directory](results_v13_m8_n32_20261207/). The [primary-target experiments](results_v14_gamma1_20261207/) contain the moment ablation, equal-workload timings and deadline counts at a linear SINR target of 1.

## Reproduce the figures and experiments

Use Python 3.12 with the [pinned dependencies](experiments/requirements-v611.txt). For the three figures and the paired PDF build, follow the [manuscript instructions](paper/latex_v16_m8_n32_multi_gate_20261208/README.md#figures). The plotting inputs are already in this checkout. Keep both PDFs together for cross-document links.

```sh
python -m pip install -r experiments/requirements-v611.txt
python -B experiments/results_v633_fresh_validation/run_static.py --seed-count 1 --out tmp/sample
```

The sample runs one seed. The published results cover the full seed sets. To run the two primary-target scripts in a fresh checkout, first copy the [experiment sources](experiments/) into the relative directory expected by the original runners. The copy command stops if that directory already exists.

```sh
python -c "import shutil; shutil.copytree('experiments', 'tmp/v13_m8_n32_20261207/archive')"
python -B results_v14_gamma1_20261207/moment_ablation/run_ablation.py --out tmp/ablation
python -B results_v14_gamma1_20261207/guarded_equal_workload/run_fixed_workload_gamma1.py --reference results_v14_gamma1_20261207/guarded_equal_workload/guarded_candidates_gamma1.csv --out tmp/workload
```

Timing depends on hardware and numerical libraries. Use the archived measurements for comparisons with the paper. The repository includes the manuscript sources, selected experiment records and reproduction code. Separate delivery archives, per-witness replay dumps and local build logs are omitted.
