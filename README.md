# RockMiner: packaging leakage, near-duplicates and lightweight CNNs for rock-type classification

Code and results supporting the article *"Two Copies in One Download: Packaging Leakage and Near-Duplicates in a Public
Rock-Photograph Dataset, and an Honest Benchmark of Lightweight CNNs"* (Honnaraju B and Madhu S P).

## Dataset
Kaggle *Rock Classification* dataset: https://www.kaggle.com/datasets/sallyahmed/rock-classification
(seven rock types: basalt, granite, marble, quartzite, coal, limestone, sandstone).
Download the archive as `archive.zip`. The images are not redistributed here.

**Note:** the archive holds two near-identical copies of the images (`Input Data` and `OutPut Data`).
1,925 of the 1,928 `OutPut Data` images have a near-copy in `Input Data`. Load only one folder.

## Contents
| Path | Description |
|---|---|
| `rockminer_paper2_script.py` | Full experiment: duplicate audit, splits, training of 6 CNNs x 3 seeds, metrics, Grad-CAM, faithfulness test, figures |
| `audit/duplicate_audit.py` | Stand-alone near-duplicate and label-conflict audit of the archive |
| `audit/duplicate_pairs.csv`, `audit/audit_summary.txt` | Audit output: every near-duplicate pair, folders, labels, Hamming distance |
| `results/protocol_A_both_folders/` | Protocol A: both folders pooled, random split (and a duplicate-free control) |
| `results/protocols_B_C_input_folder/` | Protocols B and C: `Input Data` folder only, random and duplicate-free splits; figures |
| `requirements.txt` | Python packages (install PyTorch first) |

Each results folder holds `all_runs.csv` (every run), `main_results.csv` (mean and SD per model),
`duplicate_inflation.csv`, `split_*.csv` (the exact train/validation/test split, relative paths),
`faithfulness_summary.csv`, per-epoch `history_*.csv` and the `config.json` used.

## How to run
```bash
pip install -r requirements.txt            # after installing PyTorch for your system
python audit/duplicate_audit.py archive.zip
# protocols B and C (one folder):
python rockminer_paper2_script.py --data archive.zip --only "Input Data" --out rock_outputs_input
# protocol A (both folders, reproduces the leakage):
python rockminer_paper2_script.py --data archive.zip --out rock_outputs_both
```
Finished runs are saved as checkpoints, so an interrupted run continues where it stopped.
Experiments used an NVIDIA Tesla V100 (32 GB), Python 3.9 and PyTorch 2.8.

## Licence
MIT (code). The dataset keeps the licence of its Kaggle page.
