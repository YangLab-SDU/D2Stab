# D2Stab
Decoupled Dual-Branch Fusion for Robust Protein Stability Prediction via Independent Structure-Sequence Modeling
## Installation

```bash
conda env create -f environment.yml
```
### ProSST Dependency

This model relies on ProSST for feature extraction. Therefore, an additional conda environment named `prosstv` should be created to run the ProSST model. Please follow the installation instructions provided in the official ProSST repository:

https://github.com/ai4protein/ProSST

After both environments (`D2Stab` and `prosstv`) have been successfully installed, activate the `D2Stab` environment to run the model. The `prosstv` environment will be automatically invoked when ProSST-based feature extraction is required.
## Pretrained Models

The pretrained weights for all models used in this project are available on Zenodo.

Please download the **`tools`** directory from our Zenodo release and place it in the project root:

```text
Project/
├── tools/
│   ├── ESMFold/
│   ├── FoldX/
│   ├── ProSST/
│   └── ...
├── scripts/
├── src/
└── ...
```

You can download the pretrained weights from our Zenodo repository:

**Zenodo:** `https://doi.org/10.5281/zenodo.21439313`

After downloading, no additional configuration is required as long as the `tools` directory is placed in the project root.
## Usage


### Prediction

Run the unified prediction script:

```bash
python predict.py \
    --pdb_path protein.pdb \
    --seq_path sequence.fasta \
    --mut_file mutations.txt \
    --output_dir ./results_external \
    --checkpoint_path checkpoints/
```
The input arguments are described below:
- `--pdb_path`: Wild-type protein structure in PDB format.
- `--seq_path`: Wild-type protein sequence in FASTA format matching the PDB structure.
- `--mut_file`: Mutation file with one mutation per line (e.g., `A25V`, `G103D`).
- `--output_dir`: Output directory for prediction results.

#### Mutation File Format

The mutation file should contain one mutation per line. For example:

```text
A25V
G103D
L156P
R210K
```

Each mutation follows the format:

```text
<Wild-type amino acid><Residue index><Mutant amino acid>
```
For example, `A25V` indicates that alanine (A) at residue 25 is mutated to valine (V).
An example input is provided in the `tmp_test` directory for quick testing and reference.
### Training

To train D2Stab on a custom dataset:

1. Prepare your mutation dataset and generate the required sequence/structure features following the data preparation pipeline.
2. Use `src/data/datasets.py` to convert the extracted features into an LMDB dataset.
3. Update the dataset path and training hyperparameters in the configuration file.
4. Launch training with the corresponding task type:
Edit `config.yaml` to set your data paths and training parameters:

```yaml
training:
  seed: 678
  batch_size: 1
  epochs: 100
  learning_rate: 0.00001

data:
  train_path: "/path/to/train_data"
  valid_path: "/path/to/valid_data"
  test_path: "/path/to/test_data"

task_type: "sequence"  # or "structure"
```

```bash
# Sequence model
python scripts/train.py --task_type sequence --config config.yaml

# Structure model
python scripts/train.py --task_type structure --config config.yaml
```

The training script will automatically load the LMDB dataset specified in the configuration file.

## Citation

If you use this code, please cite the original paper.

## Acknowledgements

Parts of this codebase were adapted from or inspired by the following open-source projects and their corresponding publications. We sincerely thank the original authors for making their code publicly available, which provided valuable references and greatly facilitated the development and implementation of our framework.
- SPIRED-Fitness
- Repository: https://github.com/Gonglab-THU/SPIRED-Fitness
- Reference: Chen, Y., et al. "An end-to-end framework for the prediction of protein structure and fitness from single sequence." Nature Communications 15, 7400 (2024).
- DVE-Stability
- Repository: https://github.com/ZhiweiNiepku/DVE-stability
- Reference: Nie, Z., et al. "Predicting protein stability changes upon mutations with dual-view ensemble learning from single sequence." Briefings in Bioinformatics 26(4), bbaf319 (2025).
We gratefully acknowledge the contributions of these projects and encourage users to cite the corresponding original publications when using code derived from their implementations.
