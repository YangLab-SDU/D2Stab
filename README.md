# Protein Stability Prediction Project

A deep learning project for predicting protein stability from sequence and structural features.



## Installation

```bash
conda env create -f environment.yml
```

## Configuration

Edit `config.yaml` to set your data paths and training parameters:

```yaml
training:
  seed: 678
  batch_size: 32
  epochs: 100
  learning_rate: 0.00001

data:
  train_path: "/path/to/train_data"
  valid_path: "/path/to/valid_data"
  test_path: "/path/to/test_data"

task_type: "sequence"  # or "structure"
```

## Usage

### Training

Run the unified training script:

```bash
# Train sequence model
python scripts/train.py --task_type sequence

# Train structure model
python scripts/train.py --task_type structure
```

### Prediction

Run the unified prediction script:

```bash
python predict_all.py --pdb_path protein.pdb --seq_path sequence.fasta --mut_file mutations.txt --output_dir ./results_external

```

## Citation

If you use this code, please cite the original paper.
