#!/usr/bin/env python3
"""
Hybrid prediction system for protein stability prediction.
Combines sequence and structure models with weighted fusion.

Usage:
    python predict_all.py --pdb_path protein.pdb --seq_path sequence.fasta \
                         --mut_file mutations.txt --output_dir ./results_external
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from tqdm import tqdm
from torch.nn.utils.rnn import pad_sequence
import shutil
import warnings

# Add parent directory to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

# Suppress warnings
warnings.filterwarnings('ignore')

# from config import config
from common.utils import (
    set_seed,
    calc_dir_metrics_with_preds_two,
    calc_dir_rev_metrics_with_preds,
    evaluate_from_mutation_dict
)
def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# ============================================================================
# INTERFACES FOR EXTERNAL TOOLS (Foldx, ProSST, Saprot, ESMFold)
# ============================================================================

class FoldxInterface:
    """Interface for FoldX structure prediction and mutation analysis."""

    def __init__(self, foldx_path="./tools/FoldX"):
        """
        Initialize FoldX interface.

        Args:
            foldx_path: Path to FoldX installation directory
        """
        self.foldx_path = foldx_path
        self._check_foldx_installation()

    def _check_foldx_installation(self):
        """Check if FoldX is properly installed."""

        if not os.path.exists(os.path.join(self.foldx_path, "foldx")):
            print(f"Warning: FoldX not found at {self.foldx_path}")
            print("Please install FoldX from: https://foldxsuite.crg.eu/")
            raise FileNotFoundError(f"FoldX not found at {self.foldx_path}")

    def predict_structure_with_mutation(self, pdb_path, mutation_list, output_dir="./tmp_foldx"):
        """
        Predict mutated structure using FoldX.

        Args:
            pdb_path: Path to original PDB file
            mutation_list: List of mutations (e.g., ["A100V", "T200H"])
            output_dir: Directory to save intermediate files

        Returns:
            Path to mutated PDB file
        """
        os.makedirs(output_dir, exist_ok=True)

        pdb_dir = os.path.dirname(pdb_path)
        pdbfile = os.path.basename(pdb_path)
        pdb_id = pdbfile.split('.')[0]
        mutated_pdb_file_list = []
        for mut in mutation_list:
            # Create mutation file
            mutation_file = os.path.join(output_dir, "individual_list.txt")
            with open(mutation_file, 'w') as f:
                f.write(mut[0]+'A'+mut[1:]+';')
            
            # Run FoldX
            shell_command = [
                os.path.join(self.foldx_path, "foldx"),
                "--command", "BuildModel",
                "--pdb", pdbfile,
                "--mutant-file", mutation_file,
                "--output-dir", output_dir,
                "--pdb-dir", pdb_dir
            ]

            import subprocess
            # try:
            subprocess.run(shell_command, check=True, capture_output=True, text=True)
            
            # Find the mutated PDB file (usually RepairPDB.renum.pdb)
            mutated_pdb = os.path.join(output_dir, pdb_id+"_1.pdb")
            if os.path.exists(mutated_pdb):
                print(f"FoldX mutation prediction completed. Output: {mutated_pdb}")
                os.rename(mutated_pdb, os.path.join(output_dir, pdb_id+"_"+mut+".pdb"))
                mutated_pdb_file_list.append(os.path.join(output_dir, pdb_id+"_"+mut+".pdb"))
            else:
                print(f"Warning: Expected output file not found at {mutated_pdb}")
                # Try to find any .pdb file in output_dir
                pdb_files = [f for f in os.listdir(output_dir) if f.endswith('.pdb')]
                if pdb_files:
                    return os.path.join(output_dir, pdb_files[0])
                raise FileNotFoundError("No PDB file found in output directory")
            # except subprocess.CalledProcessError as e:
            #     print(f"FoldX execution failed: {e}")
            #     print(f"STDOUT: {e.stdout}")
            #     print(f"STDERR: {e.stderr}")
            #     raise
        return mutated_pdb_file_list


class ProSSTInterface:
    """Interface for ProSS protein secondary structure prediction."""

    def __init__(self, prosst_path="./tools/ProSST"):
        """
        Initialize ProSST interface.

        Args:
            pross_path: Path to ProSST installation directory
        """
        self.prosst_path = prosst_path
        self._check_pross_installation()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _check_pross_installation(self):
        """Check if ProSS is properly installed."""
        if not os.path.exists(os.path.join(self.prosst_path, "AI4Protein-ProSST-2048")):
            print(f"Warning: ProSST not found at {self.prosst_path}")
            print("Please install ProSST from: https://github.com/ai4protein/ProSST")

    def _pdb_dir_to_seq_list(self, pdb_list):
        from Bio.PDB import PDBParser
        from Bio.SeqUtils import seq1
        import os

        parser = PDBParser(QUIET=True)

        seq_dict = {}

        for pdb_path in pdb_list:
            structure = parser.get_structure("pdb", pdb_path)

            seq = []

            for model in structure:
                for chain in model:
                    for residue in chain:
                        if residue.id[0] == " ":
                            seq.append(seq1(residue.resname))
                break  # 只取第一个 model

            pdb_name = os.path.splitext(os.path.basename(pdb_path))[0]
            seq_dict[pdb_name] = "".join(seq)

        return seq_dict
    def _tokenize_structure_sequence(self, structure_sequence):
        # shift_structure_sequence = [i for i in structure_sequence]
        shift_structure_sequence = [i + 3 for i in structure_sequence]
        shift_structure_sequence = [1, *shift_structure_sequence, 2]
        return torch.tensor([shift_structure_sequence,], dtype=torch.long)

    def _data_generation_ai4model(self, pro_model, tokenizer, residue_fasta, structure_fasta):
        sequence = residue_fasta
        structure_sequence = structure_fasta

        structure_sequence = [int(i) for i in structure_sequence.split(",")]
        ss_input_ids = self._tokenize_structure_sequence(structure_sequence).to(self.device)
        tokenized_results = tokenizer([sequence], return_tensors="pt")
        input_ids = tokenized_results["input_ids"].to(self.device)
        attention_mask = tokenized_results["attention_mask"].to(self.device)

        outputs = pro_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                ss_input_ids=ss_input_ids,
                labels=input_ids,
            )

        encoder_output = outputs.hidden_states[-1].cpu()

        encoder_output = encoder_output.squeeze(0)

        return encoder_output[1:-1, :].detach().cpu()
    def load_npy_files_to_dict_safe(self, directory_path):
        from pathlib import Path
        result_dict = {}
        for npy_file in Path(directory_path).glob("*.npy"):
            try:
                key = npy_file.stem
                data = np.load(npy_file, allow_pickle=True)
                
                # 确保转换为列表
                if isinstance(data, np.ndarray):
                    if data.ndim == 0:  # 标量数组
                        result_dict[key] = data.item()
                    else:
                        result_dict[key] = data.tolist()
                else:
                    result_dict[key] = data
                    
            except Exception as e:
                print(f"Error loading {npy_file}: {e}")
                result_dict[f"{key}_error"] = None
        
        return result_dict
    def predict_structure_feature(self, pdb_path, pdb_path_list,output_dir="./tmp_pross"):
        """
        Predict structure feature using ProSST.

        Args:
            pdb_path: Path to PDB file
            output_dir: Directory to save results

  
        """
        os.makedirs(output_dir, exist_ok=True)
        sys.path.insert(0, self.prosst_path+'/ProSST')
        import json
        import subprocess

        # cmd = [
        #     "conda",
        #     "run",
        #     "-n",
        #     "venusrem",
        #     "env",
        #     "PYTHONPATH="+self.prosst_path+"/ProSST",
        #     "python",
        #     self.prosst_path +"/run_struct_seq.py",
        #     "--pdb_dir",
        #     pdb_path,
        #     "--output_dir",
        #     output_dir,
        # ]

        # result = subprocess.run(
        #     cmd,
        #     capture_output=True,
        #     text=True,
        #     check=True,
        # )
        # stdout = result.stdout
        # print(stdout)
        # print(result.stderr)

        # start = stdout.find("{")
        # json_str = stdout[start:]

        # sst_result = json.loads(json_str)
        sst_result = self.load_npy_files_to_dict_safe(output_dir)
        # sst_result = {'./results_external/foldx/1A0N_A6K.pdb': [1233, 207, 1665, 1415, 2018, 1326, 138, 867, 1863, 1863, 576, 99, 1007, 1484, 244, 577, 1493, 886, 815, 307, 1863, 1863, 1085, 1497, 1858, 1415, 1747, 658, 339, 1493, 1544, 1923, 840, 1129, 1410, 1299, 307, 694, 1168, 694, 1493, 10, 139, 139, 1610, 545, 1574, 1148, 1321, 1853, 1299, 791, 776, 138, 791, 889, 1088, 1088], './results_external/foldx/1A0N_A6F.pdb': [1233, 207, 1665, 1415, 2018, 1326, 138, 867, 1863, 1863, 576, 99, 1007, 1484, 244, 577, 1493, 886, 815, 307, 1863, 1863, 1085, 1497, 1858, 1415, 1747, 658, 339, 1493, 1544, 1923, 840, 1129, 1410, 1299, 307, 694, 1168, 694, 1493, 10, 139, 139, 1610, 545, 1574, 1148, 1321, 1853, 1299, 791, 776, 138, 791, 889, 1088, 1088], './results_external/foldx/1A0N_L7A.pdb': [1233, 207, 1665, 1415, 2018, 1326, 138, 867, 1863, 1863, 576, 99, 1007, 1484, 244, 577, 1493, 886, 815, 307, 1863, 1863, 1085, 1497, 1858, 1415, 1747, 658, 339, 1493, 1544, 1923, 840, 1129, 1410, 1299, 307, 694, 1168, 694, 1493, 10, 139, 139, 1610, 545, 1574, 1148, 1321, 1853, 1299, 791, 776, 138, 791, 889, 1088, 1088], 'tmp_test/1A0N.pdb': [1233, 207, 1665, 1415, 2018, 1326, 138, 867, 1863, 1863, 576, 99, 1007, 1484, 244, 577, 1493, 886, 815, 307, 1863, 1863, 1085, 1497, 1858, 1415, 1747, 658, 339, 1493, 1544, 1923, 840, 1129, 1410, 1299, 307, 694, 1168, 694, 1493, 10, 139, 139, 1610, 545, 1574, 1148, 1321, 1853, 1299, 791, 776, 138, 791, 889, 1088, 1088]}

        # Run ProSST
        seq_d = self._pdb_dir_to_seq_list(pdb_path_list)
     
        from transformers import AutoTokenizer, AutoModelForMaskedLM

        tokenizer = AutoTokenizer.from_pretrained(self.prosst_path+"/"+"AI4Protein-ProSST-2048",trust_remote_code=True)
        pro_model = AutoModelForMaskedLM.from_pretrained(
                    self.prosst_path+"/"+"AI4Protein-ProSST-2048",trust_remote_code=True,output_hidden_states=True, output_attentions=True
                )
        pro_model = pro_model.cuda()

        prosst_fea = []
        for key in seq_d.keys():
            seq = seq_d[key]
            struct = sst_result[key]
            struct_s = ','.join(map(str, struct))
            prosst_fea.append(self._data_generation_ai4model(pro_model, tokenizer, seq, struct_s))

        return prosst_fea

class SaprotInterface:
    """Interface for Saprot solvent accessibility prediction."""

    def __init__(self, saprot_path="./tools/Saprot"):
        """
        Initialize Saprot interface.

        Args:
            saprot_path: Path to Saprot installation directory
        """
        self.saprot_path = saprot_path
        self._check_saprot_installation()

    def _check_saprot_installation(self):
        """Check if Saprot is properly installed."""
        if not os.path.exists(os.path.join(self.saprot_path, "SaProt_650M_AF2")):
            print(f"Warning: Saprot not found at {self.saprot_path}")
            print("Please install Saprot from: https://github.com/UniProt/Saprot")

    def predict_structure_feature(self, pdb_path, output_dir="./tmp_saprot"):
        """
        Saprot.

        Args:
            pdb_path: Path to PDB file
            output_dir: Directory to save results

        """
        os.makedirs(output_dir, exist_ok=True)
        sys.path.insert(0, self.saprot_path)
        
        from tools.Saprot.foldseek_util import get_struc_seq

        foldseek_seq_list = []
        for pdb_p in pdb_path:
            parsed_seqs = get_struc_seq(self.saprot_path+"/foldseek", pdb_p, ['A'], plddt_mask=False)['A']
            seq, foldseek_seq, combined_seq = parsed_seqs
            foldseek_seq_list.append(combined_seq)
        from transformers import EsmTokenizer, EsmModel
        tokenizer = EsmTokenizer.from_pretrained(self.saprot_path+'/'+'SaProt_650M_AF2')
        model = EsmModel.from_pretrained(self.saprot_path+'/'+'SaProt_650M_AF2')
        model = model.cuda()
        # Run Saprot
        struct_fea = []
        for pre_seq in foldseek_seq_list:
            inputs = tokenizer(pre_seq, return_tensors="pt")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                struct_fea.append(outputs.last_hidden_state.detach().cpu().squeeze()[1:-1])
        return struct_fea
                


class ESMFoldInterface:
    """Interface for ESMFold sequence-structure prediction."""

    def __init__(self, model_name="esmfold"):
        """
        Initialize ESMFold interface.

        Args:
            model_name: ESMFold model name
        """
        self.model_name = model_name
        self.esm_fold_path = "./tools/ESMFold"

    def get_trunk_features(self, sequence, mut_sequences):
        """
        Get trunk layer features from ESMFold.

        Returns:
            Dictionary with trunk features for each sequence
        """
        if not sequence:
            raise ValueError("Sequences list cannot be empty")
        mut_sequences.append(sequence)
        from transformers import AutoTokenizer, EsmForProteinFolding 

        tokenizer = AutoTokenizer.from_pretrained(self.esm_fold_path) 
        model = EsmForProteinFolding.from_pretrained(self.esm_fold_path).eval().cuda()
        STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

        trunk_features = {}
        trunk_features['s_s'] = []
        trunk_features['s_z'] = []
        # Extract trunk features
        for seq in mut_sequences:
            seq = "".join([aa for aa in seq if aa in STANDARD_AA])
            inputs = tokenizer(seq, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                outputs = model(**inputs)
                trunk_features['s_s'].append(outputs["s_s"].squeeze(0).detach().cpu())
                trunk_features['s_z'].append(outputs["s_z"].squeeze(0).detach().cpu())

        # Apply mutations if provided
        return trunk_features



# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def parse_mutation_list(mutation_file):
    """
    Parse mutation file.

    Args:
        mutation_file: Path to mutation file (one mutation per line, format: "A100V")

    Returns:
        List of mutation strings
    """
    with open(mutation_file, 'r') as f:
        mutations = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return mutations


def extract_position_and_residue(mutation):
    """
    Extract position and residue change from mutation string.

    Args:
        mutation: Mutation string (e.g., "A100V")

    Returns:
        Tuple of (position, original_residue, new_residue)
    """
    if not mutation or len(mutation) < 3:
        return None, None, None

    original = mutation[0].upper()
    try:
        pos = int(mutation[1:-1])
        new = mutation[-1].upper()
        return pos, original, new
    except ValueError:
        return None, None, None


def load_external_input(pdb_path, seq_path, mut_file=None):
    """
    Load external input files (PDB, sequence, mutations).

    Args:
        pdb_path: Path to PDB file
        seq_path: Path to sequence file (FASTA)
        mut_file: Optional path to mutation file

    Returns:
        Dictionary with loaded data
    """
    with open(pdb_path, 'r') as f:
        pdb_content = f.read()

    with open(seq_path, 'r') as f:
        seq_content = f.read()

    # Parse FASTA
    lines = [line.strip() for line in seq_content.split('\n') if line.strip() and not line.startswith('>')]
    sequence = ''.join(lines)

    mutations = []
    if mut_file and os.path.exists(mut_file):
        mutations = parse_mutation_list(mut_file)

    return {
        "pdb_content": pdb_content,
        "sequence": sequence,
        "mutations": mutations
    }


# ============================================================================
# CORE PREDICTION FUNCTIONS
# ============================================================================
def build_predict_batch_seq(
    features,
    mut_idx,
    pad_value=0.0,
):
    """
    features["s_s"] = [mut1, mut2, ..., wt]
    features["s_z"] = [mut1, mut2, ..., wt]

    wt is last sample
    """

    # -------------------------
    # 1. split
    # -------------------------
    s_s_all = features["s_s"]
    s_z_all = features["s_z"]

    wt_s = s_s_all[-1]
    wt_z = s_z_all[-1]

    mut_s_list = s_s_all[:-1]
    mut_z_list = s_z_all[:-1]

    B = len(mut_s_list)

    assert B == len(mut_idx)

    # -------------------------
    # 2. repeat WT
    # -------------------------
    wt_s_list = [wt_s for _ in range(B)]
    wt_z_list = [wt_z for _ in range(B)]

    # -------------------------
    # 3. lengths
    # -------------------------
    lengths = torch.tensor(
        [x.shape[0] for x in wt_s_list],
        dtype=torch.long
    )

    L_max = lengths.max().item()

    # -------------------------
    # 4. pad node features
    # x = WT
    # x_mut = mutant
    # -------------------------
    x = pad_sequence(
        wt_s_list,
        batch_first=True,
        padding_value=pad_value,
    )

    x_mut = pad_sequence(
        mut_s_list,
        batch_first=True,
        padding_value=pad_value,
    )

    # -------------------------
    # 5. pair feature
    # -------------------------
    d_z = wt_z.shape[-1]

    z = torch.zeros(
        (B, L_max, L_max, d_z),
        dtype=wt_z.dtype
    )

    z_mut = torch.zeros_like(z)

    for i in range(B):
        L = wt_s_list[i].shape[0]

        z[i, :L, :L] = wt_z
        z_mut[i, :L, :L] = mut_z_list[i]

    # -------------------------
    # 6. mask
    # -------------------------
    node_mask = (
        torch.arange(L_max)
        .unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    # -------------------------
    # 7. mut idx
    # -------------------------
    mut_idx = torch.tensor(
        mut_idx,
        dtype=torch.long
    )

    # -------------------------
    # 8. batch
    # -------------------------
    batch = {
        "x": x,
        "z": z,

        "x_mut": x_mut,
        "z_mut": z_mut,

        "node_mask": node_mask,
        "mut_idx": mut_idx,
    }
    return batch

def predict_sequence(
    sequence_feature,
    mutation_positions=None,
    checkpoint_path=None,
    model_class=None,
    device=None
):
    """
    Predict protein stability from sequence.

    Args:
        sequence: Protein sequence
        mutation_positions: Optional list of mutation positions
        checkpoint_path: Path to model checkpoint
        model_class: Model class (default: SequenceModel)
        device: Device to use

    Returns:
        Prediction tensor
    """
    from models.seq_models import SequenceModel

    if model_class is None:
        model_class = SequenceModel

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model
    model = model_class(is_ss=True)
    model = model.to(device)

    # Load checkpoint if provided
    if checkpoint_path and os.path.exists(checkpoint_path+'seq_best_model.pkl'):
        model.load_state_dict(torch.load(checkpoint_path+'seq_best_model.pkl', map_location=device, weights_only=True))
        print(f"Loaded sequence model from: {checkpoint_path}")
    else:
        print("Warning: No checkpoint provided, using random initialization")

    model.eval()
    # all_predictions = []
    # for idx in range(len(sequence_feature)):
    #     single_sample = sequence_feature[idx]
        
    #     batch = build_predict_batch_seq(single_sample, [mutation_positions[idx]])
    #     batch = {k: v.to(device) for k, v in batch.items()}
        
    #     with torch.no_grad():
    #         pred = model(batch)
    #     all_predictions.append(pred.cpu().item())
    batch = build_predict_batch_seq(sequence_feature, mutation_positions)
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        pred = model(batch)

    return pred.cpu().numpy().flatten().tolist()


def build_batch_from_feature_lists_struct(saprot_list, prosst_list, device=None):

    assert len(saprot_list) == len(prosst_list)
    assert len(saprot_list) >= 2

    saprot_wt = saprot_list[-1]
    prosst_wt = prosst_list[-1]

    saprot_muts = saprot_list[:-1]
    prosst_muts = prosst_list[:-1]

    B = len(saprot_muts)

    lengths = [x.shape[0] for x in saprot_muts] + [saprot_wt.shape[0]]
    Lmax = max(lengths)

    d_sa = saprot_wt.shape[-1]
    d_pro = prosst_wt.shape[-1]

    saprot_pad = torch.zeros(B, Lmax, d_sa, device=device)
    saprot_mut_pad = torch.zeros(B, Lmax, d_sa, device=device)

    prosst_pad = torch.zeros(B, Lmax, d_pro, device=device)
    prosst_mut_pad = torch.zeros(B, Lmax, d_pro, device=device)

    # True = padding
    pad_mask = torch.ones(B, Lmax, dtype=torch.bool, device=device)

    for i in range(B):
        mut_sa = saprot_muts[i]
        mut_pro = prosst_muts[i]

        Li = mut_sa.shape[0]

        saprot_pad[i, :Li] = saprot_wt[:Li]
        prosst_pad[i, :Li] = prosst_wt[:Li]

        saprot_mut_pad[i, :Li] = mut_sa
        prosst_mut_pad[i, :Li] = mut_pro

        pad_mask[i, :Li] = False

    return {
        "saprot": saprot_pad,
        "saprot_mut": saprot_mut_pad,
        "prosst": prosst_pad,
        "prosst_mut": prosst_mut_pad,
        "pad_mask": pad_mask,
    }

def predict_structure(
    saprot_list,
    prosst_list,
    checkpoint_path=None,
    model_class=None,
    device=None
):
    """
    Predict protein stability from structure.

    Args:
        pdb_path: Path to PDB file
        checkpoint_path: Path to model checkpoint
        model_class: Model class (default: StructureModel)
        device: Device to use

    Returns:
        Prediction tensor
    """
    from models.struct_models import StructureModel

    if model_class is None:
        model_class = StructureModel

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model
    model = model_class()
    model = model.to(device)

    # Load checkpoint if provided
    if checkpoint_path and os.path.exists(checkpoint_path+'struct_best_model.pkl'):
        model.load_state_dict(torch.load(checkpoint_path+'struct_best_model.pkl', map_location=device))
        print(f"Loaded structure model from: {checkpoint_path}")
    else:
        print("Warning: No checkpoint provided, using random initialization")

    model.eval()

    batch = build_batch_from_feature_lists_struct(saprot_list, prosst_list)
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        pred = model(batch)

    return pred.cpu().numpy().flatten().tolist()


def predict_hybrid(
    sequence_pred=None,
    structure_pred=None,
    seq_weight=0.5,
    struct_weight=0.5
):
    """
    Combine sequence and structure predictions.

    Args:
        sequence_pred: Sequence model prediction tensor
        structure_pred: Structure model prediction tensor
        seq_weight: Weight for sequence prediction
        struct_weight: Weight for structure prediction

    Returns:
        Combined prediction tensor

    Raises:
        ValueError: If predictions are None
    """
    if sequence_pred is None and structure_pred is None:
        raise ValueError("At least one prediction must be provided")

    if sequence_pred is None:
        return structure_pred

    if structure_pred is None:
        return sequence_pred

    # Combine predictions
    combined = seq_weight * np.array(sequence_pred) + struct_weight * np.array(structure_pred)

    return combined


def copy_pdbs_and_return_list(pdb_list, target_dir):
    os.makedirs(target_dir, exist_ok=True)

    new_paths = []

    for pdb_path in pdb_list:
        filename = os.path.basename(pdb_path)
        dst_path = os.path.join(target_dir, filename)

        shutil.copy2(pdb_path, dst_path)
        new_paths.append(dst_path)

    return new_paths
def predict_external_input(
    pdb_path,
    seq_path,
    mut_file=None,
    checkpoint_path=None,
    output_dir="./results_external",
    seq_weight=0.5,
    struct_weight=0.5
):
    """
    Predict protein stability for external input (PDB + sequence + mutations).

    This function implements the complete workflow:
    1. PDB + mutations -> FoldX -> mutated structure
    2. Mutated structure -> ProSS + Saprot -> structure features
    3. Sequence + mutations -> mutated sequence
    4. Mutated sequence + mutations -> ESMFold trunk -> sequence features
    5. Combine sequence and structure features through respective models
    6. Combine predictions using hybrid model

    Args:
        pdb_path: Path to wild-type PDB file
        seq_path: Path to wild-type sequence file (FASTA)
        mut_file: Path to mutation file (one mutation per line, format: "A100V")
        checkpoint_path: Path to model checkpoint
        output_dir: Output directory for results
        seq_weight: Weight for sequence prediction in hybrid
        struct_weight: Weight for structure prediction in hybrid

    Returns:
        Dictionary with prediction results
    """
    print("=" * 80)
    print("EXTERNAL INPUT PREDICTION WORKFLOW")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Load input data
    print("\n[Step 1/6] Loading input data...")
    input_data = load_external_input(pdb_path, seq_path, mut_file)
    sequence = input_data["sequence"]
    mutations = input_data["mutations"]

    print(f"Sequence length: {len(sequence)}")
    print(f"Number of mutations: {len(mutations)}")
    print(f"Sample mutations: {mutations[:5] if len(mutations) > 5 else mutations}")

    # Step 2: Process mutations and generate mutated sequence
    print("\n[Step 2/6] Processing mutations and generating mutated sequence...")
    mutated_sequence_list = []

    mut_pos = []
    # Extract mutation information
    for mut in mutations:
        pre_seq = sequence
        pos, orig, new = extract_position_and_residue(mut)
        if pos:
            pos = pos - 1
            mut_pos.append(pos)
            mutated_sequence = pre_seq[:pos] + new + pre_seq[pos + 1:]
            mutated_sequence_list.append(mutated_sequence)

    # Apply mutations to sequence
    # In practice, you would create the mutated sequence string
    print(f"Mutated sequence: {mutated_sequence_list}")

    # Step 3: FoldX for structure prediction with mutations
    print("\n[Step 3/6] FoldX: Predicting mutated structure...")
    # try:
    # foldx = FoldxInterface()
    # mutated_pdb_path = foldx.predict_structure_with_mutation(
    #     pdb_path,
    #     mutations,
    #     output_dir=os.path.join(output_dir, "foldx")
    # )
    # print(f"Mutated PDB saved to: {mutated_pdb_path}")
    mutated_pdb_path =['./results_external/foldx/P0C0S1_F80A.pdb', './results_external/foldx/P0C0S1_F80C.pdb', './results_external/foldx/P0C0S1_F80D.pdb', './results_external/foldx/P0C0S1_F80E.pdb', './results_external/foldx/P0C0S1_F80G.pdb', './results_external/foldx/P0C0S1_F80H.pdb', './results_external/foldx/P0C0S1_F80I.pdb', './results_external/foldx/P0C0S1_F80K.pdb', './results_external/foldx/P0C0S1_F80L.pdb', './results_external/foldx/P0C0S1_F80M.pdb', './results_external/foldx/P0C0S1_F80N.pdb', './results_external/foldx/P0C0S1_F80P.pdb', './results_external/foldx/P0C0S1_F80Q.pdb', './results_external/foldx/P0C0S1_F80R.pdb', './results_external/foldx/P0C0S1_F80S.pdb', './results_external/foldx/P0C0S1_F80T.pdb', './results_external/foldx/P0C0S1_F80V.pdb', './results_external/foldx/P0C0S1_F80W.pdb', './results_external/foldx/P0C0S1_F80Y.pdb', './results_external/foldx/P0C0S1_I77A.pdb', './results_external/foldx/P0C0S1_I77C.pdb', './results_external/foldx/P0C0S1_I77D.pdb', './results_external/foldx/P0C0S1_I77E.pdb', './results_external/foldx/P0C0S1_I77F.pdb', './results_external/foldx/P0C0S1_I77G.pdb', './results_external/foldx/P0C0S1_I77H.pdb', './results_external/foldx/P0C0S1_I77K.pdb', './results_external/foldx/P0C0S1_I77L.pdb', './results_external/foldx/P0C0S1_I77M.pdb', './results_external/foldx/P0C0S1_I77N.pdb', './results_external/foldx/P0C0S1_I77P.pdb', './results_external/foldx/P0C0S1_I77Q.pdb', './results_external/foldx/P0C0S1_I77R.pdb', './results_external/foldx/P0C0S1_I77S.pdb', './results_external/foldx/P0C0S1_I77T.pdb', './results_external/foldx/P0C0S1_I77V.pdb', './results_external/foldx/P0C0S1_I77W.pdb', './results_external/foldx/P0C0S1_I77Y.pdb', './results_external/foldx/P0C0S1_I78A.pdb', './results_external/foldx/P0C0S1_I78C.pdb', './results_external/foldx/P0C0S1_I78D.pdb', './results_external/foldx/P0C0S1_I78E.pdb', './results_external/foldx/P0C0S1_I78F.pdb', './results_external/foldx/P0C0S1_I78G.pdb', './results_external/foldx/P0C0S1_I78H.pdb', './results_external/foldx/P0C0S1_I78K.pdb', './results_external/foldx/P0C0S1_I78L.pdb', './results_external/foldx/P0C0S1_I78M.pdb', './results_external/foldx/P0C0S1_I78N.pdb', './results_external/foldx/P0C0S1_I78P.pdb', './results_external/foldx/P0C0S1_I78Q.pdb', './results_external/foldx/P0C0S1_I78R.pdb', './results_external/foldx/P0C0S1_I78S.pdb', './results_external/foldx/P0C0S1_I78T.pdb', './results_external/foldx/P0C0S1_I78V.pdb', './results_external/foldx/P0C0S1_I78W.pdb', './results_external/foldx/P0C0S1_I78Y.pdb', './results_external/foldx/P0C0S1_L72A.pdb', './results_external/foldx/P0C0S1_L72C.pdb', './results_external/foldx/P0C0S1_L72D.pdb', './results_external/foldx/P0C0S1_L72E.pdb', './results_external/foldx/P0C0S1_L72F.pdb', './results_external/foldx/P0C0S1_L72G.pdb', './results_external/foldx/P0C0S1_L72H.pdb', './results_external/foldx/P0C0S1_L72I.pdb', './results_external/foldx/P0C0S1_L72K.pdb', './results_external/foldx/P0C0S1_L72M.pdb', './results_external/foldx/P0C0S1_L72N.pdb', './results_external/foldx/P0C0S1_L72P.pdb', './results_external/foldx/P0C0S1_L72Q.pdb', './results_external/foldx/P0C0S1_L72R.pdb', './results_external/foldx/P0C0S1_L72S.pdb', './results_external/foldx/P0C0S1_L72T.pdb', './results_external/foldx/P0C0S1_L72V.pdb', './results_external/foldx/P0C0S1_L72W.pdb', './results_external/foldx/P0C0S1_L72Y.pdb']
    mutated_pdb_path.append(pdb_path)

    
    target_dir = os.path.join(output_dir, "pdb")
    os.makedirs(target_dir, exist_ok=True)


    mutated_pdb_path = copy_pdbs_and_return_list(mutated_pdb_path, target_dir)

    # except Exception as e:
    #     print(f"Warning: FoldX prediction failed: {e}")
    #     print("Continuing with wild-type structure...")
    #     mutated_pdb_path = pdb_path


    # Step 4: Generate structure features (ProSS + Saprot)
    print("\n[Step 4/6] Generating structure features...")
    structure_features = {}
    # try:
    print("\n  - Running ProSST...")
    prosst = ProSSTInterface()
    prosst_results = prosst.predict_structure_feature(
        target_dir,
        mutated_pdb_path,
        output_dir=os.path.join(output_dir, "prosst")
    )
    structure_features["prosst"] = prosst_results
    torch.save(structure_features, os.path.join(output_dir, "structure_features.pt"))
    print("\n  - Running Saprot...")
    saprot = SaprotInterface()
    saprot_results = saprot.predict_structure_feature(
        mutated_pdb_path,
        output_dir=os.path.join(output_dir, "saprot")
    )
    structure_features["saprot"] = saprot_results
    torch.save(structure_features, os.path.join(output_dir, "structure_features.pt"))
    # except Exception as e:
    #     print(f"Warning: Structure feature generation failed: {e}")

    # Step 5: Generate sequence features (ESMFold)
    print("\n[Step 5/6] Generating sequence features (ESMFold)...")
    # try:
    esmfold = ESMFoldInterface()
    sequence_features = esmfold.get_trunk_features(
        sequence,
        mutated_sequence_list,
    )
    structure_features["esmfold"] = sequence_features
    torch.save(structure_features, os.path.join(output_dir, "structure_features.pt"))
    # except Exception as e:
    #     print(f"Warning: ESMFold feature generation failed: {e}")

    # Step 6: Run predictions through respective models
    print("\n[Step 6/6] Running predictions through models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Sequence model prediction
    print("\n  - Running sequence model...")
    seq_pred = predict_sequence(
        structure_features["esmfold"],
        mutation_positions=mut_pos,
        checkpoint_path=checkpoint_path,
        device=device
    )
    print(f"  Sequence prediction: {seq_pred}")

    # Structure model prediction
    print("\n  - Running structure model...")
    struct_pred = predict_structure(
        structure_features["saprot"],
        structure_features["prosst"],
        checkpoint_path=checkpoint_path,
        device=device
    )
    print(f"  Structure prediction: {struct_pred}")

    # Step 7: Combine predictions
    print("\nCombining predictions using hybrid model...")
    combined_pred = predict_hybrid(seq_pred, struct_pred)
    print(f"  Combined prediction: {combined_pred}")

    # Save results
    print("\nSaving results...")
    results = {
        "sequence_prediction": seq_pred,
        "structure_prediction": struct_pred,
        "combined_prediction": combined_pred,
        "mutations": mutations,
    }

    np.savez(
        os.path.join(output_dir, "prediction_results.npz"),
        **{k: v for k, v in results.items() if not isinstance(v, (torch.Tensor, np.ndarray))}
    )

    print(f"\nResults saved to: {output_dir}/prediction_results.npz")

    return results



def main():
    parser = argparse.ArgumentParser(description='Protein stability prediction system')
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./results',
        help='Output directory for predictions'
    )
    parser.add_argument(
        '--seq_weight',
        type=float,
        default=0.5,
        help='Weight for sequence prediction (hybrid mode)'
    )
    parser.add_argument(
        '--struct_weight',
        type=float,
        default=0.5,
        help='Weight for structure prediction (hybrid mode)'
    )
    parser.add_argument(
        '--pdb_path',
        type=str,
        default=None,
        help='Path to PDB file (external mode)'
    )
    parser.add_argument(
        '--seq_path',
        type=str,
        default=None,
        help='Path to sequence file (external mode)'
    )
    parser.add_argument(
        '--mut_file',
        type=str,
        default=None,
        help='Path to mutation file (external mode)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed'
    )

    args = parser.parse_args()

    if args.seed is not None:
        set_seed(args.seed)
    else:
        set_seed()

    results = predict_external_input(
        pdb_path=args.pdb_path,
        seq_path=args.seq_path,
        mut_file=args.mut_file,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        seq_weight=args.seq_weight,
        struct_weight=args.struct_weight
    )
    

    print("\n" + "=" * 80)
    print("PREDICTION COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
