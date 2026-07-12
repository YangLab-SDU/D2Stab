from pathlib import Path
import numpy as np
import torch
import re
import lmdb
import pickle
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
SAPROT_DIR = DATA_DIR / "cdna_sa"
PROSST_DIR = DATA_DIR / "cdna_pro"
ESMFOLD_DIR = DATA_DIR / "cdna_esmfold"

AA_TO_IDX = {
    'A': 0,  # Ala
    'C': 1,  # Cys
    'D': 2,  # Asp
    'E': 3,  # Glu
    'F': 4,  # Phe
    'G': 5,  # Gly
    'H': 6,  # His
    'I': 7,  # Ile
    'K': 8,  # Lys
    'L': 9,  # Leu
    'M': 10, # Met
    'N': 11, # Asn
    'P': 12, # Pro
    'Q': 13, # Gln
    'R': 14, # Arg
    'S': 15, # Ser
    'T': 16, # Thr
    'V': 17, # Val
    'W': 18, # Trp
    'Y': 19, # Tyr
    'X': 20, # Unknown
    '-': 21, # Padding / Gap
}
def is_float(s):
    return bool(re.fullmatch(r'[-+]?\d*\.?\d+(e[-+]?\d+)?', s.strip(), re.IGNORECASE))
def dataload_struct():
    mut_all = np.load(DATA_DIR / "cdna_ddg.npy", allow_pickle=True).item()
    train_idx = np.load(DATA_DIR / "train_idx.npy")
    val_idx = np.load(DATA_DIR / "val_idx.npy")

    pro_mut_info = mut_all

    for key in pro_mut_info.keys():
        pdb_name, mutinfo = key.rsplit("_", 1)

        if pdb_name not in train_idx:
            continue

        sa_p = SAPROT_DIR / f"{pdb_name}.pt"
        sa_p_mut = SAPROT_DIR / f"{key}.pt"

        prosst_p = PROSST_DIR / f"{pdb_name}.pt"
        prosst_p_mut = PROSST_DIR / f"{key}.pt"

        if not (
            sa_p.exists()
            and sa_p_mut.exists()
            and prosst_p.exists()
            and prosst_p_mut.exists()
        ):
            continue

        sa = torch.load(sa_p, map_location="cpu", weights_only=False)
        sa_mut = torch.load(sa_p_mut, map_location="cpu", weights_only=False)

        prosst = torch.load(prosst_p, map_location="cpu", weights_only=False).detach().clone()
        prosst_mut = torch.load(prosst_p_mut, map_location="cpu", weights_only=False).detach().clone()

        if not is_float(str(pro_mut_info[key])):
            continue

        label = -float(pro_mut_info[key])

        yield {
            "label": torch.tensor(label),
            "saprot": sa,
            "saprot_mut": sa_mut,
            "prosst": prosst,
            "prosst_mut": prosst_mut,
        }

def dataload_seq(split="train"):
    mut_all = np.load(DATA_DIR / "clean_cdna_ddg.npy", allow_pickle=True).item()
    train_idx = set(np.load(DATA_DIR / "train_idx.npy"))
    val_idx = set(np.load(DATA_DIR / "val_idx.npy"))


    for key in mut_all.keys():
        pdb_name, mutinfo = key.rsplit("_", 1)

        if split == "train" and pdb_name in val_idx:
            continue
        if split == "val" and pdb_name not in val_idx:
            continue

        if not is_float(str(mut_all[key])):
            continue

        s_s_p = ESMFOLD_DIR / f"{pdb_name}_s_s.pt"
        s_z_p = ESMFOLD_DIR / f"{pdb_name}_s_z.pt"
        s_s_mut_p = ESMFOLD_DIR / f"{key}_s_s.pt"
        s_z_mut_p = ESMFOLD_DIR / f"{key}_s_z.pt"

        if not (
            s_s_p.exists()
            and s_z_p.exists()
            and s_s_mut_p.exists()
            and s_z_mut_p.exists()
        ):
            continue


        s_s = torch.load(s_s_p, map_location="cpu", weights_only=False)
        s_z = torch.load(s_z_p, map_location="cpu", weights_only=False)
        s_s_mut = torch.load(s_s_mut_p, map_location="cpu", weights_only=False)
        s_z_mut = torch.load(s_z_mut_p, map_location="cpu", weights_only=False)

        true_label = float(mut_all[key])

        sample = {
            "label": torch.tensor(true_label),
            "mut_list": torch.tensor([int(mutinfo[1:-1])]),
            "mut_info": [AA_TO_IDX[mutinfo[0]], AA_TO_IDX[mutinfo[-1]]],
            "s_s": s_s,
            "s_z": s_z,
            "s_s_mut": s_s_mut,
            "s_z_mut": s_z_mut,
        }

        yield sample

def write_lmdb_stream(sample_iter, lmdb_path, map_size=10000 * 1024**3):
    env = lmdb.open(
        lmdb_path,
        map_size=map_size,
        subdir=False,
        meminit=False,
        map_async=True
    )

    idx = 0
    txn = env.begin(write=True)

    for sample in tqdm(sample_iter):
        key = f"{idx:09d}".encode("ascii")
        txn.put(key, pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL))
        idx += 1

        if idx % 400 == 0:
            txn.commit()
            txn = env.begin(write=True)

    txn.commit()
    env.sync()
    env.close()

    print(f"Total samples written: {idx}")

train_iter = dataload_struct()
write_lmdb_stream(
    train_iter,
    DATA_DIR / "lmdb_train"
)
