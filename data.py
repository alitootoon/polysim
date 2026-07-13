"""
Shared data loading and P3--P6 evaluation for the MAV-Celeb v3
missing-modality + cross-lingual face--voice task.

Features are the original, frozen embeddings:
    face  : 512-D FaceNet   (data/facenetfeats)
    voice : 192-D ECAPA-TDNN (data/ecappafeats)
listed in the CSV trackers under data/feature_tracker.

Protocols (one trained model is scored on all four, no retraining):
    P3  in-language   audio+face
    P4  in-language   audio-only  (face missing)
    P5  cross-lingual audio+face
    P6  cross-lingual audio-only  (face missing)
"""
from __future__ import annotations
import csv, glob, os, random
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# data/ lives one level up from this file
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


@dataclass
class Config:
    face_in_dim: int = 512
    voice_in_dim: int = 192
    joint_dim: int = 128
    lang_dim: int = 32
    n_languages: int = 2
    n_identities: int = 36
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    data_dir: str = DATA_DIR
    # "ecappafeats" (192-D ECAPA, default/report main result) or a re-extracted
    # encoder dir under data/, e.g. "campplusfeats" (CAM++ ablation, 192-D).
    voice_feat_dir: str = "ecappafeats"


class RealEmbDataset(Dataset):
    """Loads one (face, voice, language, identity) sample per CSV row."""
    LANG2ID = {"English": 0, "German": 1}

    def __init__(self, csv_paths, data_dir=DATA_DIR, voice_feat_dir="ecappafeats"):
        faces, voices, langs, ids = [], [], [], []
        skipped = 0
        for path in csv_paths:
            lang = self.LANG2ID["German" if "German" in os.path.basename(path) else "English"]
            with open(path, newline="") as fh:
                for row in csv.DictReader(fh):
                    vp = self._voice_path(data_dir, row, voice_feat_dir)
                    if not os.path.isfile(vp):          # e.g. CAM++ misses a few identities
                        skipped += 1
                        continue
                    faces.append(np.load(self._resolve(data_dir, row["facenet_feats_path"])).astype(np.float32).ravel())
                    voices.append(np.load(vp).astype(np.float32).ravel())
                    langs.append(lang)
                    ids.append(int(float(row["label"])))
        if not faces:
            raise RuntimeError(f"no rows loaded from {csv_paths}")
        self.n_skipped = skipped
        self.faces = np.stack(faces)
        self.voices = np.stack(voices)
        self.languages = np.asarray(langs, np.int64)
        self.identities = np.asarray(ids, np.int64)

    @staticmethod
    def _resolve(data_dir, p):
        p = p.replace("\\", "/")
        p = p[2:] if p.startswith("./") else p
        return os.path.join(data_dir, p)

    @classmethod
    def _voice_path(cls, data_dir, row, feat_dir):
        # default ECAPA uses the CSV column; any other encoder mirrors the
        # audio path under data/<feat_dir>/ ( ./v3/voices/.../x.wav -> .../x.npy )
        if feat_dir == "ecappafeats":
            return cls._resolve(data_dir, row["ecappa_feats_path"])
        rel = row["audio_path"].replace("\\", "/")
        rel = rel[2:] if rel.startswith("./") else rel
        return os.path.join(data_dir, feat_dir, os.path.splitext(rel)[0] + ".npy")

    def __len__(self):
        return len(self.identities)

    def __getitem__(self, i):
        return (torch.from_numpy(self.faces[i]), torch.from_numpy(self.voices[i]),
                int(self.languages[i]), int(self.identities[i]))


def tracker(cfg, split, lang=None):
    pat = f"v3_{split}_{lang}.csv" if lang else f"v3_{split}_*.csv"
    paths = sorted(glob.glob(os.path.join(cfg.data_dir, "feature_tracker", pat)))
    if not paths:
        raise FileNotFoundError(f"no CSVs matching {pat}")
    return paths


def loader(ds, cfg, shuffle):
    # drop_last on training loaders so BatchNorm never sees a size-1 batch
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=0, drop_last=shuffle)


def augment(x, noise=0.10, drop=0.10):
    """Scale-relative embedding augmentation (train only)."""
    scale = x.std(dim=-1, keepdim=True)
    x = x + torch.randn_like(x) * noise * scale
    keep = (torch.rand_like(x) > drop).float()
    return x * keep / (1.0 - drop)


def report_p3p6(train_fn, eval_fn, cfg, seeds=(42, 1, 7), device="cpu"):
    """Train per language direction, score P3--P6, and print the table.

    train_fn(cfg, train_csvs, device) -> model
    eval_fn(cfg, model, lang, device) -> {"both": acc, "voice": acc}
    """
    dirs = [("English", "German"), ("German", "English")]
    agg = {p: [] for p in ["P3", "P4", "P5", "P6"]}
    per = {}
    for trL, teL in dirs:
        d = {p: [] for p in agg}
        for s in seeds:
            c = replace(cfg, seed=s)
            m = train_fn(c, tracker(c, "train", trL), device)
            same, other = eval_fn(c, m, trL, device), eval_fn(c, m, teL, device)
            d["P3"].append(same["both"]);  d["P4"].append(same["voice"])
            d["P5"].append(other["both"]); d["P6"].append(other["voice"])
        per[(trL, teL)] = {p: float(np.mean(d[p])) for p in d}
        for p in agg:
            agg[p] += d[p]

    print(f"{'direction':<26}{'P3':>8}{'P4':>8}{'P5':>8}{'P6':>8}")
    for (trL, teL), v in per.items():
        tag = f"train {trL[:2]} (P5/6={teL[:2]})"
        print(f"{tag:<26}" + "".join(f"{v[p]:>8.3f}" for p in ['P3', 'P4', 'P5', 'P6']))
    print("-" * 58)
    mr = {p: float(np.mean(agg[p])) for p in agg}
    print(f"{'average':<26}" + "".join(f"{mr[p]:>8.3f}" for p in ['P3', 'P4', 'P5', 'P6']))
    print(f"{'mean(P3..P6)':<26}{np.mean(list(mr.values())):>8.3f}")
    return per, mr


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
