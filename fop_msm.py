"""
Approach 2 -- FOP + MSM (alignment, no imputation).  [proposed / best]

Two FOP branches embed face/voice into a shared 128-D space; an orthogonal
projection loss aligns same-identity pairs and separates different ones; a
fixed maximum-separation matrix (MSM) head classifies. Cross-entropy is applied
per modality, so each branch alone identifies the speaker. A missing modality
is handled WITHOUT generation: audio-only uses the voice branch directly;
both-modalities averages the two aligned embeddings.

Run:  python fop_msm.py      (prints the P3--P6 table)
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import (Config, RealEmbDataset, tracker, loader, report_p3p6, set_seed)

ALPHA = 1.0        # weight on the orthogonal projection loss
EPOCHS = 50


# ---------------------------------------------------------------- model
def _fop_block(f_in, f_out):
    return nn.Sequential(nn.Linear(f_in, f_out), nn.BatchNorm1d(f_out),
                         nn.ReLU(inplace=True), nn.Dropout(0.5))


class FOPBranch(nn.Module):
    """FOP block, then a clean embedding (Linear+BN, no terminal ReLU/L2-norm --
    the faithful ReLU->L2-norm ending collapses test accuracy)."""
    def __init__(self, in_dim, dim=128):
        super().__init__()
        self.fc1 = _fop_block(in_dim, dim)
        self.fc2 = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim))

    def forward(self, x):
        return self.fc2(self.fc1(x))


class MSMHead(nn.Module):
    """Fixed maximum-separation matrix classifier: logits = P . proj(x), where
    P's C columns are a regular simplex (pairwise cosine -1/(C-1)). Plain dot
    product, no normalization -- magnitude is preserved."""
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.proj = nn.Linear(in_dim, n_classes - 1)
        self.register_buffer("P", self._simplex(n_classes))     # (C-1, C), fixed

    @staticmethod
    def _simplex(C):
        P = torch.tensor([[1.0, -1.0]])
        for ns in range(3, C + 1):
            k = ns - 1
            top = torch.cat([torch.ones(1, 1), (-1.0 / k) * torch.ones(1, k)], 1)
            bot = torch.cat([torch.zeros(k - 1, 1), math.sqrt(1 - 1 / k**2) * P], 1)
            P = torch.cat([top, bot], 0)
        return P

    def forward(self, x):
        return self.proj(x) @ self.P


class FOPMSM(nn.Module):
    def __init__(self, face_dim, voice_dim, n_class, dim=128):
        super().__init__()
        self.face_branch = FOPBranch(face_dim, dim)
        self.voice_branch = FOPBranch(voice_dim, dim)
        self.head = MSMHead(dim, n_class)

    def embed(self, face, voice):
        return self.face_branch(face), self.voice_branch(voice)

    def classify(self, m_f, m_v, face, voice):
        ef, ev = self.embed(face, voice)
        if m_f and m_v:
            m = 0.5 * (ef + ev)          # fuse present modalities
        elif m_v:
            m = ev                        # audio-only -> voice branch (no imputation)
        else:
            m = ef
        return self.head(m)


def opl_loss(feats, labels, gamma=0.7):
    """FOP orthogonal projection loss."""
    feats = F.normalize(feats, dim=1)
    labels = labels[:, None]
    mask = labels.eq(labels.t())
    eye = torch.eye(mask.size(0), dtype=torch.bool, device=feats.device)
    pos = (mask & ~eye).float()
    neg = (~mask).float()
    dot = feats @ feats.t()
    p = (pos * dot).sum() / (pos.sum() + 1e-6)
    n = (neg * dot).abs().sum() / (neg.sum() + 1e-6)
    return (1.0 - p) + gamma * n


# ---------------------------------------------------------------- train / eval
def train_fn(cfg, train_csvs, device="cpu"):
    set_seed(cfg.seed)
    ds = RealEmbDataset(train_csvs, cfg.data_dir, cfg.voice_feat_dir)
    ld = loader(ds, cfg, True)
    model = FOPMSM(ds.faces.shape[1], ds.voices.shape[1], cfg.n_identities).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    ce = nn.CrossEntropyLoss()
    model.train()
    for _ in range(EPOCHS):
        for face, voice, _lang, y in ld:
            face, voice, y = face.to(device), voice.to(device), y.to(device)
            ef, ev = model.embed(face, voice)
            L = ce(model.head(ef), y) + ce(model.head(ev), y)          # per-modality CE
            emb = torch.cat([ef, ev], 0); lab = torch.cat([y, y], 0)
            loss = L + ALPHA * opl_loss(emb, lab)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def eval_fn(cfg, model, lang, device="cpu"):
    ld = loader(RealEmbDataset(tracker(cfg, "test", lang), cfg.data_dir, cfg.voice_feat_dir), cfg, False)
    model.eval()
    out = {}
    for name, (mf, mv) in {"both": (1, 1), "voice": (0, 1)}.items():
        correct = total = 0
        for face, voice, _l, y in ld:
            preds = model.classify(mf, mv, face.to(device), voice.to(device)).argmax(-1)
            correct += (preds == y.to(device)).sum().item(); total += y.size(0)
        out[name] = correct / total
    return out


if __name__ == "__main__":
    import argparse
    from dataclasses import replace
    ap = argparse.ArgumentParser(description="FOP + MSM (no imputation)")
    ap.add_argument("--voice-feat-dir", default="ecappafeats",
                    help="voice feature set under data/ (ecappafeats | campplusfeats | ...)")
    ap.add_argument("--seeds", default="42,1,7", help="comma-separated seeds")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))
    print(f"Approach 2 -- FOP + MSM (no imputation) "
          f"(voice={args.voice_feat_dir}, seeds={list(seeds)})\n")
    report_p3p6(train_fn, eval_fn, replace(Config(), voice_feat_dir=args.voice_feat_dir), seeds=seeds)
