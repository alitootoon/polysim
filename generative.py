"""
Approach 1 -- Generative cross-modal imputation.

Two projection heads map face/voice to a shared 128-D space; two
language-conditioned generators hallucinate the missing modality; a gate keeps
the real embedding when present and the generated one when missing; the
completed pair is fused and classified. Trained with a three-phase curriculum
(reconstruction / cycle / contrastive generator losses, plus a gradient-reversal
language-invariance term). Missing modality = the generated embedding is used.

Run:  python generative.py      (prints the P3--P6 table)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import (Config, RealEmbDataset, tracker, loader, augment,
                  report_p3p6, set_seed)

# loss weights / schedule
ALPHA, BETA, GAMMA, DELTA, ETA = 0.10, 1.0, 0.5, 0.5, 0.10   # ortho, recon, cycle, contrast, lang
MARGIN, P_DROP = 0.20, 0.30
EPOCHS = {"A": 3, "B": 3, "C": 5}


# ---------------------------------------------------------------- model
class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=128):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return F.normalize(self.fc(x), dim=-1)


class CrossModalGenerator(nn.Module):
    def __init__(self, src_dim=128, lang_dim=32, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(src_dim + lang_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, out_dim))

    def forward(self, src, e):
        return F.normalize(self.net(torch.cat([src, e], -1)), dim=-1)


class MultimodalFusion(nn.Module):
    def __init__(self, joint=128, lang=32, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * joint + lang, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden))
        self.out_dim = hidden

    def forward(self, f, v, e):
        return self.net(torch.cat([f, v, e], -1))


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def grad_reverse(x, alpha=1.0):
    return _GradReverse.apply(x, alpha)


class LanguageDiscriminator(nn.Module):
    def __init__(self, joint=128, n_lang=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(joint, 64), nn.GELU(), nn.Linear(64, n_lang))

    def forward(self, v):
        return self.net(v)


class FaceVoiceMMModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.face_head = ProjectionHead(cfg.face_in_dim, cfg.joint_dim)
        self.voice_head = ProjectionHead(cfg.voice_in_dim, cfg.joint_dim)
        self.lang_emb = nn.Embedding(cfg.n_languages, cfg.lang_dim)
        self.G_v2f = CrossModalGenerator(cfg.joint_dim, cfg.lang_dim, out_dim=cfg.joint_dim)
        self.G_f2v = CrossModalGenerator(cfg.joint_dim, cfg.lang_dim, out_dim=cfg.joint_dim)
        self.fusion = MultimodalFusion(cfg.joint_dim, cfg.lang_dim)
        self.classifier = nn.Linear(self.fusion.out_dim, cfg.n_identities)
        self.lang_disc = LanguageDiscriminator(cfg.joint_dim, cfg.n_languages)

    def forward(self, face, voice, lang, m_f, m_v):
        f = self.face_head(face); v = self.voice_head(voice); e = self.lang_emb(lang)
        f_t = self.G_v2f(v, e); v_t = self.G_f2v(f, e)
        mf = m_f.unsqueeze(-1).float(); mv = m_v.unsqueeze(-1).float()
        f_hat = mf * f + (1 - mf) * f_t
        v_hat = mv * v + (1 - mv) * v_t
        logits = self.classifier(self.fusion(f_hat, v_hat, e))
        return dict(f=f, v=v, e=e, f_tilde=f_t, v_tilde=v_t,
                    f_hat=f_hat, v_hat=v_hat, logits=logits)


# ---------------------------------------------------------------- losses
def cos_loss(a, b):
    return (1 - F.cosine_similarity(a, b, dim=-1)).mean()


def triplet_cos(anchor, pos, neg, margin):
    return F.relu(margin + F.cosine_similarity(anchor, neg, dim=-1)
                  - F.cosine_similarity(anchor, pos, dim=-1)).mean()


def orthogonality_loss(f_hat, v_hat):
    sim = f_hat @ v_hat.T
    mask = ~torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
    return sim[mask].abs().mean()


# ---------------------------------------------------------------- train / eval
def _run_epoch(cfg, model, ld, opt, device, phase):
    model.train()
    for face, voice, lang, y in ld:
        face, voice = augment(face).to(device), augment(voice).to(device)
        lang, y = lang.to(device), y.to(device)
        B = face.size(0)
        if phase == "C":                                   # random modality dropout
            r = torch.rand(B, device=device); half = P_DROP / 2
            m_f = (~(r < half)).long()
            m_v = (~((r >= half) & (r < P_DROP))).long()
        else:
            m_f = torch.ones(B, dtype=torch.long, device=device); m_v = m_f.clone()

        out = model(face, voice, lang, m_f, m_v)
        loss = F.cross_entropy(out["logits"], y) \
            + ALPHA * orthogonality_loss(out["f_hat"], out["v_hat"]) \
            + ETA * F.cross_entropy(model.lang_disc(grad_reverse(out["v"])), lang)

        if phase in ("B", "C"):
            f, v, e = out["f"], out["v"], out["e"]
            ft, vt = out["f_tilde"], out["v_tilde"]
            L_rec = cos_loss(ft, f.detach()) + cos_loss(vt, v.detach())
            L_cyc = cos_loss(model.G_v2f(vt, e), f.detach()) + cos_loss(model.G_f2v(ft, e), v.detach())
            perm = torch.randperm(B, device=device)
            L_con = triplet_cos(ft, f.detach(), f.detach()[perm], MARGIN) \
                + triplet_cos(vt, v.detach(), v.detach()[perm], MARGIN)
            loss = loss + BETA * L_rec + GAMMA * L_cyc + DELTA * L_con

        opt.zero_grad(); loss.backward(); opt.step()


def train_fn(cfg, train_csvs, device="cpu"):
    set_seed(cfg.seed)
    ds = RealEmbDataset(train_csvs, cfg.data_dir, cfg.voice_feat_dir)
    cfg.voice_in_dim = ds.voices.shape[1]        # adapt to the voice encoder
    ld = loader(ds, cfg, True)
    model = FaceVoiceMMModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for phase, n in EPOCHS.items():
        for _ in range(n):
            _run_epoch(cfg, model, ld, opt, device, phase)
    return model


@torch.no_grad()
def eval_fn(cfg, model, lang, device="cpu"):
    ld = loader(RealEmbDataset(tracker(cfg, "test", lang), cfg.data_dir, cfg.voice_feat_dir), cfg, False)
    model.eval()
    out = {}
    for name, (mf, mv) in {"both": (1, 1), "voice": (0, 1)}.items():
        correct = total = 0
        for face, voice, lang_id, y in ld:
            B = face.size(0)
            m_f = torch.full((B,), mf, dtype=torch.long, device=device)
            m_v = torch.full((B,), mv, dtype=torch.long, device=device)
            preds = model(face.to(device), voice.to(device), lang_id.to(device),
                          m_f, m_v)["logits"].argmax(-1)
            correct += (preds == y.to(device)).sum().item(); total += B
        out[name] = correct / total
    return out


if __name__ == "__main__":
    import argparse
    from dataclasses import replace
    ap = argparse.ArgumentParser(description="Generative cross-modal imputation")
    ap.add_argument("--voice-feat-dir", default="ecappafeats",
                    help="voice feature set under data/ (ecappafeats | campplusfeats | ...)")
    ap.add_argument("--seeds", default="42,1,7", help="comma-separated seeds")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))
    print(f"Approach 1 -- Generative cross-modal imputation "
          f"(voice={args.voice_feat_dir}, seeds={list(seeds)})\n")
    report_p3p6(train_fn, eval_fn, replace(Config(), voice_feat_dir=args.voice_feat_dir), seeds=seeds)
