#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIFAR-100 baseline comparison for teacher-relative collapse diagnostics.

Baselines:
  vanilla / beta / kl_anneal / freebits / gmmvae / vqvae

What it reports:
  - reconstruction / KL / PSNR
  - active units
  - linear probe
  - teacher-relative post-hoc diagnostics using a fixed TeacherModel:
      teacher_I_current, align_raw, G_tau, student_mi_raw, balance
  - optional post-hoc z-only student-head fitting after backbone training

This is NOT a SOTA benchmark script. It is designed to answer:
  Do common anti-collapse baselines naturally produce the same teacher-relative
  certificate / rescue story as our method?
"""

import argparse
import json
import math
import os
import pickle
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

try:
    from torchvision import datasets, transforms
except Exception as e:
    raise RuntimeError("torchvision is required for CIFAR-100 loading") from e

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Compatibility classes for unpickling teacher_gmm.pkl from the original script.
# -----------------------------------------------------------------------------

@dataclass
class TeacherSelection:
    run: int = 0
    random_state: int = 0
    I_T: float = 0.0
    mean_margin: float = 0.0
    high_margin_frac: float = 0.0
    hard_balance_kl: float = 0.0
    min_component_mass: float = 0.0
    soft_usage_kl: float = 0.0
    val_ll: float = 0.0
    feasible: bool = False
    score: float = 0.0
    hard_counts: List[float] = None
    tau: float = 1.0
    pca_dim: int = 0
    reg_covar: float = 1e-4


class TeacherModel:
    def __init__(self, scaler: StandardScaler, pca: Optional[PCA], gmm: GaussianMixture,
                 tau: float, selection: TeacherSelection):
        self.scaler = scaler
        self.pca = pca
        self.gmm = gmm
        self.tau = tau
        self.selection = selection

    def transform(self, mu_np: np.ndarray) -> np.ndarray:
        x = self.scaler.transform(mu_np)
        if self.pca is not None:
            x = self.pca.transform(x)
        return x

    def probs_from_mu(self, mu_np: np.ndarray) -> np.ndarray:
        feats = self.transform(mu_np)
        log_resp = self.gmm._estimate_weighted_log_prob(feats)
        log_resp = log_resp - log_resp.max(axis=1, keepdims=True)
        log_resp = log_resp / max(float(self.tau), 1e-6)
        resp = np.exp(log_resp)
        resp /= resp.sum(axis=1, keepdims=True)
        return resp

    def I_T_on_mu(self, mu_np: np.ndarray) -> float:
        probs = self.probs_from_mu(mu_np)
        mean_p = probs.mean(axis=0, keepdims=True)
        p = np.clip(probs, 1e-12, 1.0)
        q = np.clip(mean_p, 1e-12, 1.0)
        return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1)))


def _selection_from_any(x) -> TeacherSelection:
    if isinstance(x, TeacherSelection):
        return x
    if isinstance(x, dict):
        allowed = TeacherSelection.__dataclass_fields__.keys()
        kwargs = {k: x.get(k) for k in allowed if k in x}
        return TeacherSelection(**kwargs)
    return TeacherSelection()

def _teacher_from_any(obj) -> TeacherModel:
    # Case 1: already compatible
    if hasattr(obj, "probs_from_mu") and hasattr(obj, "I_T_on_mu"):
        return obj

    # Case 2: saved as dict
    if isinstance(obj, dict):
        scaler = obj.get("scaler", None)
        pca = obj.get("pca", None)
        gmm = obj.get("gmm", None)
        tau = obj.get("tau", obj.get("teacher_tau", 1.0))
        selection = obj.get("selection", obj.get("teacher_selection", {}))

        if scaler is None and "teacher" in obj:
            return _teacher_from_any(obj["teacher"])

        if scaler is None or gmm is None:
            raise ValueError(f"Teacher dict missing required keys. Available keys: {sorted(obj.keys())}")

        return TeacherModel(
            scaler=scaler,
            pca=pca,
            gmm=gmm,
            tau=float(tau),
            selection=_selection_from_any(selection),
        )

    raise TypeError(f"Unsupported teacher object type: {type(obj)}")

def load_teacher(assets_dir: Path) -> TeacherModel:
    for name in ["teacher_gmm.pkl", "best_teacher_gmm.pkl"]:
        p = assets_dir / name
        if p.exists():
            with open(p, "rb") as f:
                obj = pickle.load(f)
            return _teacher_from_any(obj)
    raise FileNotFoundError(f"No teacher_gmm.pkl or best_teacher_gmm.pkl under {assets_dir}")


# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kl_cat(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (p.log() - q.log())).sum(dim=1)


def balance_kl(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean_p = probs.mean(dim=0).clamp_min(eps)
    k = mean_p.numel()
    u = torch.full_like(mean_p, 1.0 / k)
    return (mean_p * (mean_p.log() - u.log())).sum()


def kl_z_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu * mu - 1.0 - logvar, dim=1))


def kl_z_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    # returns mean KL per dim: [D]
    return 0.5 * torch.mean(torch.exp(logvar) + mu * mu - 1.0 - logvar, dim=0)


def recon_mse_loss(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(torch.sigmoid(logits), x, reduction="mean")


def psnr_from_mse(mse: float) -> float:
    return float(10.0 * math.log10(1.0 / max(mse, 1e-8)))


def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.int32, np.int64)):
        return int(x)
    return x


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def build_cifar100_loaders(args):
    tfm = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.CIFAR100(root=args.data_root, train=True, download=True, transform=tfm)
    test_ds = datasets.CIFAR100(root=args.data_root, train=False, download=True, transform=tfm)

    if args.train_max > 0 and args.train_max < len(train_ds):
        idx = np.random.RandomState(args.seed).choice(len(train_ds), size=args.train_max, replace=False)
        train_ds = Subset(train_ds, idx.tolist())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=args.pin_memory, drop_last=False)
    eval_train_loader = DataLoader(train_ds, batch_size=args.eval_batch_size, shuffle=False,
                                   num_workers=args.num_workers, pin_memory=args.pin_memory, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=args.pin_memory, drop_last=False)
    return train_loader, eval_train_loader, test_loader


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

class ConvVAE32(nn.Module):
    def __init__(self, latent_dim=64, base_channels=64, teacher_k=100):
        super().__init__()
        c = base_channels
        self.latent_dim = latent_dim
        self.teacher_k = teacher_k
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, 4, 2, 1), nn.ReLU(inplace=True),      # 32 -> 16
            nn.Conv2d(c, c*2, 4, 2, 1), nn.ReLU(inplace=True),    # 16 -> 8
            nn.Conv2d(c*2, c*4, 4, 2, 1), nn.ReLU(inplace=True),  # 8 -> 4
        )
        flat = c * 4 * 4 * 4
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c*4, c*2, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c*2, c, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, 3, 4, 2, 1),
        )
        self.student_head = nn.Linear(latent_dim, teacher_k)

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        h = self.fc_dec(z).view(z.size(0), -1, 4, 4)
        return self.decoder(h)

    def student_probs(self, mu):
        return F.softmax(self.student_head(mu), dim=1)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar, self.student_probs(mu)


class MinimalGMVAE(ConvVAE32):
    def __init__(self, latent_dim=64, base_channels=64, teacher_k=100):
        super().__init__(latent_dim, base_channels, teacher_k)
        self.prior_logits = nn.Parameter(torch.zeros(teacher_k))
        self.prior_mu = nn.Parameter(torch.randn(teacher_k, latent_dim) * 0.05)
        self.prior_logvar = nn.Parameter(torch.zeros(teacher_k, latent_dim))

    def q_c(self, mu):
        return F.softmax(self.student_head(mu), dim=1)

    def mixture_kl(self, mu, logvar):
        # KL(q(z|x)||p(z|c)) for each c, then expectation under q(c|x)
        qc = self.q_c(mu).clamp_min(1e-8)  # [B,K]
        prior_logpi = F.log_softmax(self.prior_logits, dim=0).view(1, -1)
        q_log = qc.log()
        kl_c = (qc * (q_log - prior_logpi)).sum(dim=1).mean()

        # [B,1,D] against [1,K,D]
        mu_q = mu[:, None, :]
        logvar_q = logvar[:, None, :]
        mu_p = self.prior_mu[None, :, :]
        logvar_p = self.prior_logvar[None, :, :]
        var_q = torch.exp(logvar_q)
        var_p = torch.exp(logvar_p)
        kl_z_c = 0.5 * torch.sum(
            logvar_p - logvar_q + (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0,
            dim=2,
        )  # [B,K]
        kl_z = (qc * kl_z_c).sum(dim=1).mean()
        return kl_z, kl_c, qc


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings=100, embedding_dim=64, commitment=0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment = commitment
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z_e):
        # z_e: [B,D]
        z = z_e.view(-1, self.embedding_dim)
        dist = (z.pow(2).sum(1, keepdim=True)
                - 2 * z @ self.embedding.weight.t()
                + self.embedding.weight.pow(2).sum(1))
        idx = dist.argmin(dim=1)
        z_q = self.embedding(idx).view_as(z_e)
        loss = F.mse_loss(z_q.detach(), z_e) + self.commitment * F.mse_loss(z_q, z_e.detach())
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, loss, idx


class SimpleVQVAE(nn.Module):
    def __init__(self, latent_dim=64, base_channels=64, teacher_k=100, n_codes=100):
        super().__init__()
        self.backbone = ConvVAE32(latent_dim, base_channels, teacher_k)
        self.vq = VectorQuantizer(n_codes, latent_dim)
        self.student_head = nn.Linear(latent_dim, teacher_k)
        self.latent_dim = latent_dim
        self.teacher_k = teacher_k

    def encode(self, x):
        mu, logvar = self.backbone.encode(x)
        return mu, logvar

    def decode(self, z):
        return self.backbone.decode(z)

    def student_probs(self, mu):
        return F.softmax(self.student_head(mu), dim=1)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z_q, vq_loss, idx = self.vq(mu)
        logits = self.decode(z_q)
        return logits, mu, logvar, self.student_probs(mu), vq_loss, idx


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def teacher_probs_tensor(teacher: TeacherModel, mu: torch.Tensor, device: torch.device):
    probs = teacher.probs_from_mu(mu.detach().cpu().numpy())
    return torch.from_numpy(probs).float().to(device)


def gather_mu_labels(model, loader, device, max_items=None, is_vq=False):
    model.eval()
    mus, labels = [], []
    n = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            mu, _ = model.encode(x)
            mus.append(mu.cpu().numpy())
            labels.append(np.asarray(y))
            n += x.size(0)
            if max_items and n >= max_items:
                break
    mu = np.concatenate(mus, axis=0)
    y = np.concatenate(labels, axis=0)
    if max_items:
        mu, y = mu[:max_items], y[:max_items]
    return mu, y


def evaluate_teacher_relative(model, teacher, loader, device, safe_tau=0.1, max_items=4096):
    model.eval()
    mu_np, _ = gather_mu_labels(model, loader, device, max_items=max_items)
    t_probs = teacher.probs_from_mu(mu_np)
    teacher_I = teacher.I_T_on_mu(mu_np)
    student_probs = []
    n = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            mu, _ = model.encode(x)
            student_probs.append(model.student_probs(mu).detach().cpu().numpy())
            n += x.size(0)
            if n >= len(mu_np):
                break
    s_probs = np.concatenate(student_probs, axis=0)[:len(mu_np)]
    t = np.clip(t_probs, 1e-12, 1.0)
    s = np.clip(s_probs, 1e-12, 1.0)
    align = float(np.mean(np.sum(t * (np.log(t) - np.log(s)), axis=1)))
    mean_s = np.clip(s.mean(axis=0, keepdims=True), 1e-12, 1.0)
    mi_s = float(np.mean(np.sum(s * (np.log(s) - np.log(mean_s)), axis=1)))
    k = s.shape[1]
    balance = float(np.sum(mean_s * (np.log(mean_s) - np.log(1.0 / k))))
    return {
        "teacher_I_current": teacher_I,
        "align_raw": align,
        "margin_raw": teacher_I - align,
        "margin_tau_raw": teacher_I - align - safe_tau,
        "student_mi_raw": mi_s,
        "balance": balance,
    }


def compute_probe(model, train_loader, test_loader, device, train_max, test_max, max_iter):
    train_mu, train_y = gather_mu_labels(model, train_loader, device, max_items=train_max)
    test_mu, test_y = gather_mu_labels(model, test_loader, device, max_items=test_max)
    clf = LogisticRegression(max_iter=max_iter, n_jobs=1, verbose=0)
    clf.fit(train_mu, train_y)
    return float(clf.score(test_mu, test_y))


def active_units(model, loader, device, max_items=4096, threshold=1e-2):
    mu, _ = gather_mu_labels(model, loader, device, max_items=max_items)
    v = mu.var(axis=0)
    return int((v > threshold).sum()), float(v.mean())


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def train_posthoc_head(model, teacher, loader, device, epochs, lr=1e-3):
    if epochs <= 0:
        return
    for p in model.parameters():
        p.requires_grad = False
    for p in model.student_head.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.student_head.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        total = 0.0
        nb = 0
        model.train()
        for x, _ in loader:
            x = x.to(device)
            with torch.no_grad():
                mu, _ = model.encode(x)
                t_probs = teacher_probs_tensor(teacher, mu, device)
            s_probs = model.student_probs(mu)
            loss = kl_cat(t_probs, s_probs).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item())
            nb += 1
        print(f"[posthoc_head] epoch={ep:03d} align={total/max(nb,1):.4f}")
    for p in model.parameters():
        p.requires_grad = True


def run_one(args):
    set_seed(args.seed)
    device = get_device(args.device)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    teacher = load_teacher(Path(args.assets_dir)) if args.assets_dir else None
    train_loader, eval_train_loader, test_loader = build_cifar100_loaders(args)

    if args.variant == "gmmvae":
        model = MinimalGMVAE(args.latent_dim, args.base_channels, args.teacher_k).to(device)
    elif args.variant == "vqvae":
        model = SimpleVQVAE(args.latent_dim, args.base_channels, args.teacher_k, n_codes=args.teacher_k).to(device)
    else:
        model = ConvVAE32(args.latent_dim, args.base_channels, args.teacher_k).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    hist = {k: [] for k in ["epoch", "loss", "recon", "kl_z", "extra", "psnr", "teacher_I_current", "align_raw", "Gtau", "student_mi_raw"]}

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "recon": 0.0, "kl_z": 0.0, "extra": 0.0}
        nb = 0
        for x, _ in train_loader:
            x = x.to(device)
            if args.variant == "vqvae":
                logits, mu, logvar, s_probs, vq_loss, idx = model(x)
                recon = recon_mse_loss(logits, x)
                loss = recon + args.vq_weight * vq_loss
                kl = torch.tensor(0.0, device=device)
                extra = vq_loss
            else:
                logits, mu, logvar, s_probs = model(x)
                recon = recon_mse_loss(logits, x)
                if args.variant == "freebits":
                    kl_dim = kl_z_per_dim(mu, logvar)
                    kl = torch.clamp(kl_dim, min=args.free_bits).sum()
                elif args.variant == "gmmvae":
                    kl_z_mix, kl_c, qc = model.mixture_kl(mu, logvar)
                    kl = kl_z_mix + args.cat_kl_weight * kl_c
                else:
                    kl = kl_z_loss(mu, logvar)

                if args.variant == "kl_anneal":
                    beta = args.beta_kl * min(1.0, epoch / max(args.anneal_epochs, 1))
                elif args.variant == "vanilla":
                    beta = args.beta_kl
                elif args.variant == "beta":
                    beta = args.beta_kl
                elif args.variant == "freebits":
                    beta = args.beta_kl
                elif args.variant == "gmmvae":
                    beta = args.beta_kl
                else:
                    beta = args.beta_kl
                loss = recon + beta * kl
                extra = torch.tensor(0.0, device=device)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums["loss"] += float(loss.item())
            sums["recon"] += float(recon.item())
            sums["kl_z"] += float(kl.item())
            sums["extra"] += float(extra.item())
            nb += 1

        avg_recon = sums["recon"] / max(nb, 1)
        if teacher is not None:
            m = evaluate_teacher_relative(model, teacher, eval_train_loader, device, safe_tau=args.safe_tau, max_items=args.eval_metrics_max)
        else:
            m = {"teacher_I_current": float("nan"), "align_raw": float("nan"), "margin_tau_raw": float("nan"), "student_mi_raw": float("nan")}

        hist["epoch"].append(epoch)
        hist["loss"].append(sums["loss"] / max(nb, 1))
        hist["recon"].append(avg_recon)
        hist["kl_z"].append(sums["kl_z"] / max(nb, 1))
        hist["extra"].append(sums["extra"] / max(nb, 1))
        hist["psnr"].append(psnr_from_mse(avg_recon))
        hist["teacher_I_current"].append(m["teacher_I_current"])
        hist["align_raw"].append(m["align_raw"])
        hist["Gtau"].append(m["margin_tau_raw"])
        hist["student_mi_raw"].append(m["student_mi_raw"])

        print(f"[baseline/{args.variant}] epoch={epoch:03d} loss={hist['loss'][-1]:.4f} recon={avg_recon:.4f} kl={hist['kl_z'][-1]:.4f} I_Tcur={m['teacher_I_current']:.4f} align={m['align_raw']:.4f} Gtau={m['margin_tau_raw']:.4f} mi={m['student_mi_raw']:.4f}")
        torch.save({"model": model.state_dict(), "variant": args.variant, "epoch": epoch}, outdir / "checkpoint_last.pt")

    raw_metrics = evaluate_teacher_relative(model, teacher, eval_train_loader, device, safe_tau=args.safe_tau, max_items=args.eval_metrics_max) if teacher else {}

    posthoc_metrics = None
    if teacher is not None and args.posthoc_head_epochs > 0:
        train_posthoc_head(model, teacher, eval_train_loader, device, epochs=args.posthoc_head_epochs, lr=args.posthoc_lr)
        posthoc_metrics = evaluate_teacher_relative(model, teacher, eval_train_loader, device, safe_tau=args.safe_tau, max_items=args.eval_metrics_max)

    probe = compute_probe(model, eval_train_loader, test_loader, device, args.probe_train_max, args.probe_test_max, args.probe_max_iter)
    au, mu_var = active_units(model, eval_train_loader, device, max_items=args.eval_metrics_max)

    summary = {
        "dataset": "cifar100",
        "variant": args.variant,
        "config": vars(args),
        "raw_teacher_diagnostic": raw_metrics,
        "posthoc_teacher_diagnostic": posthoc_metrics,
        "final_psnr": hist["psnr"][-1],
        "final_recon": hist["recon"][-1],
        "final_kl_or_latent_penalty": hist["kl_z"][-1],
        "linear_probe": probe,
        "active_units": au,
        "mu_var_mean": mu_var,
    }
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(outdir / "history.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(hist), f, indent=2)

    # plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(hist["epoch"], hist["loss"], label="loss")
    axes[0].plot(hist["epoch"], hist["recon"], label="recon")
    axes[0].legend(); axes[0].set_title("loss")
    axes[1].plot(hist["epoch"], hist["Gtau"], label="Gtau")
    axes[1].axhline(0, color="black", lw=1)
    axes[1].legend(); axes[1].set_title("teacher diagnostic")
    axes[2].plot(hist["epoch"], hist["student_mi_raw"], label="student MI")
    axes[2].legend(); axes[2].set_title("student MI")
    plt.tight_layout(); plt.savefig(outdir / "metrics.png", dpi=180); plt.close(fig)

    print(json.dumps(to_jsonable(summary), indent=2))
    return summary


# -----------------------------------------------------------------------------
# Summarize many runs
# -----------------------------------------------------------------------------

def summarize_dir(base_dir: Path):
    rows = []
    for p in sorted(base_dir.rglob("summary.json")):
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        raw = s.get("raw_teacher_diagnostic") or {}
        post = s.get("posthoc_teacher_diagnostic") or {}
        rows.append({
            "path": str(p),
            "variant": s.get("variant", p.parent.name),
            "raw_Gtau": raw.get("margin_tau_raw"),
            "raw_MI": raw.get("student_mi_raw"),
            "posthoc_Gtau": post.get("margin_tau_raw") if post else None,
            "posthoc_MI": post.get("student_mi_raw") if post else None,
            "probe": s.get("linear_probe"),
            "psnr": s.get("final_psnr"),
            "active_units": s.get("active_units"),
        })
    with open(base_dir / "baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    lines = []
    lines.append("Variant & Raw $G_\\tau$ & Posthoc $G_\\tau$ & Posthoc MI & Probe & PSNR & Active units \\\\")
    lines.append("\\midrule")
    for r in rows:
        def fmt(x):
            return "--" if x is None else f"{float(x):.4f}"
        lines.append(f"{r['variant']} & {fmt(r['raw_Gtau'])} & {fmt(r['posthoc_Gtau'])} & {fmt(r['posthoc_MI'])} & {fmt(r['probe'])} & {fmt(r['psnr'])} & {r['active_units']} \\")
    tex = "\n".join(lines)
    with open(base_dir / "baseline_table_rows.tex", "w", encoding="utf-8") as f:
        f.write(tex + "\n")
    print(tex)
    print(f"saved: {base_dir/'baseline_summary.json'}")
    print(f"saved: {base_dir/'baseline_table_rows.tex'}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["run", "summarize"], required=True)
    p.add_argument("--variant", choices=["vanilla", "beta", "kl_anneal", "freebits", "gmmvae", "vqvae"], default="beta")
    p.add_argument("--assets-dir", type=str, default="")
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--train-max", type=int, default=0, help="0 means full train set")
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--teacher-k", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta-kl", type=float, default=1e-4)
    p.add_argument("--free-bits", type=float, default=0.03)
    p.add_argument("--anneal-epochs", type=int, default=10)
    p.add_argument("--cat-kl-weight", type=float, default=1.0)
    p.add_argument("--vq-weight", type=float, default=1.0)
    p.add_argument("--safe-tau", type=float, default=0.1)
    p.add_argument("--eval-metrics-max", type=int, default=4096)
    p.add_argument("--probe-train-max", type=int, default=10000)
    p.add_argument("--probe-test-max", type=int, default=5000)
    p.add_argument("--probe-max-iter", type=int, default=3000)
    p.add_argument("--posthoc-head-epochs", type=int, default=5)
    p.add_argument("--posthoc-lr", type=float, default=1e-3)
    return p


def main():
    args = build_parser().parse_args()
    if args.phase == "summarize":
        summarize_dir(Path(args.outdir))
    else:
        run_one(args)


if __name__ == "__main__":
    main()
