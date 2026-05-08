import argparse
import json
import math
import os
import pickle
import random
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------
# Repro + utils
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return obj


def kl_categorical(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (p.log() - q.log())).sum(dim=1)


def balance_kl(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean_p = probs.mean(dim=0).clamp_min(eps)
    k = mean_p.numel()
    uniform = torch.full_like(mean_p, 1.0 / k)
    return (mean_p * (mean_p.log() - uniform.log())).sum()


def entropy_categorical(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


# -----------------------------
# Tiny-ImageNet dataset
# -----------------------------

class TinyImageNetDataset(Dataset):
    def __init__(self, root: str, split: str = "train"):
        self.root = Path(root)
        self.split = split
        if not self.root.exists():
            raise FileNotFoundError(
                f"Tiny-ImageNet root not found: {self.root}. "
                "Expected extracted folder tiny-imagenet-200/."
            )
        wnids_path = self.root / "wnids.txt"
        if not wnids_path.exists():
            raise FileNotFoundError(f"Missing {wnids_path}")
        self.wnids = [x.strip() for x in wnids_path.read_text().splitlines() if x.strip()]
        self.class_to_idx = {wnid: i for i, wnid in enumerate(self.wnids)}
        self.samples: List[Tuple[Path, int]] = []

        if split == "train":
            for wnid in self.wnids:
                img_dir = self.root / "train" / wnid / "images"
                for img_path in sorted(img_dir.glob("*.JPEG")):
                    self.samples.append((img_path, self.class_to_idx[wnid]))
        elif split == "val":
            ann_path = self.root / "val" / "val_annotations.txt"
            ann = {}
            with open(ann_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        ann[parts[0]] = parts[1]
            img_dir = self.root / "val" / "images"
            for img_path in sorted(img_dir.glob("*.JPEG")):
                wnid = ann[img_path.name]
                self.samples.append((img_path, self.class_to_idx[wnid]))
        else:
            raise ValueError(f"Unsupported split: {split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr), label


# -----------------------------
# Model
# -----------------------------

class ConvVAE64(nn.Module):
    def __init__(self, latent_dim: int = 64, base_channels: int = 64, teacher_k: int = 200):
        super().__init__()
        c = base_channels
        self.latent_dim = latent_dim
        self.teacher_k = teacher_k

        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, 4, 2, 1), nn.ReLU(inplace=True),      # 64 -> 32
            nn.Conv2d(c, c * 2, 4, 2, 1), nn.ReLU(inplace=True),  # 32 -> 16
            nn.Conv2d(c * 2, c * 4, 4, 2, 1), nn.ReLU(inplace=True),  # 16 -> 8
            nn.Conv2d(c * 4, c * 8, 4, 2, 1), nn.ReLU(inplace=True),  # 8 -> 4
        )
        flat_dim = c * 8 * 4 * 4
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim + teacher_k, flat_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1), nn.ReLU(inplace=True),  # 4 -> 8
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1), nn.ReLU(inplace=True),  # 8 -> 16
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1), nn.ReLU(inplace=True),      # 16 -> 32
            nn.ConvTranspose2d(c, 3, 4, 2, 1),                                    # 32 -> 64
        )
        self.student_head = nn.Linear(latent_dim, teacher_k)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        h = h.flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(torch.cat([z, teacher_probs], dim=1))
        h = h.view(h.size(0), -1, 4, 4)
        return self.decoder(h)

    def student_probs(self, mu: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.student_head(mu), dim=1)

    def forward(self, x: torch.Tensor, teacher_probs: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_logits = self.decode(z, teacher_probs)
        student_probs = self.student_probs(mu)
        return recon_logits, mu, logvar, student_probs


# -----------------------------
# Teacher model
# -----------------------------

@dataclass
class TeacherSelection:
    run: int
    random_state: int
    I_T: float
    mean_margin: float
    high_margin_frac: float
    hard_balance_kl: float
    min_component_mass: float
    soft_usage_kl: float
    val_ll: float
    feasible: bool
    score: float
    hard_counts: List[float]
    tau: float
    pca_dim: int
    reg_covar: float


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
        log_resp = log_resp / max(self.tau, 1e-6)
        resp = np.exp(log_resp)
        resp /= resp.sum(axis=1, keepdims=True)
        return resp

    def I_T_on_mu(self, mu_np: np.ndarray) -> float:
        probs = self.probs_from_mu(mu_np)
        mean_p = probs.mean(axis=0, keepdims=True)
        return float(np.mean((probs * (np.log(np.clip(probs, 1e-12, 1.0)) - np.log(np.clip(mean_p, 1e-12, 1.0)))).sum(axis=1)))


def save_teacher(path: Path, teacher: TeacherModel) -> None:
    with open(path, "wb") as f:
        pickle.dump(teacher, f)


def load_teacher(path: Path) -> TeacherModel:
    with open(path, "rb") as f:
        return pickle.load(f)


# -----------------------------
# Dataloading / eval subsets
# -----------------------------


def build_tiny_loaders(args, train_subset_max: Optional[int] = None):
    train_ds = TinyImageNetDataset(args.tiny_root, split="train")
    val_ds = TinyImageNetDataset(args.tiny_root, split="val")

    if train_subset_max is not None and train_subset_max < len(train_ds):
        idx = np.random.RandomState(args.seed).choice(len(train_ds), size=train_subset_max, replace=False)
        train_ds = Subset(train_ds, idx.tolist())

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )
    eval_loader = DataLoader(
        train_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )
    return train_loader, eval_loader, val_loader, train_ds, val_ds


def gather_mu_and_labels(model: ConvVAE64, loader: DataLoader, device: torch.device, max_items: Optional[int] = None):
    model.eval()
    mus, labels = [], []
    with torch.no_grad():
        total = 0
        for x, y in loader:
            x = x.to(device)
            mu, _ = model.encode(x)
            mus.append(mu.cpu().numpy())
            labels.append(np.asarray(y))
            total += x.size(0)
            if max_items is not None and total >= max_items:
                break
    mu_np = np.concatenate(mus, axis=0)
    y_np = np.concatenate(labels, axis=0)
    if max_items is not None:
        mu_np = mu_np[:max_items]
        y_np = y_np[:max_items]
    return mu_np, y_np


# -----------------------------
# Teacher search
# -----------------------------


def teacher_metrics_from_probs(probs: np.ndarray, min_component_frac: float) -> Dict[str, float]:
    mean_p = probs.mean(axis=0)
    k = probs.shape[1]
    top2 = np.partition(probs, -2, axis=1)[:, -2:]
    top1_margin = top2[:, 1] - top2[:, 0]
    top1_margin = np.abs(top1_margin)
    hard = probs.argmax(axis=1)
    hard_counts = np.bincount(hard, minlength=k).astype(np.float64)
    hard_freq = hard_counts / hard_counts.sum()
    uniform = np.full(k, 1.0 / k, dtype=np.float64)
    hard_balance_kl = float(np.sum(np.clip(hard_freq, 1e-12, 1.0) * (np.log(np.clip(hard_freq, 1e-12, 1.0)) - np.log(uniform))))
    soft_balance_kl = float(np.sum(np.clip(mean_p, 1e-12, 1.0) * (np.log(np.clip(mean_p, 1e-12, 1.0)) - np.log(uniform))))
    min_component_mass = float(hard_freq.min())
    probs_clip = np.clip(probs, 1e-12, 1.0)
    mean_clip = np.clip(mean_p[None, :], 1e-12, 1.0)
    I_T = float(np.mean(np.sum(probs_clip * (np.log(probs_clip) - np.log(mean_clip)), axis=1)))
    feasible = min_component_mass >= min_component_frac
    return {
        "I_T": I_T,
        "mean_margin": float(np.mean(np.max(probs, axis=1) - np.partition(probs, -2, axis=1)[:, -2])),
        "high_margin_frac": float(np.mean((np.max(probs, axis=1) - np.partition(probs, -2, axis=1)[:, -2]) > 0.2)),
        "hard_balance_kl": hard_balance_kl,
        "soft_usage_kl": soft_balance_kl,
        "min_component_mass": min_component_mass,
        "hard_counts": hard_counts.tolist(),
        "feasible": feasible,
    }


def fit_teacher_search(mu_train: np.ndarray, mu_val: np.ndarray, args) -> TeacherModel:
    rng = np.random.RandomState(args.seed)
    tau_grid = [float(x) for x in args.teacher_tau_grid.split(",")]
    pca_grid = [int(x) for x in args.teacher_pca_grid.split(",")]
    reg_grid = [float(x) for x in args.teacher_reg_covar_grid.split(",")]

    best_teacher = None
    best_score = -1e18
    run_count = args.teacher_candidate_runs

    for run in range(run_count):
        random_state = int(rng.randint(0, 10_000))
        for tau in tau_grid:
            for pca_dim in pca_grid:
                for reg_covar in reg_grid:
                    scaler = StandardScaler(with_mean=True, with_std=True)
                    mu_train_sc = scaler.fit_transform(mu_train)
                    mu_val_sc = scaler.transform(mu_val)
                    pca = None
                    if pca_dim > 0 and pca_dim < mu_train_sc.shape[1]:
                        pca = PCA(n_components=pca_dim, whiten=args.teacher_whiten, random_state=random_state)
                        mu_train_feat = pca.fit_transform(mu_train_sc)
                        mu_val_feat = pca.transform(mu_val_sc)
                    else:
                        mu_train_feat = mu_train_sc
                        mu_val_feat = mu_val_sc

                    gmm = GaussianMixture(
                        n_components=args.teacher_k,
                        covariance_type=args.teacher_covariance_type,
                        reg_covar=reg_covar,
                        max_iter=args.teacher_max_iter,
                        n_init=args.teacher_n_init,
                        random_state=random_state,
                    )
                    gmm.fit(mu_train_feat)

                    log_resp = gmm._estimate_weighted_log_prob(mu_train_feat)
                    log_resp = log_resp - log_resp.max(axis=1, keepdims=True)
                    log_resp = log_resp / max(tau, 1e-6)
                    probs = np.exp(log_resp)
                    probs /= probs.sum(axis=1, keepdims=True)

                    metrics = teacher_metrics_from_probs(probs, args.teacher_min_component_frac)
                    val_ll = float(gmm.score(mu_val_feat))
                    score = (
                        args.teacher_selection_feasible_bonus * (1.0 if metrics["feasible"] else 0.0)
                        - args.teacher_selection_infeasible_penalty * (0.0 if metrics["feasible"] else 1.0)
                        + args.teacher_selection_ir_weight * metrics["I_T"]
                        + args.teacher_selection_margin_weight * metrics["mean_margin"]
                        - args.teacher_selection_balance_weight * metrics["hard_balance_kl"]
                        + args.teacher_selection_min_mass_weight * metrics["min_component_mass"]
                        + args.teacher_selection_valll_weight * val_ll
                    )
                    selection = TeacherSelection(
                        run=run,
                        random_state=random_state,
                        I_T=metrics["I_T"],
                        mean_margin=metrics["mean_margin"],
                        high_margin_frac=metrics["high_margin_frac"],
                        hard_balance_kl=metrics["hard_balance_kl"],
                        min_component_mass=metrics["min_component_mass"],
                        soft_usage_kl=metrics["soft_usage_kl"],
                        val_ll=val_ll,
                        feasible=bool(metrics["feasible"]),
                        score=float(score),
                        hard_counts=metrics["hard_counts"],
                        tau=float(tau),
                        pca_dim=int(pca_dim),
                        reg_covar=float(reg_covar),
                    )
                    teacher = TeacherModel(scaler=scaler, pca=pca, gmm=gmm, tau=tau, selection=selection)
                    if score > best_score:
                        best_score = score
                        best_teacher = teacher
    assert best_teacher is not None
    return best_teacher


# -----------------------------
# Shared-safe projection
# -----------------------------


def shared_safe_projection(raw_probs: torch.Tensor, teacher_probs: torch.Tensor, safe_tau: float,
                           safe_inner_steps: int, safe_lr: float, safe_bias_reg: float) -> Tuple[torch.Tensor, Dict[str, float]]:
    eps = 1e-8
    with torch.no_grad():
        mean_teacher = teacher_probs.mean(dim=0, keepdim=True)
        teacher_I = kl_categorical(teacher_probs, mean_teacher.expand_as(teacher_probs)).mean().item()
        align_raw = kl_categorical(teacher_probs, raw_probs).mean().item()
        g_tau = teacher_I - align_raw - safe_tau
    if g_tau >= 0.0:
        return raw_probs, {
            "proj_triggered": 0.0,
            "proj_feasible": 1.0,
            "safe_scale": 1.0,
            "safe_bias_norm": 0.0,
        }

    log_raw = raw_probs.clamp_min(eps).log().detach()
    bias = torch.zeros((1, raw_probs.size(1)), device=raw_probs.device, requires_grad=True)
    optimizer = torch.optim.Adam([bias], lr=safe_lr)
    best_probs = raw_probs.detach()
    best_obj = float("inf")
    best_stats = {"proj_triggered": 1.0, "proj_feasible": 0.0, "safe_scale": 1.0, "safe_bias_norm": 0.0}

    for _ in range(safe_inner_steps):
        used = F.softmax(log_raw + bias, dim=1)
        align = kl_categorical(teacher_probs, used).mean()
        mean_teacher = teacher_probs.mean(dim=0, keepdim=True)
        teacher_I = kl_categorical(teacher_probs, mean_teacher.expand_as(teacher_probs)).mean()
        margin = teacher_I - align - safe_tau
        penalty = F.relu(-margin)
        obj = align + 100.0 * penalty + safe_bias_reg * (bias ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        obj.backward()
        optimizer.step()

        if obj.item() < best_obj:
            best_obj = obj.item()
            best_probs = used.detach()
            best_stats = {
                "proj_triggered": 1.0,
                "proj_feasible": float(margin.item() >= 0),
                "safe_scale": 1.0,
                "safe_bias_norm": float(bias.detach().norm().item()),
            }
    return best_probs, best_stats


# -----------------------------
# Metrics / plotting / save
# -----------------------------


def compute_linear_probe(train_mu: np.ndarray, train_y: np.ndarray, val_mu: np.ndarray, val_y: np.ndarray, max_iter: int) -> float:
    clf = LogisticRegression(max_iter=max_iter, n_jobs=1, verbose=0)
    clf.fit(train_mu, train_y)
    return float(clf.score(val_mu, val_y))


def plot_history(history: Dict[str, List[float]], out_png: Path, title_prefix: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    epochs = history["epoch"]

    ax = axes[0]
    for key in ["loss", "recon", "kl_z"]:
        if key in history:
            ax.plot(epochs, history[key], label=key)
    ax.set_title(f"{title_prefix}: loss")
    ax.legend(loc="best")

    ax = axes[1]
    for key in ["align_raw", "align_used", "I_Tcur", "Gtau"]:
        if key in history:
            ax.plot(epochs, history[key], label=key)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title(f"{title_prefix}: theorem")
    ax.legend(loc="best")

    ax = axes[2]
    for key in ["student_mi_raw", "balance"]:
        if key in history:
            ax.plot(epochs, history[key], label=key)
    ax.set_title(f"{title_prefix}: student")
    ax.legend(loc="best")

    ax = axes[3]
    for key in ["psnr", "proj_triggered", "proj_feasible"]:
        if key in history:
            ax.plot(epochs, history[key], label=key)
    ax.set_title(f"{title_prefix}: safe")
    ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


# -----------------------------
# Training core
# -----------------------------


def recon_loss_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(logits)
    return F.mse_loss(pred, target, reduction="mean")


def kl_z_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu * mu - 1.0 - logvar, dim=1))


def teacher_probs_tensor(teacher: TeacherModel, mu: torch.Tensor, device: torch.device) -> torch.Tensor:
    probs = teacher.probs_from_mu(mu.detach().cpu().numpy())
    return torch.from_numpy(probs).float().to(device)


def evaluate_current_metrics(model: ConvVAE64, teacher: TeacherModel, loader: DataLoader, device: torch.device,
                             max_items: int = 4096) -> Dict[str, float]:
    model.eval()
    mu_all, labels = gather_mu_and_labels(model, loader, device, max_items=max_items)
    teacher_I_cur = teacher.I_T_on_mu(mu_all)
    probs_teacher = teacher.probs_from_mu(mu_all)
    with torch.no_grad():
        student_probs = []
        total = 0
        for x, _ in loader:
            x = x.to(device)
            mu, _ = model.encode(x)
            student_probs.append(model.student_probs(mu).cpu().numpy())
            total += x.size(0)
            if total >= max_items:
                break
    student_probs = np.concatenate(student_probs, axis=0)[: len(mu_all)]
    align_raw = float(np.mean(np.sum(probs_teacher * (np.log(np.clip(probs_teacher, 1e-12, 1.0)) - np.log(np.clip(student_probs, 1e-12, 1.0))), axis=1)))
    mean_student = student_probs.mean(axis=0, keepdims=True)
    student_mi = float(np.mean(np.sum(student_probs * (np.log(np.clip(student_probs, 1e-12, 1.0)) - np.log(np.clip(mean_student, 1e-12, 1.0))), axis=1)))
    balance = float(np.sum(np.clip(mean_student, 1e-12, 1.0) * (np.log(np.clip(mean_student, 1e-12, 1.0)) - np.log(1.0 / student_probs.shape[1]))))
    return {
        "teacher_I_current": teacher_I_cur,
        "align_raw": align_raw,
        "student_mi_raw": student_mi,
        "balance": balance,
    }


def maybe_freeze_encoder(model: ConvVAE64, freeze: bool) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = not freeze
    for p in model.fc_mu.parameters():
        p.requires_grad = not freeze
    for p in model.fc_logvar.parameters():
        p.requires_grad = not freeze


def warmup_train(model: ConvVAE64, train_loader: DataLoader, device: torch.device, args) -> None:
    if args.warmup_epochs <= 0:
        return
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    teacher_uniform = torch.full((args.batch_size, args.teacher_k), 1.0 / args.teacher_k, device=device)
    for epoch in range(1, args.warmup_epochs + 1):
        for x, _ in train_loader:
            x = x.to(device)
            tp = teacher_uniform[: x.size(0)]
            recon_logits, mu, logvar, student_probs = model(x, tp)


            anchor_loss = torch.tensor(0.0, device=device)
            if anchor_model is not None and getattr(args, "lambda_anchor", 0.0) > 0:
                with torch.no_grad():
                    # Match the main model forward signature.
                    if "teacher_probs" in locals():
                        anchor_out = anchor_model(x, teacher_probs)
                    elif "t_probs" in locals():
                        anchor_out = anchor_model(x, t_probs)
                    elif "q_teacher" in locals():
                        anchor_out = anchor_model(x, q_teacher)
                    else:
                        try:
                            anchor_out = anchor_model(x)
                        except TypeError as e:
                            raise RuntimeError("Anchor forward failed: cannot find teacher_probs/t_probs/q_teacher in local scope.") from e
                    mu0 = anchor_out[1] if isinstance(anchor_out, (tuple, list)) else anchor_out["mu"]
                anchor_loss = F.mse_loss(mu, mu0)
            recon = recon_loss_from_logits(recon_logits, x)
            kl = kl_z_loss(mu, logvar)
            loss = recon + args.beta_kl * kl + args.lambda_bal * balance_kl(student_probs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


def train_variant(args, assets_dir: Path, outdir: Path, variant: str) -> Dict:
    device = get_device()
    safe_mkdir(outdir)

    train_loader, eval_loader, val_loader, train_ds, val_ds = build_tiny_loaders(args)
    teacher = load_assets_teacher(assets_dir)
    base_state = load_assets_state(assets_dir)

    model = ConvVAE64(latent_dim=args.latent_dim, base_channels=args.base_channels, teacher_k=args.teacher_k).to(device)
    model.load_state_dict(base_state["model"])

    # Fixed-T0 teacher reference encoder.
    # For rescue, fixed_teacher_base.pt should point to the original search-time base.
    fixed_teacher_ref_model = None
    if getattr(args, "fixed_teacher_target", False):
        fixed_ref_path = assets_dir / "fixed_teacher_base.pt"
        if fixed_ref_path.exists():
            fixed_ref_state = torch.load(fixed_ref_path, map_location="cpu")
            print(f"[fixedT0] using fixed teacher base: {fixed_ref_path}")
        else:
            fixed_ref_state = base_state
            print("[fixedT0] using assets base_after_search.pt as fixed teacher base")
        fixed_teacher_ref_model = ConvVAE64(latent_dim=args.latent_dim, base_channels=args.base_channels, teacher_k=args.teacher_k).to(device)
        fixed_teacher_ref_model.load_state_dict(fixed_ref_state["model"])
        fixed_teacher_ref_model.eval()
        for pp in fixed_teacher_ref_model.parameters():
            pp.requires_grad_(False)

    # Optional frozen reference encoder for geometry anchoring.
    anchor_model = None
    if getattr(args, "lambda_anchor", 0.0) > 0:
        anchor_model = ConvVAE64(latent_dim=args.latent_dim, base_channels=args.base_channels, teacher_k=args.teacher_k).to(device)
        anchor_model.load_state_dict(base_state["model"])
        anchor_model.eval()
        for pp in anchor_model.parameters():
            pp.requires_grad_(False)
        print(f"[anchor] enabled lambda_anchor={args.lambda_anchor}")

    # Freeze encoder either for the whole run or for an initial staged period.
    initial_freeze = bool(args.freeze_encoder_all or args.freeze_encoder_epochs > 0)
    maybe_freeze_encoder(model, initial_freeze)
    print(f"[freeze] initial_freeze={initial_freeze} freeze_encoder_all={args.freeze_encoder_all} "
          f"freeze_encoder_epochs={args.freeze_encoder_epochs} lr={args.lr} unfreeze_lr={args.unfreeze_lr}")

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    history: Dict[str, List[float]] = {k: [] for k in [
        "epoch", "loss", "recon", "kl_z", "align_raw", "align_used", "I_Tcur", "Gtau",
        "student_mi_raw", "balance", "psnr", "proj_triggered", "proj_feasible"
    ]}

    min_margin_tau = 1e18
    title_name = f"tinyimagenet/{variant}"

    late_refine_start = int(args.train_epochs * max(0.0, 1.0 - args.late_refine_frac))

    for epoch in range(1, args.train_epochs + 1):
        # Staged unfreeze: keep teacher latent geometry fixed for early epochs,
        # then allow a low-LR encoder adaptation.
        if (not args.freeze_encoder_all) and args.freeze_encoder_epochs > 0 and epoch == args.freeze_encoder_epochs + 1:
            maybe_freeze_encoder(model, False)
            new_lr = args.unfreeze_lr if args.unfreeze_lr > 0 else args.lr
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=new_lr)
            print(f"[freeze] unfreezing encoder at epoch={epoch}, lr={new_lr}")

        model.train()
        epoch_stats = {k: 0.0 for k in ["loss", "recon", "kl_z", "align_raw", "align_used", "proj_triggered", "proj_feasible"]}
        num_batches = 0
        for x, _ in train_loader:
            x = x.to(device)
            mu, logvar = model.encode(x)
            t_probs = teacher_probs_tensor(teacher, mu, device)
            z = model.reparameterize(mu, logvar)
            raw_probs = model.student_probs(mu)

            used_probs = raw_probs
            proj_stats = {"proj_triggered": 0.0, "proj_feasible": 1.0, "safe_scale": 1.0, "safe_bias_norm": 0.0}
            if variant == "full_sharedsafe":
                used_probs, proj_stats = shared_safe_projection(
                    raw_probs, t_probs, safe_tau=args.safe_tau,
                    safe_inner_steps=min(args.safe_inner_steps, 10),
                    safe_lr=args.safe_lr, safe_bias_reg=args.safe_bias_reg,
                )

            recon_logits = model.decode(z, t_probs)
            recon = recon_loss_from_logits(recon_logits, x)
            kl = kl_z_loss(mu, logvar)
            # Optional fixed search-time teacher target T0(x).
            # Inserted immediately before the alignment loss; not fed into model forward.
            if getattr(args, "fixed_teacher_target", False):
                with torch.no_grad():
                    _dummy_t = torch.full((x.size(0), args.teacher_k), 1.0 / float(args.teacher_k), device=device)
                    _ref_out = fixed_teacher_ref_model(x, _dummy_t)
                    _mu0 = _ref_out[1] if isinstance(_ref_out, (tuple, list)) else _ref_out["mu"]
                    _t0_np = teacher.probs_from_mu(_mu0.detach().cpu().numpy())
                t_probs = torch.as_tensor(_t0_np, dtype=torch.float32, device=device)
            align_raw = kl_categorical(t_probs, raw_probs).mean()
            align_used = kl_categorical(t_probs, used_probs).mean()
            bal = balance_kl(raw_probs)

            lambda_align = 0.0 if variant == "noalign" else args.lambda_align
            if variant != "nolate" and epoch > late_refine_start:
                lambda_align = lambda_align * args.late_refine_mult

            anchor_loss = torch.tensor(0.0, device=device)
            if anchor_model is not None and getattr(args, "lambda_anchor", 0.0) > 0:
                with torch.no_grad():
                    # Match the main model forward signature.
                    if "teacher_probs" in locals():
                        anchor_out = anchor_model(x, teacher_probs)
                    elif "t_probs" in locals():
                        anchor_out = anchor_model(x, t_probs)
                    elif "q_teacher" in locals():
                        anchor_out = anchor_model(x, q_teacher)
                    else:
                        try:
                            anchor_out = anchor_model(x)
                        except TypeError as e:
                            raise RuntimeError("Anchor forward failed: cannot find teacher_probs/t_probs/q_teacher in local scope.") from e
                    mu0 = anchor_out[1] if isinstance(anchor_out, (tuple, list)) else anchor_out["mu"]
                anchor_loss = F.mse_loss(mu, mu0)
            loss = recon + args.beta_kl * kl + lambda_align * align_used + args.lambda_bal * bal + args.lambda_anchor * anchor_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_stats["loss"] += float(loss.item())
            epoch_stats["recon"] += float(recon.item())
            epoch_stats["kl_z"] += float(kl.item())
            epoch_stats["align_raw"] += float(align_raw.item())
            epoch_stats["align_used"] += float(align_used.item())
            epoch_stats["proj_triggered"] += proj_stats["proj_triggered"]
            epoch_stats["proj_feasible"] += proj_stats["proj_feasible"]
            num_batches += 1

        current = evaluate_current_metrics(model, teacher, eval_loader, device, max_items=args.eval_metrics_max)
        g_tau = current["teacher_I_current"] - current["align_raw"] - args.safe_tau
        min_margin_tau = min(min_margin_tau, g_tau)
        psnr = float(10.0 * math.log10(1.0 / max(epoch_stats["recon"] / max(num_batches, 1), 1e-8)))

        history["epoch"].append(epoch)
        history["loss"].append(epoch_stats["loss"] / max(num_batches, 1))
        history["recon"].append(epoch_stats["recon"] / max(num_batches, 1))
        history["kl_z"].append(epoch_stats["kl_z"] / max(num_batches, 1))
        history["align_raw"].append(epoch_stats["align_raw"] / max(num_batches, 1))
        history["align_used"].append(epoch_stats["align_used"] / max(num_batches, 1))
        history["I_Tcur"].append(current["teacher_I_current"])
        history["Gtau"].append(g_tau)
        history["student_mi_raw"].append(current["student_mi_raw"])
        history["balance"].append(current["balance"])
        history["psnr"].append(psnr)
        history["proj_triggered"].append(epoch_stats["proj_triggered"] / max(num_batches, 1))
        history["proj_feasible"].append(epoch_stats["proj_feasible"] / max(num_batches, 1))

        print(
            f"[tinyimagenet/{variant}] epoch={epoch:03d} "
            f"loss={history['loss'][-1]:.4f} recon={history['recon'][-1]:.4f} "
            f"align_raw={history['align_raw'][-1]:.4f} align_used={history['align_used'][-1]:.4f} "
            f"I_Tcur={current['teacher_I_current']:.4f} Gtau={g_tau:.4f} "
            f"proj_trig={history['proj_triggered'][-1]:.3f} feasible={history['proj_feasible'][-1]:.3f}"
        )

        torch.save({"model": model.state_dict(), "variant": variant, "epoch": epoch}, outdir / "checkpoint_last.pt")

    train_mu, train_y = gather_mu_and_labels(model, eval_loader, device, max_items=args.probe_train_max)
    val_mu, val_y = gather_mu_and_labels(model, val_loader, device, max_items=args.probe_test_max)
    probe_acc = compute_linear_probe(train_mu, train_y, val_mu, val_y, max_iter=args.probe_max_iter)

    summary = {
        "dataset": "tinyimagenet200",
        "mode": variant,
        "config": to_jsonable(vars(args)),
        "teacher_I_current": history["I_Tcur"][-1],
        "teacher_I_selected": teacher.selection.I_T,
        "final_align_raw": history["align_raw"][-1],
        "final_align_used": history["align_used"][-1],
        "final_margin_raw": history["I_Tcur"][-1] - history["align_raw"][-1],
        "final_margin_tau_raw": history["Gtau"][-1],
        "final_student_mi_raw": history["student_mi_raw"][-1],
        "final_student_mi_proj": history["student_mi_raw"][-1],
        "final_balance": history["balance"][-1],
        "final_psnr": history["psnr"][-1],
        "final_safe_scale": 1.0,
        "final_safe_bias_norm": 0.0,
        "final_safe_feasible_rate": history["proj_feasible"][-1],
        "final_safe_triggered_rate": history["proj_triggered"][-1],
        "min_margin_tau_raw_over_epochs": min_margin_tau,
        "linear_probe": probe_acc,
        "teacher_selection": to_jsonable(asdict(teacher.selection)),
        "resume_assets_dir": str(outdir),
        "encoder_frozen": bool(args.freeze_encoder_all),
        "freeze_encoder_all": bool(args.freeze_encoder_all),
        "freeze_encoder_epochs": int(args.freeze_encoder_epochs),
        "unfreeze_lr": float(args.unfreeze_lr),
        "lambda_anchor": float(getattr(args, "lambda_anchor", 0.0)),
    }
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(outdir / "history.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(history), f, indent=2)
    plot_history(history, outdir / "metrics.png", title_prefix=f"tinyimagenet200/{variant}")
    return summary


# -----------------------------
# Assets loading / search phase
# -----------------------------


def load_assets_teacher(assets_dir: Path) -> TeacherModel:
    for name in ["teacher_gmm.pkl", "best_teacher_gmm.pkl"]:
        p = assets_dir / name
        if p.exists():
            return load_teacher(p)
    raise FileNotFoundError(f"No teacher file found under {assets_dir}")


def load_assets_state(assets_dir: Path) -> Dict:
    for name in ["base_after_search.pt", "best_base_after_search.pt"]:
        p = assets_dir / name
        if p.exists():
            return torch.load(p, map_location="cpu")
    raise FileNotFoundError(f"No base checkpoint found under {assets_dir}")


def run_search_only(args, outdir: Path) -> Dict:
    device = get_device()
    safe_mkdir(outdir)
    train_loader, eval_loader, val_loader, train_ds, val_ds = build_tiny_loaders(args, train_subset_max=args.search_train_subset)
    model = ConvVAE64(latent_dim=args.latent_dim, base_channels=args.base_channels, teacher_k=args.teacher_k).to(device)
    warmup_train(model, train_loader, device, args)

    mu_train, _ = gather_mu_and_labels(model, eval_loader, device, max_items=args.teacher_search_items)
    mu_val, _ = gather_mu_and_labels(model, val_loader, device, max_items=min(args.teacher_search_val_items, len(val_ds)))
    teacher = fit_teacher_search(mu_train, mu_val, args)

    save_teacher(outdir / "best_teacher_gmm.pkl", teacher)
    with open(outdir / "best_teacher_selection.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(asdict(teacher.selection)), f, indent=2)
    torch.save({"model": model.state_dict(), "epoch": args.warmup_epochs}, outdir / "best_base_after_search.pt")

    # Compatibility symlinks / copies
    for src_name, dst_name in [
        ("best_teacher_gmm.pkl", "teacher_gmm.pkl"),
        ("best_teacher_selection.json", "teacher_selection.json"),
        ("best_base_after_search.pt", "base_after_search.pt"),
    ]:
        src = outdir / src_name
        dst = outdir / dst_name
        try:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.name)
        except Exception:
            shutil.copy2(src, dst)

    return {
        "assets_dir": str(outdir),
        "teacher_selection": to_jsonable(asdict(teacher.selection)),
    }


# -----------------------------
# Summarizer
# -----------------------------


def summarize_runs(base_dir: Path) -> None:
    runs = {
        "full": base_dir / "full_run" / "summary.json",
        "noalign": base_dir / "noalign_run" / "summary.json",
        "nolate": base_dir / "nolate_run" / "summary.json",
        "full_sharedsafe": base_dir / "full_sharedsafe_run" / "summary.json",
        "rescue_full": base_dir / "rescue_full_from_noalign_run_15" / "summary.json",
    }
    rows = []
    for name, path in runs.items():
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                s = json.load(f)
            rows.append({
                "variant": name,
                "teacher_I_current": s.get("teacher_I_current", float("nan")),
                "teacher_I_selected": s.get("teacher_I_selected", float("nan")),
                "align_raw": s.get("final_align_raw", float("nan")),
                "margin_tau_raw": s.get("final_margin_tau_raw", float("nan")),
                "student_mi_raw": s.get("final_student_mi_raw", float("nan")),
                "balance": s.get("final_balance", float("nan")),
                "probe": s.get("linear_probe", float("nan")),
                "psnr": s.get("final_psnr", float("nan")),
            })
    with open(base_dir / "tinyimagenet200_paper_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    tex_lines = [
        "% Auto-generated Tiny-ImageNet-200 table",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Tiny-ImageNet-200 summary.}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Variant & $I_T^{cur}$ & Align & $G_\tau$ & MI & Probe & PSNR \\",
        "\\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['variant']} & {row['teacher_I_current']:.4f} & {row['align_raw']:.4f} & {row['margin_tau_raw']:.4f} & {row['student_mi_raw']:.4f} & {row['probe']:.4f} & {row['psnr']:.4f} \\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (base_dir / "tinyimagenet200_paper_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")


# -----------------------------
# CLI
# -----------------------------


def build_parser():
    p = argparse.ArgumentParser(description="Tiny-ImageNet-200 paired teacher/checkpoint pipeline")
    p.add_argument("--phase", type=str, choices=["search_only", "run_variant", "summarize"], required=True)
    p.add_argument("--tiny-root", type=str, default="./data/tiny-imagenet-200")
    p.add_argument("--assets-dir", type=str, default="")
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--variant", type=str, choices=["full", "noalign", "nolate", "full_sharedsafe"], default="full")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--teacher-k", type=int, default=200)

    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--train-epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta-kl", type=float, default=1e-4)
    p.add_argument("--lambda-align", type=float, default=1.0)
    p.add_argument("--lambda-bal", type=float, default=0.05)
    p.add_argument("--late-refine-frac", type=float, default=0.25)
    p.add_argument("--late-refine-mult", type=float, default=1.35)

    # Encoder freezing / staged unfreezing for Tiny-ImageNet teacher-stability tests.
    p.add_argument("--freeze-encoder-all", action="store_true", default=False,
                   help="Freeze encoder/fc_mu/fc_logvar for the entire run.")
    p.add_argument("--freeze-encoder-epochs", type=int, default=0,
                   help="Freeze encoder/fc_mu/fc_logvar for the first N epochs, then unfreeze.")
    p.add_argument("--unfreeze-lr", type=float, default=0.0,
                   help="Learning rate after staged unfreeze. If <=0, reuse --lr.")

    p.add_argument("--lambda-anchor", type=float, default=0.0,
                   help="Anchor current encoder mu to the teacher-search encoder mu.")

    p.add_argument("--fixed-teacher-target", action="store_true", default=False,
                   help="Use fixed search-time teacher target T0(x)=GMM(mu0(x)) instead of GMM(mu_theta(x)).")

    p.add_argument("--teacher-candidate-runs", type=int, default=4)
    p.add_argument("--teacher-n-init", type=int, default=3)
    p.add_argument("--teacher-val-fraction", type=float, default=0.15)
    p.add_argument("--teacher-whiten", action="store_true", default=True)
    p.add_argument("--teacher-covariance-type", type=str, default="diag")
    p.add_argument("--teacher-max-iter", type=int, default=400)
    p.add_argument("--teacher-min-component-frac", type=float, default=0.005)
    p.add_argument("--teacher-tau-grid", type=str, default="1.20,1.10,1.00,0.95,0.90")
    p.add_argument("--teacher-pca-grid", type=str, default="0,32,48,64")
    p.add_argument("--teacher-reg-covar-grid", type=str, default="1e-3,3e-4,1e-4,3e-5,1e-5")
    p.add_argument("--teacher-selection-ir-weight", type=float, default=2.2)
    p.add_argument("--teacher-selection-margin-weight", type=float, default=1.4)
    p.add_argument("--teacher-selection-balance-weight", type=float, default=2.0)
    p.add_argument("--teacher-selection-min-mass-weight", type=float, default=8.0)
    p.add_argument("--teacher-selection-valll-weight", type=float, default=0.01)
    p.add_argument("--teacher-selection-feasible-bonus", type=float, default=50.0)
    p.add_argument("--teacher-selection-infeasible-penalty", type=float, default=10.0)

    p.add_argument("--safe-tau", type=float, default=0.1)
    p.add_argument("--safe-inner-steps", type=int, default=10)
    p.add_argument("--safe-penalty", type=float, default=100.0)
    p.add_argument("--safe-bias-reg", type=float, default=1e-3)
    p.add_argument("--safe-lr", type=float, default=0.1)
    p.add_argument("--safe-eps", type=float, default=1e-8)

    p.add_argument("--probe-train-max", type=int, default=10000)
    p.add_argument("--probe-test-max", type=int, default=5000)
    p.add_argument("--probe-max-iter", type=int, default=5000)
    p.add_argument("--eval-metrics-max", type=int, default=4096)
    p.add_argument("--search-train-subset", type=int, default=20000)
    p.add_argument("--teacher-search-items", type=int, default=20000)
    p.add_argument("--teacher-search-val-items", type=int, default=5000)
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    set_seed(args.seed)
    outdir = Path(args.outdir)

    if args.phase == "search_only":
        res = run_search_only(args, outdir)
        print(json.dumps(to_jsonable(res), indent=2))
        return

    if args.phase == "run_variant":
        if not args.assets_dir:
            raise ValueError("--assets-dir is required for run_variant")
        summary = train_variant(args, Path(args.assets_dir), outdir, args.variant)
        print(json.dumps(to_jsonable(summary), indent=2))
        return

    if args.phase == "summarize":
        summarize_runs(outdir)
        print(f"saved summary/table under {outdir}")
        return


if __name__ == "__main__":
    main()
