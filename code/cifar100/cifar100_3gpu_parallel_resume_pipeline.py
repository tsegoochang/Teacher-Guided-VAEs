import argparse
import copy
import json
import math
import pickle
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils as vutils


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    dataset: str = 'cifar100'
    data_root: str = './data'
    outdir: str = 'results/cifar100_parallel_resume_pipeline'
    seed: int = 0
    batch_size: int = 128
    num_workers: int = 0
    pin_memory: bool = False
    warmup_epochs: int = 0
    train_epochs: int = 50
    teacher_k: int = 100
    latent_dim: int = 64
    base_channels: int = 64
    lr: float = 2e-4
    beta_kl: float = 1e-4
    lambda_align: float = 1.0
    lambda_bal: float = 0.05
    probe_train_max: int = 10000
    probe_test_max: int = 5000
    probe_max_iter: int = 5000
    teacher_candidate_runs: int = 4
    teacher_n_init: int = 3
    teacher_val_fraction: float = 0.15
    teacher_pca_dim: int = 32
    teacher_whiten: bool = True
    teacher_sharpen_tau: float = 1.0
    teacher_margin_threshold: float = 0.2
    teacher_min_component_frac: float = 0.005
    teacher_selection_ir_weight: float = 2.2
    teacher_selection_margin_weight: float = 1.4
    teacher_selection_balance_weight: float = 2.0
    teacher_selection_min_mass_weight: float = 8.0
    teacher_selection_valll_weight: float = 0.01
    teacher_selection_feasible_bonus: float = 50.0
    teacher_selection_infeasible_penalty: float = 10.0
    teacher_max_iter: int = 400
    teacher_tau_grid: str = '1.20,1.10,1.00,0.95,0.90'
    teacher_pca_grid: str = '0,32,48,64'
    teacher_reg_covar_grid: str = '1e-3,3e-4,1e-4,3e-5,1e-5'
    teacher_covariance_type: str = 'diag'
    late_refine_frac: float = 0.25
    late_refine_mult: float = 1.35
    safe_tau: float = 0.10
    safe_inner_steps: int = 50
    safe_penalty: float = 100.0
    safe_bias_reg: float = 1e-3
    safe_lr: float = 0.1
    safe_eps: float = 1e-8


class ConvEncoder(nn.Module):
    def __init__(self, in_ch: int, image_size: int, latent_dim: int, base: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.ReLU(inplace=True),
        )
        feat_size = image_size // 8
        self.flat_dim = base * 4 * feat_size * feat_size
        self.mu = nn.Linear(self.flat_dim, latent_dim)
        self.logvar = nn.Linear(self.flat_dim, latent_dim)

    def forward(self, x):
        h = self.net(x).flatten(1)
        return self.mu(h), self.logvar(h)


class ZOnlyStudentHead(nn.Module):
    def __init__(self, latent_dim: int, hidden: int, k: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, k),
        )
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.logit_bias = nn.Parameter(torch.zeros(k))

    def forward(self, z):
        logits = self.net(z)
        return self.logit_scale * logits + self.logit_bias


class TeacherConditionedDecoder(nn.Module):
    def __init__(self, out_ch: int, image_size: int, latent_dim: int, teacher_k: int, base: int = 64):
        super().__init__()
        feat_size = image_size // 8
        hidden_dim = base * 4 * feat_size * feat_size
        self.feat_size = feat_size
        self.base = base
        self.fc = nn.Sequential(nn.Linear(latent_dim + teacher_k, hidden_dim), nn.ReLU(inplace=True))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base, out_ch, 4, 2, 1),
        )

    def forward(self, z, teacher_prob):
        h = self.fc(torch.cat([z, teacher_prob], dim=-1))
        h = h.view(z.size(0), self.base * 4, self.feat_size, self.feat_size)
        return self.deconv(h)


class Model(nn.Module):
    def __init__(self, in_ch: int, image_size: int, teacher_k: int, latent_dim: int, base_channels: int):
        super().__init__()
        self.encoder = ConvEncoder(in_ch, image_size, latent_dim, base_channels)
        self.student_head = ZOnlyStudentHead(latent_dim, max(128, base_channels * 4), teacher_k)
        self.decoder = TeacherConditionedDecoder(in_ch, image_size, teacher_k=teacher_k, latent_dim=latent_dim, base=base_channels)

    def encode(self, x):
        mu, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar


def load_dataset(cfg: Config):
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.CIFAR100(cfg.data_root, train=True, download=True, transform=tfm)
    test = datasets.CIFAR100(cfg.data_root, train=False, download=True, transform=tfm)
    return train, test, 3, 32, 100


def kl_normal(mu, logvar):
    return 0.5 * torch.sum(torch.exp(logvar) + mu ** 2 - 1.0 - logvar, dim=1).mean()


def align_kl(teacher, student):
    return torch.sum(teacher * (torch.log(teacher.clamp_min(1e-8)) - torch.log(student.clamp_min(1e-8))), dim=1).mean()


def balance_loss(student_prob):
    pbar = student_prob.mean(dim=0, keepdim=True)
    u = torch.full_like(pbar, 1.0 / pbar.size(1))
    return torch.sum(pbar * (torch.log(pbar.clamp_min(1e-8)) - torch.log(u.clamp_min(1e-8))))


def mi_from_probs(prob):
    pbar = prob.mean(dim=0, keepdim=True)
    return torch.sum(prob * (torch.log(prob.clamp_min(1e-8)) - torch.log(pbar.clamp_min(1e-8))), dim=1).mean()


def psnr_from_mse(mse: float) -> float:
    mse = max(float(mse), 1e-12)
    return 10.0 * math.log10(1.0 / mse)


def _parse_float_grid(s: str) -> List[float]:
    return [float(x.strip()) for x in str(s).split(',') if x.strip()]


def _parse_int_grid(s: str) -> List[int]:
    return [int(float(x.strip())) for x in str(s).split(',') if x.strip()]


def _sharpen_probs(p: np.ndarray, tau: float) -> np.ndarray:
    tau = max(float(tau), 1e-6)
    logits = np.log(np.clip(p, 1e-12, 1.0)) / tau
    logits = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.clip(ex.sum(axis=1, keepdims=True), 1e-12, None)


def _teacher_margin_stats(resp: np.ndarray, margin_threshold: float = 0.2) -> Dict[str, float]:
    sortedp = np.sort(resp, axis=1)
    margins = sortedp[:, -1] - sortedp[:, -2]
    hard = resp.argmax(axis=1)
    counts = np.bincount(hard, minlength=resp.shape[1]).astype(np.float64)
    counts = np.clip(counts, 1e-8, None)
    hard_mass = counts / counts.sum()
    return {
        'mean_margin': float(margins.mean()),
        'high_margin_frac': float((margins >= margin_threshold).mean()),
        'hard_unique_clusters': int((counts > 1e-8).sum()),
        'hard_balance_kl': float(np.sum(hard_mass * (np.log(hard_mass) - np.log(1.0 / resp.shape[1])))),
        'hard_counts': counts.tolist(),
    }


def collect_features(model: Model, loader, device):
    model.eval()
    feats, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            mu, _ = model.encoder(xb)
            feats.append(mu.cpu().numpy())
            ys.append(yb.numpy())
    return np.concatenate(feats), np.concatenate(ys)


def _prepare_feature_views(feats: np.ndarray, train_mask: np.ndarray, val_mask: np.ndarray, pca_dim: int, whiten: bool, seed: int):
    feats_train, feats_val = feats[train_mask], feats[val_mask]
    scaler = StandardScaler()
    feats_train_s = scaler.fit_transform(feats_train)
    feats_val_s = scaler.transform(feats_val)
    feats_all_s = scaler.transform(feats)
    if pca_dim > 0 and pca_dim < feats_train_s.shape[1]:
        pca = PCA(n_components=pca_dim, whiten=whiten, random_state=seed)
        feats_train_p = pca.fit_transform(feats_train_s)
        feats_val_p = pca.transform(feats_val_s)
        feats_all_p = pca.transform(feats_all_s)
    else:
        pca = None
        feats_train_p, feats_val_p, feats_all_p = feats_train_s, feats_val_s, feats_all_s
    return scaler, pca, feats_train_p, feats_val_p, feats_all_p


def fit_teacher_candidates(model: Model, loader, device, cfg: Config):
    feats, _ = collect_features(model, loader, device)
    n = len(feats)
    rng = np.random.RandomState(cfg.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(cfg.teacher_val_fraction * n))
    val_idx = perm[:n_val]
    val_mask = np.zeros(n, dtype=bool)
    val_mask[val_idx] = True
    train_mask = ~val_mask
    tau_grid = _parse_float_grid(cfg.teacher_tau_grid) or [cfg.teacher_sharpen_tau]
    pca_grid = _parse_int_grid(cfg.teacher_pca_grid) or [cfg.teacher_pca_dim]
    reg_grid = _parse_float_grid(cfg.teacher_reg_covar_grid) or [1e-5]
    candidates = []
    best_feasible = None
    best_feasible_score = None
    best_any = None
    best_any_score = None
    for pca_dim in pca_grid:
        scaler, pca, feats_train_p, feats_val_p, feats_all_p = _prepare_feature_views(feats, train_mask, val_mask, pca_dim, cfg.teacher_whiten, cfg.seed)
        for reg_covar in reg_grid:
            for tau in tau_grid:
                for run in range(cfg.teacher_candidate_runs):
                    rs = cfg.seed + 1009 * run + 97 * pca_dim + int(1e6 * reg_covar) % 100000 + int(round(100 * tau))
                    gmm = GaussianMixture(
                        n_components=cfg.teacher_k,
                        covariance_type=cfg.teacher_covariance_type,
                        reg_covar=reg_covar,
                        n_init=cfg.teacher_n_init,
                        random_state=rs,
                        max_iter=cfg.teacher_max_iter,
                    )
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', category=ConvergenceWarning)
                        gmm.fit(feats_train_p)
                    resp_soft = gmm.predict_proba(feats_all_p).astype(np.float32)
                    resp = _sharpen_probs(resp_soft, tau)
                    comp_mass = resp.mean(axis=0)
                    rbar = resp.mean(axis=0, keepdims=True)
                    ir = float(np.mean(np.sum(resp * (np.log(np.clip(resp, 1e-10, 1.0)) - np.log(np.clip(rbar, 1e-10, 1.0))), axis=1)))
                    min_mass = float(comp_mass.min())
                    val_ll = float(gmm.score(feats_val_p)) if len(feats_val_p) > 0 else float(gmm.score(feats_train_p))
                    margin = _teacher_margin_stats(resp, cfg.teacher_margin_threshold)
                    soft_usage_kl = float(np.sum(comp_mass * (np.log(np.clip(comp_mass, 1e-10, 1.0)) - np.log(1.0 / cfg.teacher_k))))
                    hard_dead = int(np.sum(np.asarray(margin['hard_counts']) <= 1e-8))
                    feasible = (min_mass >= cfg.teacher_min_component_frac) and (margin['hard_unique_clusters'] == cfg.teacher_k)
                    score = (
                        cfg.teacher_selection_ir_weight * ir
                        + cfg.teacher_selection_margin_weight * margin['mean_margin']
                        + 0.5 * margin['high_margin_frac']
                        + cfg.teacher_selection_min_mass_weight * min_mass
                        - cfg.teacher_selection_balance_weight * margin['hard_balance_kl']
                        - 0.30 * soft_usage_kl
                        - 0.20 * hard_dead
                        + cfg.teacher_selection_valll_weight * val_ll
                        + (cfg.teacher_selection_feasible_bonus if feasible else -cfg.teacher_selection_infeasible_penalty)
                    )
                    item = {
                        'run': run,
                        'random_state': rs,
                        'I_T': ir,
                        'mean_margin': margin['mean_margin'],
                        'high_margin_frac': margin['high_margin_frac'],
                        'hard_balance_kl': margin['hard_balance_kl'],
                        'min_component_mass': min_mass,
                        'soft_usage_kl': soft_usage_kl,
                        'val_ll': val_ll,
                        'feasible': bool(feasible),
                        'score': float(score),
                        'hard_counts': margin['hard_counts'],
                        'tau': float(tau),
                        'pca_dim': int(pca_dim),
                        'reg_covar': float(reg_covar),
                    }
                    bundle = {'gmm': gmm, 'scaler': scaler, 'pca': pca, 'selected': item}
                    candidates.append(item)
                    if feasible and (best_feasible_score is None or score > best_feasible_score):
                        best_feasible_score = score
                        best_feasible = bundle
                    if best_any_score is None or score > best_any_score:
                        best_any_score = score
                        best_any = bundle
    chosen = best_feasible if best_feasible is not None else best_any
    chosen['candidates'] = candidates
    return chosen


def teacher_probs(teacher, mu: torch.Tensor):
    feats = mu.detach().cpu().numpy()
    feats = teacher['scaler'].transform(feats)
    if teacher['pca'] is not None:
        feats = teacher['pca'].transform(feats)
    tau = float(teacher['selected'].get('tau', 0.9))
    probs = teacher['gmm'].predict_proba(feats).astype(np.float32)
    probs = _sharpen_probs(probs, tau)
    return torch.from_numpy(probs).to(mu.device)


def current_teacher_I(model: Model, loader, teacher, device) -> float:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            _, mu, _ = model.encode(xb)
            probs.append(teacher_probs(teacher, mu).cpu())
    p = torch.cat(probs, dim=0)
    pbar = p.mean(dim=0, keepdim=True)
    return float(torch.sum(p * (torch.log(p.clamp_min(1e-8)) - torch.log(pbar.clamp_min(1e-8))), dim=1).mean().item())


def shared_calibration_project_batch(student_prob_raw: torch.Tensor, teacher_prob: torch.Tensor, teacher_I: float, tau: float, inner_steps: int = 50, penalty: float = 100.0, bias_reg: float = 1e-3, lr: float = 0.1, eps: float = 1e-8, feasibility_tol: float = 1e-6):
    target = float(teacher_I - tau)
    s = student_prob_raw.clamp_min(eps)
    t = teacher_prob.clamp_min(eps)
    current = float(align_kl(t, s).item())
    if target <= 0 or current <= target + feasibility_tol:
        q_id = s / s.sum(dim=1, keepdim=True)
        return q_id, 1.0, 0.0, current, True, 0.0
    log_s_det = torch.log(s.detach())
    k = s.size(1)
    log_scale = torch.zeros((), device=s.device, requires_grad=True)
    bias = torch.zeros(k, device=s.device, requires_grad=True)
    opt_inner = torch.optim.Adam([log_scale, bias], lr=lr)
    best_feasible = None; best_feasible_obj = None; best_any = None; best_any_obj = None
    for _ in range(inner_steps):
        scale = torch.exp(log_scale)
        q_det = torch.softmax(scale * log_s_det + bias.view(1, -1), dim=1)
        align = align_kl(t, q_det)
        change = torch.sum(q_det * (torch.log(q_det.clamp_min(eps)) - torch.log(s.detach().clamp_min(eps))), dim=1).mean()
        penalty_term = F.relu(align - target) ** 2
        obj = change + penalty * penalty_term + bias_reg * (bias.pow(2).mean() + (scale - 1.0).pow(2))
        opt_inner.zero_grad(); obj.backward(); opt_inner.step()
        val = float(obj.item())
        align_val = float(align.detach().item())
        scale_val = float(torch.exp(log_scale.detach()).item())
        bias_val = bias.detach().clone()
        if best_any_obj is None or val < best_any_obj:
            best_any_obj = val; best_any = (scale_val, bias_val, align_val)
        feasible = align_val <= target + feasibility_tol
        if feasible:
            change_val = float(change.detach().item())
            if best_feasible_obj is None or change_val < best_feasible_obj:
                best_feasible_obj = change_val; best_feasible = (scale_val, bias_val, align_val)
    chosen = best_feasible if best_feasible is not None else best_any
    feasible = best_feasible is not None
    if chosen is None:
        q_id = s / s.sum(dim=1, keepdim=True)
        return q_id, 1.0, 0.0, current, False, 0.0
    chosen_scale, chosen_bias, _ = chosen
    q_final = torch.softmax(chosen_scale * torch.log(s) + chosen_bias.view(1, -1), dim=1)
    final_align = float(align_kl(t, q_final).item())
    feasible = feasible and (final_align <= target + feasibility_tol)
    triggered = float(current > target + feasibility_tol)
    return q_final, chosen_scale, float(chosen_bias.norm().item()), final_align, feasible, triggered


def eval_probe(model, train_loader, test_loader, device, train_max=10000, test_max=5000, max_iter=5000):
    train_feats, train_labels = collect_features(model, train_loader, device)
    test_feats, test_labels = collect_features(model, test_loader, device)
    train_feats, train_labels = train_feats[:train_max], train_labels[:train_max]
    test_feats, test_labels = test_feats[:test_max], test_labels[:test_max]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=max_iter, solver='lbfgs', tol=1e-3))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=FutureWarning)
        warnings.filterwarnings('ignore', category=ConvergenceWarning)
        clf.fit(train_feats, train_labels)
    return float(clf.score(test_feats, test_labels))


def save_recons(model, loader, teacher, device, outpath):
    model.eval()
    xb, _ = next(iter(loader))
    xb = xb[:16].to(device)
    with torch.no_grad():
        z, mu, _ = model.encode(xb)
        tprob = teacher_probs(teacher, mu)
        recon = torch.sigmoid(model.decoder(z, tprob))
    grid = torch.cat([xb.cpu(), recon.cpu()], dim=0)
    vutils.save_image(grid, outpath, nrow=8)


def plot_history(history, outpath, title='run'):
    e = np.arange(1, len(history['loss']) + 1)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].plot(e, history['loss'], label='loss')
    axes[0].plot(e, history['recon'], label='recon')
    axes[0].plot(e, history['klz'], label='kl_z')
    axes[0].set_title(f'{title}: loss'); axes[0].legend(fontsize=8)
    axes[1].plot(e, history['align_raw'], label='align_raw')
    axes[1].plot(e, history['teacher_I_current'], label='I_T_current')
    axes[1].plot(e, history['margin_raw'], label='margin_raw')
    axes[1].plot(e, history['margin_tau_raw'], label='G_tau')
    axes[1].axhline(0.0, color='black', linewidth=0.8)
    axes[1].set_title(f'{title}: theorem'); axes[1].legend(fontsize=8)
    axes[2].plot(e, history['student_mi_raw'], label='I(X;S_raw)')
    axes[2].plot(e, history['student_mi_proj'], label='I(X;S_proj)')
    axes[2].plot(e, history['balance'], label='balance')
    axes[2].set_title(f'{title}: student head'); axes[2].legend(fontsize=8)
    axes[3].plot(e, history['psnr'], label='psnr')
    axes[3].plot(e, history['safe_scale'], label='scale')
    axes[3].plot(e, history['safe_bias_norm'], label='bias_norm')
    axes[3].plot(e, history['safe_triggered_rate'], label='triggered')
    axes[3].set_title(f'{title}: safe'); axes[3].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def make_loaders(cfg: Config):
    train_ds, test_ds, in_ch, im_size, default_k = load_dataset(cfg)
    if cfg.teacher_k <= 0:
        cfg.teacher_k = default_k
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    eval_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    return train_loader, eval_loader, test_loader, in_ch, im_size


def train_base_and_search_teacher(cfg: Config, device):
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    train_loader, eval_loader, test_loader, in_ch, im_size = make_loaders(cfg)
    model = Model(in_ch, im_size, cfg.teacher_k, cfg.latent_dim, cfg.base_channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for epoch in range(1, cfg.warmup_epochs + 1):
        model.train()
        for xb, _ in train_loader:
            xb = xb.to(device)
            z, mu, logvar = model.encode(xb)
            dummy = torch.full((xb.size(0), cfg.teacher_k), 1.0 / cfg.teacher_k, device=device)
            recon_logits = model.decoder(z, dummy)
            recon = F.binary_cross_entropy_with_logits(recon_logits, xb, reduction='mean')
            klz = kl_normal(mu, logvar)
            loss = recon + cfg.beta_kl * klz
            opt.zero_grad(); loss.backward(); opt.step()
        print(f'[search/warmup] epoch={epoch:03d}/{cfg.warmup_epochs}')
    teacher = fit_teacher_candidates(model, eval_loader, device, cfg)
    with open(outdir / 'teacher_gmm.pkl', 'wb') as f:
        pickle.dump(teacher, f)
    with open(outdir / 'teacher_selection.json', 'w') as f:
        json.dump({'selected': teacher['selected'], 'candidates': teacher.get('candidates', [])}, f, indent=2)
    base_state = copy.deepcopy(model.state_dict())
    torch.save(base_state, outdir / 'base_after_search.pt')
    with open(outdir / 'search_config.json', 'w') as f:
        json.dump(asdict(cfg), f, indent=2)
    return teacher, base_state, in_ch, im_size


def load_assets(assets_dir: Path):
    with open(assets_dir / 'teacher_gmm.pkl', 'rb') as f:
        teacher = pickle.load(f)
    base_state = torch.load(assets_dir / 'base_after_search.pt', map_location='cpu')
    return teacher, base_state


def run_variant(cfg: Config, variant: str, teacher, base_state_dict: Dict[str, torch.Tensor], train_loader, eval_loader, test_loader, in_ch: int, im_size: int, device):
    base_outdir = Path(cfg.outdir)
    outdir = base_outdir / f'cifar100_{variant}'
    outdir.mkdir(parents=True, exist_ok=True)
    model = Model(in_ch, im_size, cfg.teacher_k, cfg.latent_dim, cfg.base_channels).to(device)
    model.load_state_dict(base_state_dict)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    teacher_I_current = current_teacher_I(model, eval_loader, teacher, device)
    history = {k: [] for k in ['loss','recon','klz','align_raw','align_used','margin_raw','margin_tau_raw','teacher_I_current','student_mi_raw','student_mi_proj','balance','psnr','safe_scale','safe_bias_norm','safe_feasible','safe_triggered_rate']}
    for epoch in range(1, cfg.train_epochs + 1):
        model.train()
        totals = {k: 0.0 for k in ['loss','recon','klz','align_raw','align_used','student_mi_raw','student_mi_proj','balance','psnr','safe_scale','safe_bias_norm','safe_feasible','safe_triggered_rate']}
        n_batches = 0
        for xb, _ in train_loader:
            xb = xb.to(device)
            z, mu, logvar = model.encode(xb)
            student_prob_raw = F.softmax(model.student_head(z), dim=-1)
            tprob = teacher_probs(teacher, mu)
            align_raw = align_kl(tprob, student_prob_raw)
            if variant == 'full_sharedsafe':
                student_prob, safe_scale, safe_bias_norm, _, safe_feasible, safe_triggered = shared_calibration_project_batch(
                    student_prob_raw, tprob, teacher_I_current, cfg.safe_tau,
                    inner_steps=cfg.safe_inner_steps, penalty=cfg.safe_penalty,
                    bias_reg=cfg.safe_bias_reg, lr=cfg.safe_lr, eps=cfg.safe_eps)
                align_used = align_kl(tprob, student_prob)
            else:
                student_prob = student_prob_raw
                align_used = align_raw
                safe_scale, safe_bias_norm, safe_feasible, safe_triggered = 1.0, 0.0, 1.0, 0.0
            if variant == 'noalign':
                align_weight = 0.0
            elif variant == 'nolate':
                align_weight = cfg.lambda_align
            elif variant == 'full':
                late_start = int((1.0 - cfg.late_refine_frac) * cfg.train_epochs)
                align_weight = cfg.lambda_align * (cfg.late_refine_mult if epoch > late_start else 1.0)
            else:
                align_weight = cfg.lambda_align
            recon_logits = model.decoder(z, tprob)
            recon = F.binary_cross_entropy_with_logits(recon_logits, xb, reduction='mean')
            psnr = psnr_from_mse(float(recon.detach().item()))
            klz = kl_normal(mu, logvar)
            bal = balance_loss(student_prob)
            loss = recon + cfg.beta_kl * klz + align_weight * align_used + cfg.lambda_bal * bal
            opt.zero_grad(); loss.backward(); opt.step()
            totals['loss'] += float(loss.item()); totals['recon'] += float(recon.item()); totals['klz'] += float(klz.item())
            totals['align_raw'] += float(align_raw.item()); totals['align_used'] += float(align_used.item())
            totals['student_mi_raw'] += float(mi_from_probs(student_prob_raw.detach()).item())
            totals['student_mi_proj'] += float(mi_from_probs(student_prob.detach()).item())
            totals['balance'] += float(bal.item()); totals['psnr'] += psnr
            totals['safe_scale'] += safe_scale; totals['safe_bias_norm'] += safe_bias_norm; totals['safe_feasible'] += safe_feasible; totals['safe_triggered_rate'] += safe_triggered
            n_batches += 1
        for k in totals:
            totals[k] /= max(n_batches, 1)
        teacher_I_current = current_teacher_I(model, eval_loader, teacher, device)
        margin_raw = teacher_I_current - totals['align_raw']
        margin_tau_raw = margin_raw - cfg.safe_tau
        for key, val in [
            ('loss', totals['loss']), ('recon', totals['recon']), ('klz', totals['klz']),
            ('align_raw', totals['align_raw']), ('align_used', totals['align_used']),
            ('margin_raw', margin_raw), ('margin_tau_raw', margin_tau_raw),
            ('teacher_I_current', teacher_I_current),
            ('student_mi_raw', totals['student_mi_raw']), ('student_mi_proj', totals['student_mi_proj']),
            ('balance', totals['balance']), ('psnr', totals['psnr']),
            ('safe_scale', totals['safe_scale']), ('safe_bias_norm', totals['safe_bias_norm']),
            ('safe_feasible', totals['safe_feasible']), ('safe_triggered_rate', totals['safe_triggered_rate'])]:
            history[key].append(val)
        print(f"[cifar100/{variant}] epoch={epoch:03d} loss={totals['loss']:.4f} recon={totals['recon']:.4f} align_raw={totals['align_raw']:.4f} align_used={totals['align_used']:.4f} I_Tcur={teacher_I_current:.4f} Gtau={margin_tau_raw:.4f} proj_trig={totals['safe_triggered_rate']:.3f} feasible={totals['safe_feasible']:.3f}")
    save_recons(model, test_loader, teacher, device, outdir / 'recons.png')
    plot_history(history, outdir / 'metrics.png', title=f'cifar100/{variant}')
    probe = eval_probe(model, eval_loader, test_loader, device, cfg.probe_train_max, cfg.probe_test_max, cfg.probe_max_iter)
    summary = {
        'dataset': cfg.dataset,
        'mode': variant,
        'config': asdict(cfg),
        'teacher_I_current': teacher_I_current,
        'teacher_I_selected': float(teacher['selected']['I_T']),
        'final_align_raw': history['align_raw'][-1],
        'final_align_used': history['align_used'][-1],
        'final_margin_raw': history['margin_raw'][-1],
        'final_margin_tau_raw': history['margin_tau_raw'][-1],
        'final_student_mi_raw': history['student_mi_raw'][-1],
        'final_student_mi_proj': history['student_mi_proj'][-1],
        'final_balance': history['balance'][-1],
        'final_psnr': history['psnr'][-1],
        'final_safe_scale': history['safe_scale'][-1],
        'final_safe_bias_norm': history['safe_bias_norm'][-1],
        'final_safe_feasible_rate': history['safe_feasible'][-1],
        'final_safe_triggered_rate': history['safe_triggered_rate'][-1],
        'min_margin_tau_raw_over_epochs': min(history['margin_tau_raw']),
        'linear_probe': probe,
        'teacher_selection': teacher['selected'],
        'resume_assets_dir': str(base_outdir),
        'encoder_frozen': False,
    }
    with open(outdir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    with open(outdir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    with open(outdir / 'teacher_selection.json', 'w') as f:
        json.dump({'selected': teacher['selected'], 'candidates': teacher.get('candidates', [])}, f, indent=2)
    torch.save(model.state_dict(), outdir / 'checkpoint_last.pt')
    return summary


def write_paper_assets(base_outdir: Path, summaries: Dict[str, Dict]):
    (base_outdir / 'cifar100_parallel_paper_summary.json').write_text(json.dumps(summaries, indent=2))
    def fmt(x):
        if x is None:
            return '--'
        x = float(x)
        if abs(x) < 1e-4 and x != 0.0:
            return f'{x:.2e}'
        return f'{x:.4f}'
    order = [('full','CIFAR-100 Full'),('noalign','CIFAR-100 No alignment'),('nolate','CIFAR-100 No-late-refinement'),('full_sharedsafe','CIFAR-100 Full + shared-safe')]
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{CIFAR-100 results with paired search-time teacher and checkpoint. Teacher search is performed once, the best worker is selected automatically, and all variants resume from the same post-search checkpoint. Raw margin means $I_T^{current}-L_{\mathrm{align}}^{raw}$. Practical margin means $G_\tau=I_T^{current}-L_{\mathrm{align}}^{raw}-\tau$ with $\tau=0.1$.}',
        r'\label{tab:cifar100_parallel_resume}',
        r'\begin{tabular}{lccccccc}',
        r'\toprule',
        r'Variant & $I_T^{current}$ & Align & Bare margin & $G_\tau$ & Student MI & Probe & PSNR \\',
        r'\midrule',
    ]
    for key, label in order:
        s = summaries.get(key)
        if s is None:
            continue
        row = f"{label} & {fmt(s['teacher_I_current'])} & {fmt(s['final_align_raw'])} & {fmt(s['final_margin_raw'])} & {fmt(s['final_margin_tau_raw'])} & {fmt(s['final_student_mi_raw'])} & {fmt(s['linear_probe'])} & {fmt(s['final_psnr'])} " + r'\\'
        lines.append(row)
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    (base_outdir / 'cifar100_parallel_paper_table.tex').write_text('\n'.join(lines))


def build_cfg(args) -> Config:
    cfg = Config(
        outdir=args.outdir,
        data_root=args.data_root,
        seed=args.seed,
        warmup_epochs=args.warmup_epochs,
        train_epochs=args.train_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    if args.teacher_candidate_runs is not None:
        cfg.teacher_candidate_runs = args.teacher_candidate_runs
    if args.teacher_n_init is not None:
        cfg.teacher_n_init = args.teacher_n_init
    if args.teacher_val_fraction is not None:
        cfg.teacher_val_fraction = args.teacher_val_fraction
    if args.teacher_tau_grid is not None:
        cfg.teacher_tau_grid = args.teacher_tau_grid
    if args.teacher_pca_grid is not None:
        cfg.teacher_pca_grid = args.teacher_pca_grid
    if args.teacher_reg_covar_grid is not None:
        cfg.teacher_reg_covar_grid = args.teacher_reg_covar_grid
    return cfg


def parse_args():
    p = argparse.ArgumentParser(description='Parallel-search-friendly CIFAR-100 pipeline with paired teacher/checkpoint resume.')
    p.add_argument('--phase', choices=['search_only', 'run_variant'], required=True)
    p.add_argument('--variant', choices=['full', 'noalign', 'nolate', 'full_sharedsafe'])
    p.add_argument('--assets-dir', default=None)
    p.add_argument('--outdir', default='results/cifar100_parallel_resume_pipeline')
    p.add_argument('--data-root', default='./data')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--warmup-epochs', type=int, default=0)
    p.add_argument('--train-epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--pin-memory', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--teacher-candidate-runs', type=int, default=None)
    p.add_argument('--teacher-n-init', type=int, default=None)
    p.add_argument('--teacher-val-fraction', type=float, default=None)
    p.add_argument('--teacher-tau-grid', default=None)
    p.add_argument('--teacher-pca-grid', default=None)
    p.add_argument('--teacher-reg-covar-grid', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = build_cfg(args)
    set_seed(cfg.seed)
    device = torch.device(args.device)
    if args.phase == 'search_only':
        print('[search_only] Search teacher and save paired checkpoint')
        train_base_and_search_teacher(cfg, device)
        print('[done] wrote assets into', cfg.outdir)
        return
    if args.phase == 'run_variant':
        if args.assets_dir is None:
            raise ValueError('--assets-dir is required for run_variant')
        if args.variant is None:
            raise ValueError('--variant is required for run_variant')
        assets_dir = Path(args.assets_dir)
        teacher, base_state = load_assets(assets_dir)
        # keep outputs under caller-provided outdir, but summaries note the shared assets dir
        train_loader, eval_loader, test_loader, in_ch, im_size = make_loaders(cfg)
        summary = run_variant(cfg, args.variant, teacher, copy.deepcopy(base_state), train_loader, eval_loader, test_loader, in_ch, im_size, device)
        print(json.dumps(summary, indent=2))
        return


if __name__ == '__main__':
    main()
