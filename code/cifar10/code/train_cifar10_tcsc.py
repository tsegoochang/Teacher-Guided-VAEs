import argparse, json, math, os, pickle, random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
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
    dataset: str = 'cifar10'
    mode: str = 'full'  # full, noalign, nolate
    data_root: str = './data'
    outdir: str = 'results/main_run'
    seed: int = 0
    batch_size: int = 128
    epochs: int = 50
    warmup_epochs: int = 8
    teacher_k: int = 10
    latent_dim: int = 64
    base_channels: int = 64
    lr: float = 2e-4
    beta_kl: float = 1e-4
    lambda_align: float = 1.0
    lambda_bal: float = 0.05
    probe_train_max: int = 10000
    probe_test_max: int = 5000
    teacher_candidate_runs: int = 3
    teacher_n_init: int = 3
    teacher_val_fraction: float = 0.1
    teacher_pca_dim: int = 0
    teacher_whiten: bool = True
    teacher_sharpen_tau: float = 0.9
    teacher_margin_threshold: float = 0.2
    teacher_min_component_frac: float = 0.005
    teacher_selection_ir_weight: float = 2.5
    teacher_selection_margin_weight: float = 1.8
    teacher_selection_balance_weight: float = 1.2
    teacher_selection_min_mass_weight: float = 1.2
    late_refine_frac: float = 0.25
    late_refine_mult: float = 1.35
    resume_model: str = ''
    resume_teacher: str = ''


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
        self.decoder = TeacherConditionedDecoder(in_ch, image_size, latent_dim, teacher_k, base_channels)

    def encode(self, x):
        mu, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar


def load_dataset(cfg: Config):
    tfm = transforms.Compose([transforms.ToTensor()])
    if cfg.dataset == 'mnist':
        train = datasets.MNIST(cfg.data_root, train=True, download=True, transform=tfm)
        test = datasets.MNIST(cfg.data_root, train=False, download=True, transform=tfm)
        return train, test, 1, 28, 10
    if cfg.dataset == 'fashion_mnist':
        train = datasets.FashionMNIST(cfg.data_root, train=True, download=True, transform=tfm)
        test = datasets.FashionMNIST(cfg.data_root, train=False, download=True, transform=tfm)
        return train, test, 1, 28, 10
    if cfg.dataset == 'cifar10':
        train = datasets.CIFAR10(cfg.data_root, train=True, download=True, transform=tfm)
        test = datasets.CIFAR10(cfg.data_root, train=False, download=True, transform=tfm)
        return train, test, 3, 32, 10
    if cfg.dataset == 'cifar100':
        train = datasets.CIFAR100(cfg.data_root, train=True, download=True, transform=tfm)
        test = datasets.CIFAR100(cfg.data_root, train=False, download=True, transform=tfm)
        return train, test, 3, 32, 100
    raise ValueError(cfg.dataset)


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


def fit_teacher_candidates(model: Model, loader, device, cfg: Config):
    feats, ys = collect_features(model, loader, device)
    n = len(feats)
    rng = np.random.RandomState(cfg.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(cfg.teacher_val_fraction * n))
    val_idx = perm[:n_val]
    val_mask = np.zeros(n, dtype=bool)
    val_mask[val_idx] = True
    train_mask = ~val_mask

    feats_train, feats_val = feats[train_mask], feats[val_mask]
    scaler = StandardScaler()
    feats_train_s = scaler.fit_transform(feats_train)
    feats_val_s = scaler.transform(feats_val)
    feats_all_s = scaler.transform(feats)

    pca_dim = cfg.teacher_pca_dim or min(cfg.latent_dim, feats_train_s.shape[1])
    if pca_dim > 0 and pca_dim < feats_train_s.shape[1]:
        pca = PCA(n_components=pca_dim, whiten=cfg.teacher_whiten, random_state=cfg.seed)
        feats_train_p = pca.fit_transform(feats_train_s)
        feats_val_p = pca.transform(feats_val_s)
        feats_all_p = pca.transform(feats_all_s)
    else:
        pca = None
        feats_train_p, feats_val_p, feats_all_p = feats_train_s, feats_val_s, feats_all_s

    best, best_score = None, None
    candidates = []
    for run in range(cfg.teacher_candidate_runs):
        rs = cfg.seed + 1009 * run
        gmm = GaussianMixture(
            n_components=cfg.teacher_k, covariance_type='diag', reg_covar=1e-5,
            n_init=cfg.teacher_n_init, random_state=rs, max_iter=300)
        gmm.fit(feats_train_p)
        resp_soft = gmm.predict_proba(feats_all_p).astype(np.float32)
        resp = _sharpen_probs(resp_soft, cfg.teacher_sharpen_tau)
        comp_mass = resp.mean(axis=0)
        rbar = resp.mean(axis=0, keepdims=True)
        ir = float(np.mean(np.sum(resp * (np.log(np.clip(resp, 1e-10, 1.0)) - np.log(np.clip(rbar, 1e-10, 1.0))), axis=1)))
        min_mass = float(comp_mass.min())
        val_ll = float(gmm.score(feats_val_p)) if len(feats_val_p) > 0 else float(gmm.score(feats_train_p))
        margin = _teacher_margin_stats(resp, cfg.teacher_margin_threshold)
        feasible = (min_mass >= cfg.teacher_min_component_frac) and (margin['hard_unique_clusters'] == cfg.teacher_k)
        soft_usage_kl = float(np.sum(comp_mass * (np.log(np.clip(comp_mass, 1e-10, 1.0)) - np.log(1.0 / cfg.teacher_k))))
        hard_dead = int(np.sum(np.asarray(margin['hard_counts']) <= 1e-8))
        score = (
            cfg.teacher_selection_ir_weight * ir
            + cfg.teacher_selection_margin_weight * margin['mean_margin']
            + 0.5 * margin['high_margin_frac']
            + cfg.teacher_selection_min_mass_weight * min_mass
            - cfg.teacher_selection_balance_weight * margin['hard_balance_kl']
            - 0.25 * soft_usage_kl
            - 0.10 * hard_dead
            + 0.01 * val_ll
        )
        item = {
            'run': run, 'random_state': rs, 'I_T': ir, 'mean_margin': margin['mean_margin'],
            'high_margin_frac': margin['high_margin_frac'], 'hard_balance_kl': margin['hard_balance_kl'],
            'min_component_mass': min_mass, 'soft_usage_kl': soft_usage_kl, 'val_ll': val_ll,
            'feasible': bool(feasible), 'score': float(score), 'hard_counts': margin['hard_counts'],
        }
        candidates.append(item)
        if feasible and (best_score is None or score > best_score):
            best_score = score
            best = {'gmm': gmm, 'scaler': scaler, 'pca': pca, 'resp': resp, 'selected': item, 'candidates': candidates}
    if best is None:
        best_item = max(candidates, key=lambda d: d['score'])
        rs = best_item['random_state']
        gmm = GaussianMixture(n_components=cfg.teacher_k, covariance_type='diag', reg_covar=1e-5,
                              n_init=cfg.teacher_n_init, random_state=rs, max_iter=300)
        gmm.fit(feats_train_p)
        resp_soft = gmm.predict_proba(feats_all_p).astype(np.float32)
        resp = _sharpen_probs(resp_soft, cfg.teacher_sharpen_tau)
        best = {'gmm': gmm, 'scaler': scaler, 'pca': pca, 'resp': resp, 'selected': best_item, 'candidates': candidates}
    return best


def teacher_probs(teacher, mu: torch.Tensor):
    feats = mu.detach().cpu().numpy()
    feats = teacher['scaler'].transform(feats)
    if teacher['pca'] is not None:
        feats = teacher['pca'].transform(feats)
    probs = teacher['gmm'].predict_proba(feats).astype(np.float32)
    probs = _sharpen_probs(probs, 0.9)
    return torch.from_numpy(probs).to(mu.device)


def eval_probe(model, train_loader, test_loader, device, train_max=10000, test_max=5000):
    train_feats, train_labels = collect_features(model, train_loader, device)
    test_feats, test_labels = collect_features(model, test_loader, device)
    train_feats, train_labels = train_feats[:train_max], train_labels[:train_max]
    test_feats, test_labels = test_feats[:test_max], test_labels[:test_max]
    clf = LogisticRegression(max_iter=200, solver='lbfgs')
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
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    axes[0].plot(e, history['loss'], label='loss')
    axes[0].plot(e, history['recon'], label='recon')
    axes[0].set_title(f'{title}: loss')
    axes[0].legend(fontsize=8)
    axes[1].plot(e, history['align'], label='align')
    axes[1].plot(e, history['teacher_I'], label='I_T')
    axes[1].plot(e, history['margin'], label='margin')
    axes[1].axhline(0.0, color='black', linewidth=0.8)
    axes[1].set_title(f'{title}: theorem')
    axes[1].legend(fontsize=8)
    axes[2].plot(e, history['student_mi'], label='I(X;S)')
    axes[2].plot(e, history['balance'], label='balance')
    axes[2].set_title(f'{title}: student head')
    axes[2].legend(fontsize=8)
    axes[3].plot(e, history['psnr'], label='psnr')
    axes[3].set_title(f'{title}: psnr')
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def run(cfg: Config):
    set_seed(cfg.seed)
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds, test_ds, in_ch, im_size, default_k = load_dataset(cfg)
    if cfg.teacher_k <= 0:
        cfg.teacher_k = default_k
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2)
    eval_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2)

    model = Model(in_ch, im_size, cfg.teacher_k, cfg.latent_dim, cfg.base_channels).to(device)
    if cfg.resume_model:
        ckpt = torch.load(cfg.resume_model, map_location='cpu')
        state = ckpt.get('model', ckpt.get('model_state_dict', ckpt)) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state)
        print(f"[resume] loaded model from {cfg.resume_model}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    teacher = None
    teacher_I = 0.0
    if cfg.resume_teacher:
        with open(cfg.resume_teacher, 'rb') as f:
            teacher = pickle.load(f)
        teacher_I = float(teacher['selected']['I_T'])
        print(f"[resume] loaded teacher from {cfg.resume_teacher}; I_T={teacher_I:.4f}")
    history = {k: [] for k in ['loss', 'recon', 'klz', 'align', 'margin', 'teacher_I', 'student_mi', 'balance', 'psnr']}

    for epoch in range(1, cfg.epochs + 1):
        if epoch == cfg.warmup_epochs + 1:
            teacher = fit_teacher_candidates(model, eval_loader, device, cfg)
            teacher_I = float(teacher['selected']['I_T'])
            with open(outdir / 'teacher_gmm.pkl', 'wb') as f:
                pickle.dump(teacher, f)
            with open(outdir / 'teacher_selection.json', 'w') as f:
                json.dump({'selected': teacher['selected'], 'candidates': teacher['candidates']}, f, indent=2)

        model.train()
        totals = {k: 0.0 for k in ['loss', 'recon', 'klz', 'align', 'student_mi', 'balance', 'psnr']}
        n_batches = 0
        for xb, _ in train_loader:
            xb = xb.to(device)
            z, mu, logvar = model.encode(xb)
            student_prob = F.softmax(model.student_head(z), dim=-1)
            if teacher is None:
                tprob = torch.full((xb.size(0), cfg.teacher_k), 1.0 / cfg.teacher_k, device=device)
                align = torch.tensor(0.0, device=device)
                align_weight = 0.0
            else:
                tprob = teacher_probs(teacher, mu)
                align = align_kl(tprob, student_prob)
                align_weight = cfg.lambda_align
                if cfg.mode == 'noalign':
                    align_weight = 0.0
                elif cfg.mode == 'full':
                    # late refinement: strengthen alignment in final stage
                    late_start = int((1.0 - cfg.late_refine_frac) * cfg.epochs)
                    if epoch > late_start:
                        align_weight = cfg.lambda_align * cfg.late_refine_mult
                elif cfg.mode == 'nolate':
                    align_weight = cfg.lambda_align
            recon_logits = model.decoder(z, tprob)
            recon = F.binary_cross_entropy_with_logits(recon_logits, xb, reduction='mean')
            psnr = psnr_from_mse(float(recon.detach().item()))
            klz = kl_normal(mu, logvar)
            bal = balance_loss(student_prob)
            loss = recon + cfg.beta_kl * klz + align_weight * align + cfg.lambda_bal * bal
            opt.zero_grad()
            loss.backward()
            opt.step()
            totals['loss'] += float(loss.item())
            totals['recon'] += float(recon.item())
            totals['klz'] += float(klz.item())
            totals['align'] += float(align.item())
            totals['student_mi'] += float(mi_from_probs(student_prob.detach()).item())
            totals['balance'] += float(bal.item())
            totals['psnr'] += psnr
            n_batches += 1
        for k in totals:
            totals[k] /= max(n_batches, 1)
        margin = teacher_I - totals['align']
        for k in ['loss', 'recon', 'klz', 'align', 'student_mi', 'balance', 'psnr']:
            history[k].append(totals[k])
        history['margin'].append(margin)
        history['teacher_I'].append(teacher_I)
        print(f"[{cfg.dataset}/{cfg.mode}] epoch={epoch:03d} loss={totals['loss']:.4f} recon={totals['recon']:.4f} align={totals['align']:.4f} I_T={teacher_I:.4f} margin={margin:.4f}")

    probe_acc = eval_probe(model, eval_loader, test_loader, device, cfg.probe_train_max, cfg.probe_test_max)
    if teacher is not None:
        save_recons(model, test_loader, teacher, device, outdir / 'recons.png')
    plot_history(history, outdir / 'metrics.png', f'{cfg.dataset}_{cfg.mode}')
    summary = {
        'dataset': cfg.dataset,
        'mode': cfg.mode,
        'config': asdict(cfg),
        'teacher_I': teacher_I,
        'final_align': history['align'][-1],
        'final_margin': history['margin'][-1],
        'final_student_mi': history['student_mi'][-1],
        'final_balance': history['balance'][-1],
        'final_psnr': history['psnr'][-1],
        'linear_probe': probe_acc,
        'teacher_selection': teacher['selected'] if teacher is not None else None,
    }
    with open(outdir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    with open(outdir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    if teacher is not None:
        with open(outdir / 'teacher_gmm.pkl', 'wb') as f:
            pickle.dump(teacher, f)
        with open(outdir / 'teacher_selection.json', 'w') as f:
            json.dump({'selected': teacher['selected'], 'candidates': teacher.get('candidates', [])}, f, indent=2)
    torch.save({'model': model.state_dict(), 'config': asdict(cfg), 'teacher_I': teacher_I}, outdir / 'checkpoint_last.pt')
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='cifar10', choices=['mnist','fashion_mnist','cifar10', 'cifar100'])
    p.add_argument('--mode', type=str, default='full', choices=['full','noalign','nolate'])
    p.add_argument('--data-root', type=str, default='./data')
    p.add_argument('--outdir', type=str, default='results/main_run')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--warmup-epochs', type=int, default=8)
    p.add_argument('--teacher-k', type=int, default=0)
    p.add_argument('--latent-dim', type=int, default=64)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--teacher-candidate-runs', type=int, default=3)
    p.add_argument('--teacher-n-init', type=int, default=3)
    p.add_argument('--base-channels', type=int, default=64)
    p.add_argument('--beta-kl', type=float, default=1e-4)
    p.add_argument('--lambda-align', type=float, default=1.0)
    p.add_argument('--lambda-bal', type=float, default=0.05)
    p.add_argument('--resume-model', type=str, default='')
    p.add_argument('--resume-teacher', type=str, default='')
    args = p.parse_args()
    return Config(**vars(args))


if __name__ == '__main__':
    cfg = parse_args()
    summary = run(cfg)
    print(json.dumps(summary, indent=2))
