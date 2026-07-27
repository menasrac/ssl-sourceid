"""
Design rules:
  * ONE mixing generator, with nonlinearity (eps) and SNR (target_smin) as
    independent axes.
  * The mixing is injected in the training.
  * SIGReg replaces whitening in the loss; whitening/kurtosis are kept as
    diagnostics only.

Hypotheses tested in this code:
  * SIGReg (full Gaussianity) is required; ||Cov-I||^2 alone lets the encoder
    drift into non-Gaussian functions of z that are white but not the sources.
  * Diagonal predictor -> permutation+sign;  full/identity -> subspace only.
  * tau = 1 maximizes the bottleneck curvature for evenly spaced rho ? 
  * Multi-tau with a normalized objective dilutes curvature: a mean never
    exceeds its max. Dead unless the rho spectrum is clustered.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"



# Sources generation

def make_ou_sources(n, T, rhos, burn_in=200, seed=None):
    """Stationary AR(1) / OU sources, unit variance, zero mean.
    Burn-in, so the
    process is stationary from t=0 and truly centered.
    """
    if seed is not None:
        torch.manual_seed(seed)
    rhos = torch.as_tensor(np.asarray(rhos), dtype=torch.float32)
    std = torch.sqrt(1 - rhos ** 2)
    z = torch.zeros(T + burn_in, n)
    z[0] = torch.randn(n)                       # already stationary N(0,1)
    for t in range(1, T + burn_in):
        z[t] = rhos * z[t - 1] + std * torch.randn(n)
    return z[burn_in:]



# Mixing: eps = nonlinearity, target_smin = SNR.  Orthogonal axes.

def _jac_smin(fn, n, V, n_probe=64, seed=7):
    """Mean singular value of the Jacobian, probed on N(0,I)."""
    g = torch.Generator().manual_seed(seed)
    zp = torch.randn(n_probe, n, generator=g)
    S = []
    for i in range(n_probe):
        J = torch.autograd.functional.jacobian(
            lambda u: fn(u).sum(0), zp[i:i + 1]).reshape(V, n)
        S.append(torch.linalg.svdvals(J))
    return torch.stack(S).mean(0)


def make_mixing(n, V, eps=0.0, hidden=256, target_smin=1.77, seed=1234, bias=False):
    """g(z) = gain * (U z + eps * tanh(W z + b) P^T),  U orthonormal.

    bias=False -> tanh(Wz) is ODD: its Hermite expansion has only odd degrees.
                  The dangerous degree-2 contaminant H_2(z_slow) is ABSENT.
    bias=True  -> parity broken, degree-2 present in x.
    This flag is the experiment.
    """
    torch.manual_seed(seed)
    U = torch.linalg.qr(torch.randn(V, n))[0]
    W = torch.randn(hidden, n) / np.sqrt(n)
    P = torch.randn(V, hidden) / np.sqrt(hidden)
    b = torch.randn(hidden) * 0.5 if bias else torch.zeros(hidden)   # drawn ONCE

    def raw(z):
        return z @ U.T + eps * (torch.tanh(z @ W.T + b) @ P.T)       # b captured, fixed

    gain = (target_smin / _jac_smin(raw, n, V)[-1]).item()

    def g(z):
        with torch.no_grad():
            return gain * raw(z)
    g.gain, g.eps, g.raw, g.bias = gain, eps, raw, bias
    return g

def mixing_report(g, n, V, noise_std=0.05, T=20000, rho_range=(0.3, 0.96)):
    """Two numbers that must be reported with every experiment."""
    s = _jac_smin(g.raw, n, V) * g.gain
    z = make_ou_sources(n, T, np.linspace(*rho_range, n), seed=0)
    x = g(z); x = x - x.mean(0)
    Z = torch.cat([z - z.mean(0), torch.ones(T, 1)], 1)
    xh = Z @ torch.linalg.lstsq(Z, x).solution # approximate x with xh = A z + b
    deg1 = (1 - ((x - xh) ** 2).sum() / (x ** 2).sum()).item()
    print(f"  eps={g.eps:<5.2f} cond={s[0]/s[-1]:6.2f}  "
          f"SNR_min={s[-1]/noise_std:6.2f}  deg1_frac={deg1:.4f}  "
          f"nonlin={1-deg1:.4f}")
    return dict(cond=(s[0] / s[-1]).item(), snr_min=(s[-1] / noise_std).item(),
                deg1=deg1)


def make_mlp_mixing(n, V, hidden=256, target_smin=1.77, seed=1234):
    """L'ancien make_random_mixing, mais on ne contrôle pas aussi les params donc je laisse de côté pr l'instant."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(),
                        nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, V))
    for p in net.parameters(): p.requires_grad_(False)
    raw = lambda z: net(z)
    gain = (target_smin / _jac_smin(raw, n, V)[-1]).item()
    def g(z):
        with torch.no_grad(): return gain * raw(z)
    g.gain, g.eps, g.raw = gain, float("nan"), raw
    return g



# Model


class Encoder(nn.Module):
    def __init__(self, V, n, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(V, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n))

    def forward(self, x):
        return self.net(x)                                   # per frame


class SIGReg(nn.Module):
    """Sliced Epps-Pulley. Forces every 1-D projection to N(0,1).

    Strictly stronger than Cov=I: constrains ALL moments, hence forces h(z)
    linear in Gaussian z. This is what ||Cov-I||^2 was missing.
    """
    def __init__(self, n_slices=2048, knots=17, t_max=3.0):
        super().__init__()
        self.n_slices = n_slices
        t = torch.linspace(0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt); w[[0, -1]] = dt    # trapezoid
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-t ** 2 / 2))
        self.register_buffer("weights", w * torch.exp(-t ** 2 / 2))

    def forward(self, z):
        A = F.normalize(torch.randn(z.size(-1), self.n_slices,
                                    device=z.device), dim=0)
        xt = (z @ A).unsqueeze(-1) * self.t                  # (M, slices, knots)
        err = (xt.cos().mean(0) - self.phi) ** 2 + xt.sin().mean(0) ** 2
        return (err @ self.weights).mean() * z.size(0)


class DiagonalPredictor(nn.Module):
    def __init__(self, n):
        super().__init__(); self.d = nn.Parameter(torch.ones(n))

    def forward(self, z):
        return self.d * z                                    # F = diag(d)


class FullPredictor(nn.Module):
    def __init__(self, n):
        super().__init__(); self.F = nn.Linear(n, n, bias=False)

    def forward(self, z):
        return self.F(z)


class IdentityPredictor(nn.Module):
    def forward(self, z):
        return z


def make_predictor(kind, n):
    return {"diag": lambda: DiagonalPredictor(n),
            "full": lambda: FullPredictor(n),
            "identity": lambda: IdentityPredictor()}[kind]()



# Metrics.  R2 = "are the sources present";  MCC = "are they disentangled".
# Never read MCC when R2 < 0.9: there is nothing to disentangle.

def mcc(z_hat, z_true, return_corr=False):
    zh = (z_hat - z_hat.mean(0)) / z_hat.std(0)
    zt = (z_true - z_true.mean(0)) / z_true.std(0)
    C = np.abs((zt.T @ zh).numpy() / len(zt))
    row, col = linear_sum_assignment(-C)
    corr = C[row, col]
    return (corr.mean(), corr) if return_corr else corr.mean()


def subspace_r2(z_hat, z_true):
    A = torch.cat([z_hat, torch.ones(len(z_hat), 1)], 1)     # + intercept
    pred = A @ torch.linalg.lstsq(A, z_true).solution
    return (1 - ((z_true - pred) ** 2).sum()
            / ((z_true - z_true.mean(0)) ** 2).sum()).item()


def whiten_err(z):
    zc = z - z.mean(0)
    cov = (zc.T @ zc) / (len(zc) - 1)
    return (cov - torch.eye(z.shape[1])).pow(2).mean().item()


def excess_kurtosis(z):
    zc = (z - z.mean(0)) / z.std(0)
    return (zc ** 4).mean(0).sub(3).abs().mean().item()



# Training


def lr_at(step, total, base):
    warm = total // 2
    if step < warm:
        return base
    t = (step - warm) / (total - warm)
    return base * 0.5 * (1 + np.cos(np.pi * t))


def sample_pair(x, tau, B):
    t = torch.randint(0, x.shape[0] - tau, (B,), device=x.device)
    return x[t], x[t + tau]


def train(mixing, n=25, V=400, T=20000, tau=1, predictor="diag",
          rho_range=(0.3, 0.96), noise_std=0.05,
          B=256, lam=0.3, lr=3e-4, steps=40000, seed=0,
          n_slices=2048, log_every=2000, n_eval=5000, verbose=True):
    """Returns (encoder, predictor, log). `log` is the point of this function."""
    torch.manual_seed(seed)
    rhos = np.linspace(*rho_range, n)
    z_true = make_ou_sources(n, T, rhos)
    x = (mixing(z_true) + noise_std * torch.randn(T, V)).detach()
    x = (x - x.mean(0)) / x.std(0)          # <- standardisation par voxel
    x = x.to(device)

    z_eval = z_true[:n_eval]                                 # fixed eval slice
    x_eval = x[:n_eval]

    enc = Encoder(V, n).to(device)
    pred = make_predictor(predictor, n).to(device)
    sig = SIGReg(n_slices=n_slices).to(device)
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr)

    log = {k: [] for k in
           ("step", "loss", "align", "sigreg", "mcc", "r2",
            "offset", "whiten", "kurt", "d","z_hat", "z_true")}
    kurt_ref = excess_kurtosis(z_eval)          # plancher: |kurt| des vraies sources
    if verbose:
        print(f"  [ref] |kurt|(z_true) = {kurt_ref:.3f}  <- lire 'kurt' relativement à ça")


    for step in range(steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, steps, lr)

        xt, xtau = sample_pair(x, tau, B)
        zt, ztau = enc(xt), enc(xtau)
        l_align = ((ztau - pred(zt)) ** 2).sum(1).mean() / n  # /n: lam is n-portable
        l_sig = sig(torch.cat([zt, ztau], 0))
        loss = (1 - lam) * l_align + lam * l_sig

        opt.zero_grad(); loss.backward(); opt.step()

        if step % log_every == 0:
            enc.eval()
            with torch.no_grad():
                zh = enc(x_eval).cpu()
            enc.train()
            log["step"].append(step)
            log["loss"].append(loss.item())
            log["align"].append(l_align.item())
            log["sigreg"].append(l_sig.item())
            log["mcc"].append(mcc(zh, z_eval))
            log["r2"].append(subspace_r2(zh, z_eval))
            log["offset"].append(zh.mean(0).abs().mean().item())     # dérive de la moyenne
            log["whiten"].append(whiten_err(zh))
            log["kurt"].append(excess_kurtosis(zh))
            log["z_hat"], log["z_true"] = zh, z_eval 
            if hasattr(pred, "d"):
                log["d"].append(pred.d.detach().cpu().numpy().copy())
            if verbose:
                print(f"  step {step:6d}  loss={loss.item():6.3f}  "
                      f"R2={log['r2'][-1]:.3f}"
                      f"MCC={log['mcc'][-1]:.3f}  off={log['offset'][-1]:.3f}  "
                      f"whiten={log['whiten'][-1]:.4f}  |kurt|={log['kurt'][-1]:.3f}")

    return enc, pred, log, kurt_ref


@torch.no_grad()
def dual_regression(x_all, enc):
    z = enc(x_all) # (T, n), # x_all (T, V)
    return torch.linalg.lstsq(z, x_all).solution.T           # (V, n)


@torch.no_grad()
def rho_from_embedding(zh):
    """rho_i estimé sans ground truth. d(tau)=a^2 rho^tau -> le ratio annule a^2."""
    z = (zh - zh.mean(0)) / zh.std(0)
    d = {}
    for t in (1, 2):
        A, B = z[:-t], z[t:]
        d[t] = ((A - A.mean(0)) * (B - B.mean(0))).mean(0)
    return d[2] / d[1], d[1]          # rho estimé, d brut (atténué)

def plot_rho_scatter(z_hat, z_true, rhos, outdir=".", fname="rho_scatter.png"):
    """Estimated rho (post-hoc, unsupervised) vs true rho."""
    rho_pred, _ = rho_from_embedding(z_hat)
    rho_pred = torch.as_tensor(rho_pred).numpy()

    # Match z_hat coordinates to true sources (perm+sign = gauge freedom)
    zh = (z_hat - z_hat.mean(0)) / z_hat.std(0)
    zt = (z_true - z_true.mean(0)) / z_true.std(0)
    C = np.abs((zt.T @ zh).numpy() / len(zt))
    row, col = linear_sum_assignment(-C)
    x, y, c = np.asarray(rhos)[row], rho_pred[col], C[row, col]
    mae = np.abs(x - y).mean()

    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=.5, zorder=0)
    s = ax.scatter(x, y, c=c, cmap="viridis", vmin=0, vmax=1, s=80, zorder=2,
                   edgecolor="k", linewidth=.4)
    fig.colorbar(s, ax=ax, label=r"|corr| $\hat z_i$ vs $z_i$")
    ax.set_xlabel(r"true $\rho$"); ax.set_ylabel(r"$\hat\rho = d(2)/d(1)$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_title(f"Recovered timescales without supervision\nMAE = {mae:.3f}")
    fig.tight_layout()
    fig.savefig(f"{outdir}/{fname}", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("saved:", f"{outdir}/{fname}", "  MAE =", round(float(mae), 4))
    return x, y


# The one experiment: does identifiability drift, and does eps drive it?

def eps_sweep(eps_list=(0.0, 0.25, 0.5, 1.0), n=25, V=400, steps=40000,
              tau=1, lam=0.3, seed=0, outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs"):
    
    print("Mixings (SNR held constant, eps varies):")
    logs, kurt_refs = {}, {}
    for eps in eps_list:
        g = make_mixing(n, V, eps=eps)
        mixing_report(g, n, V)
        print(f"--- training eps={eps}")
        _, _, log, kurt_ref = train(g, n=n, V=V, tau=tau, lam=lam, steps=steps, seed=seed)
        logs[eps], kurt_refs[eps] = log, kurt_ref

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for eps, log in logs.items():
        for ax, key, name in zip(axes, ("r2", "mcc", "kurt"),
                                 ("subspace $R^2$", "MCC",
                                  "mean $|$excess kurtosis$|$")):
            ax.plot(log["step"], log[key], marker="o", ms=3, label=f"$\\epsilon$={eps}")
            ax.set_xlabel("steps"); ax.set_title(name)

    kr = np.mean(list(kurt_refs.values()))                    # identique pour tous les eps
    axes[2].axhline(kr, color="k", ls="--", alpha=0.6,
                    label=f"$|kurt|(z_{{true}})$ = {kr:.3f}")  # plancher, panneau kurt SEUL
    axes[2].legend(fontsize=8)
    axes[0].set_ylim(0, 1.02); axes[1].set_ylim(0, 1.02)
    axes[0].legend(title="nonlinearity")
    fig.suptitle("Identifiability vs training, at constant SNR", fontweight="bold")
    fig.tight_layout()
    path = f"{outdir}/eps_sweep.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("saved:", path)
    return logs


@torch.no_grad()
def oracle_r2(g, n, V, T=20000, noise_std=0.05, rho_range=(0.3, 0.96), seed=0):
    """Plafond d'information : R2 du MEILLEUR décodeur linéaire x -> z.
    Sans ça, on ne sait pas si un R2 bas vient de la méthode ou du fait que
    l'information n'est simplement plus dans x."""
    torch.manual_seed(seed)
    z = make_ou_sources(n, T, np.linspace(*rho_range, n))
    x = g(z) + noise_std * torch.randn(T, V)
    x = (x - x.mean(0)) / x.std(0)                     # même preprocessing que train()
    X = torch.cat([x, torch.ones(T, 1)], 1)
    pred = X @ torch.linalg.lstsq(X, z).solution
    return (1 - ((z - pred) ** 2).sum()
            / ((z - z.mean(0)) ** 2).sum()).item()


def snr_sweep(snr_list=(35, 20, 10, 5, 2, 1, 0.5), eps=0.5, n=25, V=400,
              steps=20000, tau=1, lam=0.3, seed=0, noise_std=0.05, outdir="."):
    """MCC / R2 vs SNR_min.  SNR_min = s_min(J) / noise_std, réglé via target_smin.
    C'est la carte de faisabilité : au-dessous de quel SNR la méthode meurt."""
    rows = []
    for snr in snr_list:
        g = make_mixing(n, V, eps=eps, target_smin=snr * noise_std)
        rep = mixing_report(g, n, V, noise_std=noise_std)
        orc = oracle_r2(g, n, V, noise_std=noise_std, seed=seed)
        print(f"--- SNR_min={snr}   oracle R2 (linéaire) = {orc:.3f}")
        _, _, log, _ = train(g, n=n, V=V, tau=tau, lam=lam, steps=steps,
                             seed=seed, noise_std=noise_std, verbose=False)
        # moyenne des 3 derniers points : réduit le bruit de mesure
        r2 = float(np.mean(log["r2"][-3:]))
        mc = float(np.mean(log["mcc"][-3:]))
        rows.append(dict(snr=snr, r2=r2, mcc=mc, oracle=orc, **rep))
        print(f"    R2={r2:.3f}  MCC={mc:.3f}  (oracle {orc:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    s = [r["snr"] for r in rows]
    axes[0].plot(s, [r["r2"] for r in rows], "o-", label="SSL")
    axes[0].plot(s, [r["oracle"] for r in rows], "k--", alpha=.6,
                 label="oracle linéaire (plafond)")
    axes[0].set_title("subspace $R^2$"); axes[0].legend()
    axes[1].plot(s, [r["mcc"] for r in rows], "o-")
    axes[1].set_title("MCC")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("SNR$_{min}$ = $s_{min}(J)/\\sigma$")
        ax.set_ylim(0, 1.02); ax.axvline(35, color="grey", ls=":", alpha=.5)
    fig.suptitle(f"Faisabilité vs SNR (n={n}, $\\epsilon$={eps}, $\\tau$=1)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{outdir}/snr_sweep.png", dpi=150, bbox_inches="tight")
    print("saved:", f"{outdir}/snr_sweep.png")
    
    return rows


def kappa_min(taus, rhos):
    """Courbure du goulot : min_ij (rho_i^tau - rho_j^tau)^2. C'est ce qui gouverne le MCC."""
    rhos = np.asarray(rhos)
    iu = np.triu_indices(len(rhos), 1)
    #print(iu)
    return np.array([((rhos**t)[:, None] - (rhos**t)[None, :])[iu].min() ** 2
                     if False else (((rhos**t)[:, None] - (rhos**t)[None, :])**2)[iu].min()
                     for t in taus])


def tau_sweep(taus=(1, 2, 3, 4, 6, 8), n=25, V=400, eps=0.5, lam=0.3,
              steps=20000, seed=0, rho_range=(0.3, 0.96), outdir="."):
    """R2 / MCC vs tau. Mixing is built ONCE: only tau changes."""
    g = make_mixing(n, V, eps=eps)                 # outside loop -> no confounding
    #mixing_report(g, n, V)
    rhos = np.linspace(*rho_range, n)

    rows = []
    for tau in taus:
        _, _, log, _ = train(g, n=n, V=V, tau=tau, lam=lam, steps=steps, seed=seed,
                             rho_range=rho_range, predictor="diag", verbose=False)
        r2 = float(np.mean(log["r2"][-3:]))        # average of last 3 points
        mc = float(np.mean(log["mcc"][-3:]))
        rows.append((tau, r2, mc))
        print(rows)
        print(f"  tau={tau:<3} R2={r2:.3f}  MCC={mc:.3f}")

    t = np.array([r[0] for r in rows])
    km = kappa_min(t, rhos)
    #gt = rhos.min()**t - rhos.max()**(2*t)         # linearity gap as function of tau

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(t, [r[1] for r in rows], "o-")
    axes[0].set_title("subspace $R^2$")
    axes[1].plot(t, [r[2] for r in rows], "o-", label="MCC (measured)")
    ax2 = axes[1].twinx()
    ax2.plot(t, km, "s--", color="crimson", alpha=.6, label=r"$\kappa_{min}(\tau)$")
    ax2.set_yscale("log"); ax2.set_ylabel(r"$\kappa_{min}$  (theory)", color="crimson")
    axes[1].set_title("MCC  vs  bottleneck curvature")
    axes[1].legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.set_xlabel(r"$\tau$ (lag)"); ax.set_ylim(0, 1.02)
    fig.suptitle(f"n={n}, $\\epsilon$={eps}, $\\lambda$={lam}, {steps} steps",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{outdir}/tau_sweep.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("saved:", f"{outdir}/tau_sweep.png")
    #print("g(tau) =", np.round(gt, 3))
    return rows


if __name__ == "__main__":
    # SETUP: 8 sources, 400 voxels, tau=4, lam=0.3, 20k steps
    # for pred in ("diag", "full", "identity"):
    #     print(f"=== predictor={pred}")
    #     g = make_mixing(8, 400, eps=0.5)
    #     train(g, n=8, tau=4, lam=0.3, steps=20000, seed=0, predictor=pred)

    # g = make_mixing(8, 400, eps=0.5)
    # enc, pred, log, kurt_ref = train(g, n=8, tau=4, lam=0.3, steps=10000, seed=0, predictor="diag",rho_range=(0.51, 0.7))
    # z_hat = log["z_hat"]
    # rho_pred, d = rho_from_embedding(z_hat)
    # print(f"=== rho_pred={rho_pred} ")
    # # scatter plot 

    # rhos = np.linspace(0.3, 0.96, 8)
    # plot_rho_scatter(z_hat, log["z_true"], rhos,
    #                  outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs",fname="rho_scatter_window.png")

    # SETUP : 25 sources, tau_sweep, eps=0.5, lam=0.3, 20k steps
    tau_sweep(taus=(1, 2, 3, 4, 6, 8), n=25, V=400, eps=0.5, lam=0.3, steps=20000,
              seed=0, rho_range=(0.3, 0.96), outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs")


    # SETUP MLP mixing
    # g_mlp = make_mlp_mixing(8, 400)
    # enc, pred, log, kurt_ref = train(g_mlp, n=8, tau=4, lam=0.3, steps=20000, seed=0, predictor="diag")
    # z_hat = log["z_hat"]
    # rho_pred, d = rho_from_embedding(z_hat)
    # print(f"=== rho_pred={rho_pred} ")
    # rhos = np.linspace(0.3, 0.96, 8)
    # plot_rho_scatter(z_hat, log["z_true"], rhos,
    #                  outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs",fname="rho_scatter_mlp.png")



    #SETUP: 25 sources, 400 voxels, tau=1, lam=0.3, 40k steps
    # g = make_mlp_mixing(25, 400)
    # enc, pred, log, kurt_ref = train(g, n=25, tau=1, lam=0.3, steps=40000, seed=0, predictor="diag")
    # z_hat = log["z_hat"]
    # rho_pred, d = rho_from_embedding(z_hat)
    # print(f"=== rho_pred={rho_pred} ")
    # # scatter plot 

    # rhos = np.linspace(0.3, 0.96, 25)
    # plot_rho_scatter(z_hat, log["z_true"], rhos,
    #                  outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs",fname="rho_scatter_25_mlp.png")




    #SETUP: 25 sources mais rho uniform, 400 voxels, tau=1, lam=0.3, 40k steps
    # rhos = np.full(25, 0.8)
    # g = make_mixing(25, 400)
    # enc, pred, log, kurt_ref = train(g, n=25, tau=4, lam=0.3, steps=40000, seed=0, predictor="diag", rho_range=(0.8, 0.8))
    # z_hat = log["z_hat"]
    # rho_pred, d = rho_from_embedding(z_hat)
    # print(f"=== rho_pred={rho_pred} ")
    # # scatter plot 

    # plot_rho_scatter(z_hat, log["z_true"], rhos,
    #                  outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs",fname="rho_scatter_uniform_25.png")


    
    # STEP 0  sanity: eps=0 must reproduce the linear baseline
    #           (expect R2 ~ 0.98, MCC ~ 0.82 at n=25, tau=1, lam=0.3)
    # g = make_mixing(n=25, V=400, eps=0.0)
    # mixing_report(g, 25, 400)
    # train(g, n=25, tau=1, lam=0.3, steps=80000, seed=0)

    # g = make_mlp_mixing(25, 400)
    # train(g, n=25, tau=4, lam=0.3, steps=40000, seed=2, rho_range=(0.1, 0.96))




    # STEP 1  the figure.  Uncomment once STEP 0 checks out.
    # eps_sweep(eps_list=(0.0, 0.25, 0.5, 1.0), steps=40000, outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs")


    # for bias in (False, True):
    #     g = make_mixing(25, 400, eps=1.0, bias=bias)
    #     mixing_report(g, 25, 400)
    #     print(f"=== eps=1.0  bias={bias}")
    #     train(g, n=25, tau=1, lam=0.3, steps=40000, seed=0)

    # g = make_mlp_mixing(25, 400)
    # for rr in ((0.93, 0.96), (0.91, 0.96)):   # 0.9216 = rho_max² : au-dessus / en dessous
    #     print(f"=== rho_range={rr}")
    #     train(g, n=25, tau=1, lam=0.3, steps=40000, seed=2, rho_range=rr)

    # snr_sweep(eps=0.5, n=25, steps=20000,
    #       outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs") 


    # SETUP tau sweep: 25 sources, 400 voxels, eps=0.5, lam=0.3, 20k steps
    # tau_sweep(taus=(1, 2, 3, 4, 6, 8, 10), n=25, V=400, eps=0.5, lam=0.3, steps=20000,
    #           seed=0, rho_range=(0.3, 0.96),
    #           outdir="/home/rm283713/rm283713/Program/Runs/05_fMRI_LeJEPA/Outputs")