"""Optional differentiable PyTorch backend for :class:`~normet.world_model.latent_wm.SeparableWorldModel`."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._common import _shifted_power, _standardize_apply, _standardize_fit


def fit_torch(self: Any, Y: np.ndarray, X_cal: np.ndarray, X_met: np.ndarray) -> None:
    from ..utils._omp import import_torch

    torch = import_torch()
    import torch.nn as nn

    torch.manual_seed(self.config.seed)
    dev_req = str(self.config.device).lower()
    dev = (
        (
            "cuda"
            if torch.cuda.is_available()
            else (
                "mps"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                else "cpu"
            )
        )
        if dev_req == "auto"
        else dev_req
    )
    self._torch_device = dev

    n, m_dim = Y.shape
    can_power = np.array([float(np.min(Y[:, j])) >= -1e-9 for j in range(m_dim)], dtype=bool)
    init_g = (
        np.clip(float(self.config.fixed_gamma), 1e-3, 1.0 - 1e-3)
        if self.config.fixed_gamma is not None
        else 0.5
    )
    _, self._z_mu, self._z_sd = _standardize_fit(
        np.column_stack(
            [_shifted_power(Y[:, j], init_g if can_power[j] else 1.0) for j in range(m_dim)]
        )
    )
    Zc_np, cal_mu, cal_sd = _standardize_fit(X_cal)
    self._cal_stats = (cal_mu, cal_sd)

    def _t(a: np.ndarray, dt: Any = torch.float32) -> Any:
        return torch.tensor(a, dtype=dt, device=dev)

    t_Y, t_C, t_can_pow, t_z_mu, t_z_sd = (
        _t(Y),
        _t(Zc_np),
        _t(can_power, torch.bool),
        _t(self._z_mu),
        _t(self._z_sd),
    )
    t_W = _t(X_met) if X_met.shape[1] > 0 else torch.empty((n, 0), dtype=torch.float32, device=dev)
    hidden, n_cal, n_met = int(self.config.torch_hidden), Zc_np.shape[1], X_met.shape[1]
    learn_mix, train_gamma = (
        bool(m_dim >= 2 and self.config.learn_mixing and n_met > 0),
        self.config.fixed_gamma is None,
    )

    class _SeparableNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.theta_g = nn.Parameter(
                torch.full((m_dim,), float(np.log(init_g / (1.0 - init_g))), dtype=torch.float32),
                requires_grad=train_gamma,
            )
            n_tri = (m_dim * (m_dim - 1)) // 2
            self.theta_l = nn.Parameter(
                torch.zeros(n_tri, dtype=torch.float32), requires_grad=learn_mix
            )
            self.theta_u = nn.Parameter(
                torch.zeros(n_tri, dtype=torch.float32), requires_grad=learn_mix
            )
            self.cal_head = nn.Linear(n_cal, m_dim)
            self.met_net: nn.Module | None = (
                nn.Sequential(nn.Linear(n_met, hidden), nn.SiLU(), nn.Linear(hidden, m_dim))
                if n_met > 0
                else None
            )

        def gammas_tensor(self) -> Any:
            g = torch.sigmoid(self.theta_g)
            return torch.where(t_can_pow, g, torch.ones_like(g))

        def mix_matrix(self) -> Any:
            eye = torch.eye(m_dim, dtype=torch.float32, device=t_Y.device)
            if not learn_mix:
                return eye
            L, U, kl, ku = eye.clone(), eye.clone(), 0, 0
            for i in range(m_dim):
                for j in range(i):
                    L[i, j], kl = torch.clamp(self.theta_l[kl], -3.0, 3.0), kl + 1
                for j in range(i + 1, m_dim):
                    U[i, j], ku = torch.clamp(self.theta_u[ku], -3.0, 3.0), ku + 1
            return L @ U

        def encode_t(self, y_t: Any) -> Any:
            g, x = self.gammas_tensor()[None, :], torch.clamp(y_t, min=0.0) + 1.0
            log_x, small = torch.log(x), torch.abs(g) < 1e-4
            pow_y = torch.where(
                small,
                log_x * (1.0 + 0.5 * g * log_x),
                (torch.pow(x, g) - 1.0) / torch.where(small, torch.ones_like(g), g),
            )
            return (
                (torch.where(t_can_pow[None, :], pow_y, y_t) - t_z_mu[None, :]) / t_z_sd[None, :]
            ) @ self.mix_matrix().t()

        def forward_actions(self, c_t: Any, w_t: Any) -> tuple[Any, Any]:
            base = self.cal_head(c_t)
            if self.met_net is None or w_t.shape[1] == 0:
                return base, torch.zeros_like(base)
            m_eff = self.met_net(w_t)
            return base, m_eff - m_eff.mean(dim=0, keepdim=True)

    net = _SeparableNet().to(dev)
    n_epochs = max(10, int(self.config.torch_epochs))
    opt = torch.optim.AdamW(net.parameters(), lr=float(self.config.torch_lr), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs, eta_min=max(float(self.config.torch_lr) * 0.05, 1e-4)
    )

    def _corr2(A: Any, B: Any) -> Any:
        if B.shape[1] == 0:
            return torch.tensor(0.0, device=dev)
        Ac, Bc = A - A.mean(dim=0, keepdim=True), B - B.mean(dim=0, keepdim=True)
        return torch.mean(
            (
                (Ac / torch.sqrt(torch.sum(Ac * Ac, dim=0, keepdim=True) + 1e-8)).t()
                @ (Bc / torch.sqrt(torch.sum(Bc * Bc, dim=0, keepdim=True) + 1e-8))
            )
            ** 2
        )

    net.train()
    for _ in range(n_epochs):
        opt.zero_grad()
        S = net.encode_t(t_Y)
        base, m_eff = net.forward_actions(t_C, t_W)
        R = S - (base + m_eff)
        loss = (
            torch.mean(R * R) / torch.clamp(torch.mean(S * S), min=1e-4)
            + self.config.lambda_rc * _corr2(R, t_W)
            + self.config.lambda_het * (_corr2(R * R, t_W) + _corr2(R * R, m_eff.detach()))
            + self.config.lambda_reg * (torch.sum(net.theta_l**2) + torch.sum(net.theta_u**2))
        )
        loss.backward()
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        self._gammas = net.gammas_tensor().detach().cpu().numpy().astype(float)
        self._W = net.mix_matrix().detach().cpu().numpy().astype(float)
        self._W_inv = np.linalg.inv(self._W)
        self._train_met_mean_latent = (
            net.met_net(t_W).detach().cpu().numpy().astype(float).mean(axis=0)
            if (net.met_net is not None and t_W.shape[1] > 0)
            else np.zeros(m_dim, dtype=float)
        )
    self._torch_net = net


def predict_latent_torch(
    self: Any, X_cal: np.ndarray, X_met: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from ..utils._omp import import_torch

    torch = import_torch()
    t_C = torch.tensor(
        _standardize_apply(X_cal, *self._cal_stats),
        dtype=torch.float32,
        device=self._torch_device,
    )
    net = self._torch_net
    with torch.no_grad():
        base = net.cal_head(t_C).detach().cpu().numpy().astype(float)
        m_eff = (
            net.met_net(torch.tensor(X_met, dtype=torch.float32, device=self._torch_device))
            .detach()
            .cpu()
            .numpy()
            .astype(float)
            - self._train_met_mean_latent[None, :]
            if (net.met_net is not None and X_met.shape[1] > 0)
            else np.zeros_like(base)
        )
    return base, m_eff
