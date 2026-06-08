"""
two_timescale_agree.py — production-grade PyTorch implementation.

This is the best PROVABLY NON-DEGENERATE mechanism found in the geometry study
(geometry_lab.py): a measured 26.3% of its update coordinates flip sign relative to Adam, so it
cannot be written as AdamW(lr * c) (a positive gain — scalar or per-coordinate — can never flip a
sign; gain-based methods such as AgreeAdam/SNRGate measured exactly 0.0%).

HONEST STATUS (read this): on the controlled tasks that could actually be run, its ~10% edge over
AdamW was statistically indistinguishable from simply using a ~1.5x larger learning rate. It is
therefore delivered as a geometric, minimal-overhead CANDIDATE to validate with a fair
(best-lr-per-optimizer, multi-seed) benchmark — NOT as an established AdamW-beater. Orthogonal
momentum (OrthoAdam) was tested and REJECTED: its optimal strength was 0 (it strictly hurt).
"""
from typing import List
import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer


class TwoTimescaleAgree(Optimizer):
    r"""Agreement-gated two-timescale momentum.

    Maintains a fast EMA m_f (beta_fast) and a slow EMA m_s (beta_slow) of the gradient, plus the
    usual second-moment v (beta2). Per coordinate the update DIRECTION is the fast momentum where
    the fast and slow momenta AGREE in sign, and the conservative slow momentum where they DISAGREE;
    the step is then Adam-preconditioned by 1/sqrt(v). Switching between two different directional
    estimates (rather than scaling one) is what changes the optimization geometry and breaks the
    AdamW(lr * c) symmetry. Decoupled weight decay is applied exactly as in AdamW.

    Math (per coordinate, bias-corrected hats):
        m_f <- b_f m_f + (1-b_f) g
        m_s <- b_s m_s + (1-b_s) g
        v   <- b2  v   + (1-b2 ) g^2
        d   = where( sign(m_f_hat) == sign(m_s_hat), m_f_hat, m_s_hat ) / (sqrt(v_hat) + eps)
        p   <- p - lr * wd * p            # decoupled weight decay
        p   <- p - lr * d

    Complexity: O(n) per step, fully elementwise (no reductions, no matmuls).
    State buffers: 3 (m_f, m_s, v). This is the minimum for a two-timescale mechanism; it is one
    buffer more than AdamW. If a 2-buffer geometric method is mandatory, none in the study beat
    AdamW, so AdamW remains the right default there.

    Args:
        params: iterable of params or param groups.
        lr (float): learning rate. Default 1e-3 (a standard Adam-scale default; TUNE per model —
            the study's best lr was task-specific and is not a universal value).
        betas (Tuple[float,float,float]): (beta_fast, beta_slow, beta2). Default (0.9, 0.99, 0.999),
            the values used in the multi-seed study. beta_slow > beta_fast is required for the
            agreement signal to be meaningful.
        eps (float): denominator epsilon. Default 1e-8.
        weight_decay (float): decoupled (AdamW-style) weight decay. Default 0.01.
        maximize (bool): maximize the objective instead of minimizing. Default False.
    """

    def __init__(self, params, lr: float = 1e-3,
                 betas=(0.9, 0.99, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01, maximize: bool = False):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        bf, bs, b2 = betas
        for nm, b in (("beta_fast", bf), ("beta_slow", bs), ("beta2", b2)):
            if not 0.0 <= b < 1.0:
                raise ValueError(f"Invalid {nm}: {b}")
        if not bs > bf:
            raise ValueError(f"Require beta_slow ({bs}) > beta_fast ({bf}) for a meaningful timescale gap")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, maximize=maximize)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            bf, bs, b2 = group["betas"]
            lr = group["lr"]; eps = group["eps"]
            wd = group["weight_decay"]; maximize = group["maximize"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if maximize:
                    grad = -grad
                if grad.is_sparse:
                    raise RuntimeError("TwoTimescaleAgree does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m_fast"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["m_slow"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                m_fast, m_slow, v = state["m_fast"], state["m_slow"], state["v"]
                state["step"] += 1
                t = state["step"]

                # EMAs
                m_fast.mul_(bf).add_(grad, alpha=1 - bf)
                m_slow.mul_(bs).add_(grad, alpha=1 - bs)
                v.mul_(b2).addcmul_(grad, grad, value=1 - b2)

                # bias correction
                bc_f = 1 - bf ** t
                bc_s = 1 - bs ** t
                bc_2 = 1 - b2 ** t
                m_fast_hat = m_fast / bc_f
                m_slow_hat = m_slow / bc_s
                denom = (v / bc_2).sqrt_().add_(eps)

                # agreement-gated DIRECTION (this is the geometric, non-degenerate step)
                agree = (m_fast_hat * m_slow_hat) > 0
                direction = torch.where(agree, m_fast_hat, m_slow_hat)

                # decoupled weight decay (AdamW), then the step
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.addcdiv_(direction, denom, value=-lr)

        return loss
