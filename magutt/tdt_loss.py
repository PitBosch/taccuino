"""Vectorised TDT (token-and-duration transducer) loss in plain PyTorch, for CPU training.

NeMo's TDT loss is numba-CUDA only ("TDT is not yet implemented for non CUDA computation"), and its pure-PyTorch
reference (TDTLossPytorch) is a scalar triple loop hard-wired to .cuda(). This version loops over frames only:
inside a frame, duration-0 emissions form a linear recurrence over u, solved with a log-cumsum-exp.

Recurrence (TDT paper, eq. 7): alpha(0,0) = 0;
  alpha(t,u) = logsumexp( alpha(t-l,u)   + blank(t-l,u)  + dur(t-l,u,l)   for l in durations, l >= 1,
                          alpha(t-l,u-1) + emit(t-l,u-1) + dur(t-l,u-1,l) for l in durations )
  log P = logsumexp_{l >= 1} alpha(T-l,U) + blank(T-l,U) + dur(T-l,U,l)
Label log-probs use logit under-normalisation (log_softmax - sigma), as NeMo's TDT loss. omega (mixing in the
plain RNNT loss) is not implemented.
"""
import torch

NEG = -1.0e4


def tdt_loss(logits, labels, act_lens, label_lens, blank, durations, sigma=0.0, reduction="mean_volume"):
    """logits: (B, T, U+1, V+1+len(durations)) raw joint outputs (vocab incl. blank, then duration logits)."""
    B, T, U1, _ = logits.shape
    nd = len(durations)
    lab = logits[..., :-nd]
    lse = torch.logsumexp(lab, dim=-1)                               # (B,T,U1)
    blank_lp = lab[..., blank] - lse - sigma                        # (B,T,U1)
    U = U1 - 1
    if U > 0:
        idx = labels[:, None, :U, None].expand(B, T, U, 1)
        emit_lp = lab[:, :, :U, :].gather(-1, idx).squeeze(-1) - lse[:, :, :U] - sigma   # (B,T,U)
    else:
        emit_lp = lab.new_zeros(B, T, 0)
    dur = torch.log_softmax(logits[..., -nd:], dim=-1)              # (B,T,U1,nd)
    return tdt_from_terms(blank_lp, emit_lp, dur, act_lens, label_lens, durations, reduction)


def tdt_from_terms(blank_lp, emit_lp, dur, act_lens, label_lens, durations, reduction="mean_volume"):
    """Same loss from the per-node terms: blank_lp (B,T,U1), emit_lp (B,T,U), dur (B,T,U1,nd) log-probs.
    Out-of-lattice nodes may be filled with NEG (used by the banded joint)."""
    B, T, U1 = blank_lp.shape
    U = U1 - 1
    lab = blank_lp
    alphas = []
    zero_n = durations.index(0) if 0 in durations else None
    for t in range(T):
        A = lab.new_full((B, U1), NEG)
        if t == 0:
            A = torch.cat([lab.new_zeros(B, 1), A[:, 1:]], dim=1)
        for n, l in enumerate(durations):
            if l < 1 or t - l < 0:
                continue
            prev = alphas[t - l]
            A = torch.logaddexp(A, prev + blank_lp[:, t - l] + dur[:, t - l, :, n])
            if U > 0:
                e = prev[:, :-1] + emit_lp[:, t - l] + dur[:, t - l, :U, n]
                A = torch.cat([A[:, :1], torch.logaddexp(A[:, 1:], e)], dim=1)
        if zero_n is not None and U > 0:
            c = emit_lp[:, t] + dur[:, t, :U, zero_n]                    # (B,U)
            C = torch.cat([lab.new_zeros(B, 1), torch.cumsum(c, dim=1)], dim=1)   # (B,U1)
            A = C + torch.logcumsumexp(A - C, dim=1)
        alphas.append(A)
    alpha = torch.stack(alphas, dim=1)                                 # (B,T,U1)
    ar = torch.arange(B)
    ll = []
    for n, l in enumerate(durations):
        if l < 1:
            continue
        tt = act_lens - l
        ok = tt >= 0
        tt = tt.clamp(min=0)
        v = alpha[ar, tt, label_lens] + blank_lp[ar, tt, label_lens] + dur[ar, tt, label_lens, n]
        ll.append(torch.where(ok, v, torch.full_like(v, NEG)))
    logp = torch.logsumexp(torch.stack(ll), dim=0)
    losses = -logp
    if reduction == "none":
        return losses
    if reduction == "mean_volume":
        return losses.sum() / label_lens.sum().clamp(min=1)
    if reduction == "mean":
        return (losses / label_lens.clamp(min=1)).mean()
    return losses.sum()


def _reference(logits, labels, act_lens, label_lens, blank, durations, sigma):
    """Scalar loop following NeMo's TDTLossPytorch, for testing only."""
    nd = len(durations)
    lab = torch.log_softmax(logits[..., :-nd], -1) - sigma
    dur = torch.log_softmax(logits[..., -nd:], -1)
    out = []
    for b in range(logits.shape[0]):
        T, U = int(act_lens[b]), int(label_lens[b])
        al = [[None] * (U + 1) for _ in range(T)]
        for t in range(T):
            for u in range(U + 1):
                terms = [torch.tensor(0.0)] if (t == 0 and u == 0) else []
                for n, l in enumerate(durations):
                    if t - l >= 0 and l > 0 and al[t - l][u] is not None:
                        terms.append(al[t - l][u] + lab[b, t - l, u, blank] + dur[b, t - l, u, n])
                    if u > 0 and t - l >= 0 and al[t - l][u - 1] is not None:
                        terms.append(al[t - l][u - 1] + lab[b, t - l, u - 1, labels[b, u - 1]] + dur[b, t - l, u - 1, n])
                al[t][u] = torch.logsumexp(torch.stack(terms), 0) if terms else None
        fin = [al[T - l][U] + lab[b, T - l, U, blank] + dur[b, T - l, U, n]
               for n, l in enumerate(durations) if l > 0 and T - l >= 0 and al[T - l][U] is not None]
        out.append(-torch.logsumexp(torch.stack(fin), 0))
    return torch.stack(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    durs = [0, 1, 2, 3, 4]
    B, T, U, V = 3, 9, 4, 6
    x = torch.randn(B, T, U + 1, V + 1 + len(durs), dtype=torch.float64)
    y = torch.randint(0, V, (B, U))
    tl = torch.tensor([9, 7, 5])
    ul = torch.tensor([4, 2, 3])
    a = tdt_loss(x, y, tl, ul, blank=V, durations=durs, sigma=0.02, reduction="none")
    r = _reference(x, y, tl, ul, blank=V, durations=durs, sigma=0.02)
    print("vectorised", a.tolist())
    print("reference ", r.tolist())
    assert torch.allclose(a, r, atol=1e-6), "mismatch"
    x.requires_grad_(True)
    tdt_loss(x, y, tl, ul, blank=V, durations=durs, sigma=0.02).backward()
    assert torch.isfinite(x.grad).all()
    print("OK")
