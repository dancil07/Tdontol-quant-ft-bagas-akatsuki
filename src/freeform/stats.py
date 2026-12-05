"""Statistics for the freeform stage: input Hessians per shared-input group and sampled-label Fisher information."""
from dataclasses import dataclass

import torch

from src.core import blocks as B
from src.core import constants
from src.core.model import block_modules, linear_modules


def input_groups(block: torch.nn.Module, linears: dict[str, torch.nn.Linear], hidden: torch.Tensor,
                 kwargs: dict) -> list[list[str]]:
    """Group the linears of a block by the input tensor they share (q, k, v read one tensor; gate and up another)."""
    kept: dict[str, torch.Tensor] = {}  # references are held so that no address is reused during the grouping
    handles = []

    def make_hook(name):
        def hook(module, args):
            kept[name] = args[0].detach()
        return hook

    try:
        for name, lin in linears.items():
            handles.append(lin.register_forward_pre_hook(make_hook(name)))
        with torch.no_grad():
            B.run_block(block, hidden, kwargs)
    finally:
        for h in handles:
            h.remove()
    by_key: dict[tuple, list[str]] = {}
    for name, x in kept.items():
        by_key.setdefault((x.data_ptr(), tuple(x.shape)), []).append(name)
    groups = [sorted(g) for g in by_key.values()]
    groups.sort(key=lambda g: g[0])
    return groups


class HessianSum:
    def __init__(self, n: int, device):
        self.total = torch.zeros(n, n, dtype=torch.float64, device=device)
        self.rows = 0
        self.n = n

    def add(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.n).float()
        self.total += (x.T @ x).double()
        self.rows += x.shape[0]

    def result(self) -> torch.Tensor:
        return (self.total / max(self.rows, 1)).float()


def accumulate_block(block, groups: list[list[str]], linears, hidden: torch.Tensor, kwargs: dict,
                     rows_per_call: int) -> dict[str, torch.Tensor]:
    sums = {g[0]: HessianSum(linears[g[0]].in_features, hidden.device) for g in groups}
    handles = []

    def make_hook(key):
        def hook(module, args):
            sums[key].add(args[0])
        return hook

    try:
        for g in groups:
            handles.append(linears[g[0]].register_forward_pre_hook(make_hook(g[0])))
        with torch.no_grad():
            for start in range(0, hidden.shape[0], rows_per_call):
                B.run_block(block, hidden[start:start + rows_per_call], kwargs)
    finally:
        for h in handles:
            h.remove()
    return {k: s.result() for k, s in sums.items()}


def _inverse_factor(h: torch.Tensor, dead: torch.Tensor, damping: float, dtype: torch.dtype) -> torch.Tensor:
    n = h.shape[0]
    hh = h.to(dtype).clone()
    hh[dead, :] = 0
    hh[:, dead] = 0
    idx = torch.arange(n, device=h.device)
    hh[idx[dead], idx[dead]] = 1
    hh[idx, idx] += damping
    low = torch.linalg.cholesky(hh)
    inv = torch.cholesky_inverse(low)
    inv[dead, :] = 0  # the dead block is exactly decoupled, keep it exact against rounding noise
    inv[:, dead] = 0
    inv[idx[dead], idx[dead]] = 1.0 / hh[idx[dead], idx[dead]]
    return torch.linalg.cholesky(inv, upper=True)


def prepare_hessian(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (upper Cholesky factor U of the damped inverse Hessian, U^T U = H^-1; dead column mask; original diagonal)."""
    if not bool(torch.isfinite(h).all()):
        raise ValueError("the Hessian holds values that are not finite")
    diag = torch.diagonal(h).clone().float()
    h64 = h.double()
    d64 = torch.diagonal(h64)
    dead = d64 <= constants.DEAD_FEATURE_RATIO * d64.median()
    live = d64[~dead]
    base = float(live.mean()) if live.numel() else 1.0
    damping = constants.HESSIAN_DAMPING * base
    cuda = h.device.type == "cuda"
    if cuda:
        try:
            u = _inverse_factor(h64.float(), dead, damping, torch.float32)
            if bool(torch.isfinite(u).all()):
                return u.float(), dead, diag
        except (torch.linalg.LinAlgError, RuntimeError):
            pass
    for attempt in range(7):  # the first try plus at most 6 retries with the damping times 10 each
        try:
            u = _inverse_factor(h64, dead, damping * 10 ** attempt, torch.float64)
            if bool(torch.isfinite(u).all()):
                return u.float(), dead, diag
        except (torch.linalg.LinAlgError, RuntimeError):
            pass
    raise ValueError("the Hessian could not be factorised even with a damping 10^6 times larger")


@dataclass
class Fisher:
    rows: dict[str, torch.Tensor]    # per block linear: float32 [out], per-token mean of the squared output gradient
    head_rows: torch.Tensor          # float32 [vocab]: per-token mean of p (1 - p)
    head_input: torch.Tensor         # float32 [hidden, hidden]: second moment of the head input
    embed_rows: torch.Tensor         # float32 [vocab]
    embed_cols: torch.Tensor         # float32 [hidden]
    tokens: int


def collect_fisher(model, ms, sequences: torch.Tensor, rows_per_call: int, generator: torch.Generator) -> Fisher:
    blocks = block_modules(model, ms)
    linears = linear_modules(model, ms)
    dev = next(model.parameters()).device
    vocab, hidden = ms.vocab, ms.hidden
    seed = int(torch.randint(0, 2 ** 62, (1,), generator=generator))  # device: the caller's generator is on the CPU
    sample_gen = torch.Generator(device=dev).manual_seed(seed)
    row_sums = {n: torch.zeros(m.out_features, dtype=torch.float64, device=dev) for n, m in linears.items()}
    head_rows = torch.zeros(vocab, dtype=torch.float64, device=dev)
    embed_rows = torch.zeros(vocab, dtype=torch.float64, device=dev)
    embed_cols = torch.zeros(hidden, dtype=torch.float64, device=dev)
    head_sum = HessianSum(hidden, dev)
    holder: dict = {}
    handles = []

    def make_back(name):
        def hook(module, grad_input, grad_output):
            g = grad_output[0].detach().float()
            row_sums[name] += g.pow(2).reshape(-1, g.shape[-1]).sum(0).double()
        return hook

    def embed_hook(module, args, output):
        output.requires_grad_(True)
        holder["embed"] = output

    def head_hook(module, args):
        head_sum.add(args[0])

    try:
        for name, lin in linears.items():
            handles.append(lin.register_full_backward_hook(make_back(name)))
        handles.append(model.get_input_embeddings().register_forward_hook(embed_hook))
        handles.append(model.get_output_embeddings().register_forward_pre_hook(head_hook))
        with torch.enable_grad():
            for start in range(0, sequences.shape[0], rows_per_call):
                ids = sequences[start:start + rows_per_call].to(dev)
                logits = model(ids, use_cache=False).logits.float()
                logp = torch.log_softmax(logits, -1)
                with torch.no_grad():
                    p = logp.exp()
                    head_rows += (p * (1 - p)).reshape(-1, vocab).sum(0).double()
                    y = torch.multinomial(p.reshape(-1, vocab), 1, generator=sample_gen).reshape(ids.shape)
                loss = -logp.gather(-1, y.unsqueeze(-1)).sum()
                loss.backward()
                g = holder["embed"].grad.detach().float()
                g2 = g.pow(2)
                embed_rows.index_add_(0, ids.reshape(-1), g2.mean(-1).reshape(-1).double())
                embed_cols += g2.reshape(-1, hidden).sum(0).double()
                holder.clear()
                del logits, logp, p, loss
    finally:
        for h in handles:
            h.remove()
    tokens = int(sequences.shape[0] * sequences.shape[1])
    return Fisher(rows={n: (s / tokens).float() for n, s in row_sums.items()},
                  head_rows=(head_rows / tokens).float(), head_input=head_sum.result(),
                  embed_rows=(embed_rows / tokens).float(), embed_cols=(embed_cols / tokens).float(),
                  tokens=tokens)
