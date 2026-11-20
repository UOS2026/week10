# ===== YOUR IMPUTATION: confidence-weighted Feature Propagation (+ options) =====
# Uses ONLY the observed rows of x_observed and the fixed graph (EDGE_INDEX / A_SYM).
# Never touches X_FULL or any label. Every option below is a Validation-selected
# hyperparameter stored in OPTIMIZED_CONFIGS (config keys listed in IMPUTE_DEFAULTS).
IMPUTE_DEFAULTS = dict(
    impute="fp",          # "mean" (starter) | "fp" (Feature Propagation) | "pcfi" (confidence-weighted FP)
    prop_norm="rw",       # propagation matrix: "rw" = D^-1 A (row-stochastic), "sym" = D^-1/2 A D^-1/2
    self_loops=False,     # include self-loops in the propagation graph
    prop_steps=40,        # number of diffusion steps (observed rows are reset after every step)
    alpha=0.9,            # pcfi: pseudo-confidence base, confidence = alpha ** (hop distance to an observed node)
    beta=0.0,             # pcfi: strength of the inter-channel (feature-correlation) refinement
    init="zero",          # starting value of missing rows before diffusion: "zero" | "mean"
    scale="none",         # rescale imputed rows: "none" | "l1" (match mean L1 norm of observed rows)
    struct="none",        # structural encoding for missing rows: "none" | "lap" (normalized-adjacency eigvecs)
    struct_dim=0,         # number of eigenvectors
    struct_gamma=1.0,     # magnitude of the structural encoding
    struct_cols="dead",   # "dead" = columns that are zero for every observed node | "proj" = random projection
)


def impute_settings(config):
    return {k: config.get(k, v) for k, v in IMPUTE_DEFAULTS.items()}


def _graph_edges(self_loops):
    """Directed edge list (both directions) of the fixed graph, optionally without self-loops."""
    row, col = EDGE_INDEX[0], EDGE_INDEX[1]
    if not self_loops:
        keep = row != col
        row, col = row[keep], col[keep]
    return row, col


def _propagation_matrix(row, col, weight, norm):
    deg = torch.zeros(N, device=weight.device, dtype=weight.dtype).scatter_add_(0, row, weight)
    if norm == "rw":
        value = weight / deg[row].clamp_min(1e-12)
    elif norm == "sym":
        inv_sqrt = deg.clamp_min(1e-12).rsqrt()
        value = weight * inv_sqrt[row] * inv_sqrt[col]
    else:
        raise ValueError("prop_norm must be 'rw' or 'sym'")
    return torch.sparse_coo_tensor(torch.stack([row, col]), value, (N, N)).coalesce()


def hop_distance(observed_rows):
    """Shortest-path hop count from every node to its nearest observed node (BFS on the graph)."""
    row, col = _graph_edges(False)
    dist = torch.full((N,), -1, dtype=torch.long, device=observed_rows.device)
    dist[observed_rows] = 0
    frontier = observed_rows.clone()
    hop = 0
    while frontier.any():
        hop += 1
        reached = torch.zeros_like(frontier)
        reached[row[frontier[col]]] = True
        new = reached & (dist < 0)
        dist[new] = hop
        frontier = new
    dist[dist < 0] = hop + 1  # unreachable (cannot happen in the LCC)
    return dist.float()


def feature_propagation(x_observed, observed_rows, s):
    """FP (Rossi et al., 2022) / PCFI-style (Um et al., 2023) diffusion with observed rows clamped."""
    row, col = _graph_edges(bool(s["self_loops"]))
    weight = torch.ones(row.numel(), device=x_observed.device, dtype=x_observed.dtype)
    if s["impute"] == "pcfi":
        # Messages from neighbours closer to observed nodes get larger weight:
        # w_ij = alpha ** (S_j - S_i + 1), S = hop distance to the nearest observed node.
        dist = hop_distance(observed_rows)
        weight = float(s["alpha"]) ** (dist[col] - dist[row] + 1.0)
    prop = _propagation_matrix(row, col, weight, s["prop_norm"])
    x = x_observed.clone()
    if s["init"] == "mean":
        x[~observed_rows] = x_observed[observed_rows].mean(dim=0)
    for _ in range(int(s["prop_steps"])):
        x = torch.sparse.mm(prop, x)
        x[observed_rows] = x_observed[observed_rows]
    if s["impute"] == "pcfi" and float(s["beta"]) > 0:
        # Inter-channel refinement: low-confidence nodes borrow from positively correlated channels.
        z = x - x.mean(dim=0, keepdim=True)
        std = z.std(dim=0)
        active = std > 1e-12
        corr = torch.zeros(D, D, device=x.device, dtype=x.dtype)
        za = z[:, active] / std[active]
        corr[active[:, None] & active[None, :]] = ((za.T @ za) / (N - 1)).reshape(-1)
        corr.fill_diagonal_(0.0)
        corr.clamp_min_(0.0)
        corr = corr / corr.sum(dim=0, keepdim=True).clamp_min(1e-12)
        confidence = float(s["alpha"]) ** hop_distance(observed_rows)
        mix = (float(s["beta"]) * (1.0 - confidence)).clamp(0.0, 1.0)[:, None]
        x = (1.0 - mix) * x + mix * (x @ corr)
        x[observed_rows] = x_observed[observed_rows]
    return x


_EIG_CACHE = {}


def structural_encoding(k):
    """Top non-trivial eigenvectors of the normalized adjacency (graph structure only), unit variance."""
    if "vecs" not in _EIG_CACHE:  # graph is fixed: decompose once (CPU float64, deterministic)
        _, vecs = torch.linalg.eigh(A_SYM.to_dense().double().cpu())   # ascending eigenvalues
        vecs = vecs.flip(1)[:, 1:]                                     # drop the trivial top eigenvector
        sign = torch.sign(vecs[vecs.abs().argmax(dim=0), torch.arange(vecs.shape[1])])
        _EIG_CACHE["vecs"] = vecs * sign * (N ** 0.5)
    return _EIG_CACHE["vecs"][:, :k].to(device=A_SYM.device, dtype=torch.float32)


@torch.no_grad()
def custom_impute(x_observed, observed_rows, config):
    """Graph-based imputation using only observed rows and the fixed graph.

    impute="fp":   Feature Propagation -- iterate x <- P x and reset observed rows (harmonic
                   interpolation of the observed feature vectors over the graph).
    impute="pcfi": the same diffusion, but each message is weighted by the pseudo-confidence of
                   the sender (alpha ** hop distance to an observed node), optionally followed by
                   an inter-channel refinement (beta).
    Options: rescaling of imputed rows, and a structural (spectral) encoding written only into
    missing rows for the extreme missing rates.
    Observed rows are returned unchanged; the output is finite with shape [N, D].
    """
    s = impute_settings(config)
    if s["impute"] == "mean":
        return mean_imputation(x_observed, observed_rows)
    if s["impute"] not in ("fp", "pcfi"):
        raise ValueError("impute must be 'mean', 'fp' or 'pcfi'")
    x = feature_propagation(x_observed, observed_rows, s)
    missing = ~observed_rows
    if s["scale"] == "l1":
        target = x_observed[observed_rows].abs().sum(dim=1).mean()
        norms = x[missing].abs().sum(dim=1, keepdim=True)
        x[missing] = torch.where(norms > 1e-12, x[missing] * (target / norms.clamp_min(1e-12)), x[missing])
    elif s["scale"] != "none":
        raise ValueError("scale must be 'none' or 'l1'")
    if s["struct"] == "lap" and int(s["struct_dim"]) > 0:
        enc = structural_encoding(int(s["struct_dim"])) * float(s["struct_gamma"])
        if s["struct_cols"] == "dead":
            # Columns that no observed node uses (also zero after propagation).
            dead = torch.nonzero(x_observed[observed_rows].abs().sum(dim=0) == 0).flatten()
            k = min(len(dead), enc.shape[1])
            x[missing.nonzero(as_tuple=True)[0][:, None], dead[:k][None, :]] = enc[missing][:, :k]
        elif s["struct_cols"] == "proj":
            gen = torch.Generator(device="cpu").manual_seed(12345)
            proj = torch.randn(enc.shape[1], D, generator=gen).to(x) / enc.shape[1] ** 0.5
            x[missing] = x[missing] + enc[missing] @ proj
        else:
            raise ValueError("struct_cols must be 'dead' or 'proj'")
    elif s["struct"] not in ("none", "lap"):
        raise ValueError("struct must be 'none' or 'lap'")
    x[observed_rows] = x_observed[observed_rows]
    return x
