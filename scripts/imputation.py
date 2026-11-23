"""Label-free deterministic imputers using masked features and the fixed graph."""
import json as _json
import hashlib as _hashlib
from collections import OrderedDict as _OrderedDict

_IMPUTE_MEMORY = _OrderedDict()
_GRAPH_OPERATORS = {}
_GRAPH_SIGNATURE = None
_DONOR_AUX = _OrderedDict()
_SPECTRAL_BASIS = None


def _graph_operator(kind="symmetric"):
    if kind not in _GRAPH_OPERATORS:
        edge = EDGE_INDEX.detach().cpu().numpy()
        adjacency = sp.coo_matrix((np.ones(edge.shape[1], dtype=np.float64),
                                   (edge[0], edge[1])), shape=(N, N)).tocsr()
        deg = np.asarray(adjacency.sum(1)).ravel()
        if kind.startswith(("triangle_", "degree_")):
            # Common neighbors measure edge support. This operator is used only
            # inside imputation. The GCN's supplied adjacency is unchanged.
            if kind.startswith("triangle_"):
                binary = adjacency.copy()
                binary.setdiag(0)
                binary.eliminate_zeros()
                common = binary.multiply(binary @ binary)
                weighted = adjacency + .75 * common
            else:
                inverse_sqrt_degree = sp.diags(deg ** -.5)
                weighted = inverse_sqrt_degree @ adjacency @ inverse_sqrt_degree
            inv_degree = 1.0 / np.asarray(weighted.sum(1)).ravel()
            if kind.endswith("_walk"):
                operator = sp.diags(inv_degree) @ weighted
            else:
                scale = sp.diags(np.sqrt(inv_degree))
                operator = scale @ weighted @ scale
            operator = operator.tocsr()
        elif kind == "random_walk":
            operator = sp.diags(1.0 / deg) @ adjacency
        else:
            # Use the supplied float32 coefficients exactly, then deterministic CPU sums.
            coo = A_SYM.coalesce().cpu()
            ids = coo.indices().numpy()
            operator = sp.coo_matrix((coo.values().numpy().astype(np.float64),
                                     (ids[0], ids[1])), shape=(N, N)).tocsr()
        _GRAPH_OPERATORS[kind] = operator
    return _GRAPH_OPERATORS[kind]


def _graph_content_signature():
    global _GRAPH_SIGNATURE
    if _GRAPH_SIGNATURE is None:
        graph = A_SYM.coalesce().cpu()
        _GRAPH_SIGNATURE = _hashlib.sha256(graph.indices().numpy().tobytes() +
                                           graph.values().numpy().tobytes()).digest()
    return _GRAPH_SIGNATURE


def _weighted_donor_mean(weights, observed_values, observed_mean):
    mass = weights.sum(axis=1, keepdims=True)
    prediction = (weights / np.maximum(mass, 1e-12)) @ observed_values
    prediction[mass[:, 0] <= 1e-12] = observed_mean
    return prediction


def _kernel_imputation(values, mask, config, observed_mean):
    """Average observed donor features using graph-derived affinities."""
    steps = int(config.get("steps", 12))
    alpha = float(config.get("alpha", .9))
    ids = np.flatnonzero(mask)
    algo = config["imputer"]
    if algo == "walk_kernel":
        graph = _graph_operator(config.get("graph_operator", "random_walk"))
        # All walks can visit any node. Information originates only at observed rows.
        # Diffuse feature sums and observation mass together.
        starting = np.column_stack([values, mask.astype(np.float32)]).astype(np.float64)
        term = starting
        total = np.zeros_like(starting)
        for _ in range(steps):
            term = alpha * graph.dot(term)
            total += term
        mass = total[:, -1:]
        result = total[:, :-1] / np.maximum(mass, 1e-12)
        result[mass[:, 0] <= 1e-12] = observed_mean
        return result
    from scipy.sparse.csgraph import shortest_path
    key = ("shortest", mask.tobytes())
    if key not in _DONOR_AUX:
        graph = _graph_operator("random_walk")
        _DONOR_AUX[key] = shortest_path(graph, indices=ids, directed=False, unweighted=True).T
        while len(_DONOR_AUX) > 5:
            _DONOR_AUX.popitem(last=False)
    distance = _DONOR_AUX[key]
    temperature = float(config.get("temperature", 1.0))
    centered = distance - np.min(distance, axis=1, keepdims=True)
    weights = np.exp(-centered / temperature)
    neighbors = int(config.get("donors", 0))
    if 0 < neighbors < len(ids):
        keep = np.argpartition(weights, -neighbors, axis=1)[:, -neighbors:]
        sparse_weights = np.zeros_like(weights)
        np.put_along_axis(sparse_weights, keep, np.take_along_axis(weights, keep, axis=1), axis=1)
        weights = sparse_weights
    return _weighted_donor_mean(weights, values[mask], observed_mean)


def _adaptive_imputation(values, mask, config, observed_mean):
    """Reweight edges for imputation using only masked-data estimates."""
    operator = _graph_operator("symmetric")
    start = np.column_stack([values, mask.astype(np.float32)]).astype(np.float64)
    estimate = start.copy()
    for _ in range(int(config.get("bootstrap_steps", 12))):
        estimate = operator.dot(estimate)
        estimate[mask] = start[mask]
    cosine_magnitude = np.maximum(np.linalg.norm(estimate[:, :-1], axis=1), 1e-12)
    unit = estimate[:, :-1] / cosine_magnitude[:, None]
    c = operator.tocoo()
    similarity = np.empty_like(c.data)
    for begin in range(0, len(c.data), 512):
        end = min(len(c.data), begin + 512)
        similarity[begin:end] = np.einsum("ij,ij->i", unit[c.row[begin:end]], unit[c.col[begin:end]])
    confidence = estimate[:, -1] > 1e-12
    valid = confidence[c.row] & confidence[c.col]
    strength = float(config.get("conductance_strength", 2.0))
    weights = np.where(valid, np.exp(strength * (np.clip(similarity, 0, 1) - 1)), 1.0)
    weighted = sp.coo_matrix((c.data * weights, (c.row, c.col)), shape=operator.shape).tocsr()
    if config.get("graph_operator") == "random_walk":
        weighted = sp.diags(1 / np.asarray(weighted.sum(1)).ravel()) @ weighted
    state = start.copy()
    for _ in range(int(config.get("steps", 25))):
        state = weighted.dot(state)
        state[mask] = start[mask]
    mass = state[:, -1:]
    power = float(config.get("confidence_power", 1.0))
    result = state[:, :-1] / np.maximum(mass, 1e-12) ** power
    result[mass[:, 0] <= 1e-12] = observed_mean
    return result


def _spectral_imputation(values, mask, config, observed_mean):
    """Fit graph eigenfunctions to the observed feature vectors with ridge."""
    global _SPECTRAL_BASIS
    from scipy.linalg import solve
    from scipy.sparse.linalg import eigsh
    from contextlib import nullcontext
    try:
        from threadpoolctl import threadpool_limits
        blas = threadpool_limits(limits=2, user_api="blas")
    except ImportError:
        blas = nullcontext()
    dimension = int(config.get("spectral_dim", 96))
    with blas:
        if _SPECTRAL_BASIS is None:
            # Deterministic ARPACK initialization. All eigenvectors use the graph alone.
            init = np.random.default_rng(2026).normal(size=N)
            eigenvalues, eigenvectors = eigsh(_graph_operator("symmetric"), k=192,
                                              which="LA", v0=init, tol=1e-7)
            order = np.argsort(eigenvalues)[::-1]
            _SPECTRAL_BASIS = eigenvalues[order], eigenvectors[:, order]
        eigenvalues, eigenvectors = _SPECTRAL_BASIS
        selected = eigenvectors[:, 1:dimension + 1].copy()
        # Undo degree scaling of the symmetric eigenvectors and prefer lower frequencies.
        degree = torch.bincount(EDGE_INDEX[0], minlength=N).detach().cpu().numpy()
        selected *= np.sqrt(degree.mean() / degree)[:, None]
        damping = float(config.get("spectral_damping", 4))
        selected *= np.exp(-damping * (1 - eigenvalues[1:dimension + 1]))[None, :]
        observed_basis = selected[mask]
        target = values[mask].astype(np.float64) - observed_mean
        reg = float(config.get("ridge", .03)) * max(mask.mean(), .005)
        if observed_basis.shape[0] < observed_basis.shape[1]:
            cov = observed_basis @ observed_basis.T
            cov.flat[::cov.shape[0] + 1] += reg
            coefficients = observed_basis.T @ solve(cov, target, assume_a="pos")
        else:
            cov = observed_basis.T @ observed_basis
            cov.flat[::cov.shape[0] + 1] += reg
            coefficients = solve(cov, observed_basis.T @ target, assume_a="pos")
        return np.clip(observed_mean + selected @ coefficients, 0, 1)


def _harmonic_imputation(values, mask, config, observed_mean):
    """Solve a screened diffusion with the observed feature rows as boundaries."""
    from scipy.sparse.linalg import splu

    operator = _graph_operator(config.get("graph_operator", "random_walk"))
    alpha = float(config.get("alpha", .97))
    operator_mm = operator[~mask, :][:, ~mask]
    operator_mo = operator[~mask, :][:, mask]
    system = sp.eye(operator_mm.shape[0], format="csc") - alpha * operator_mm.tocsc()
    solution = splu(system)
    mass = solution.solve(np.asarray(alpha * operator_mo.sum(axis=1)).ravel())[:, None]
    result = values.astype(np.float64).copy()
    if mask.sum() < D:
        weights = solution.solve(alpha * operator_mo.toarray())
        output = weights @ values[mask].astype(np.float64)
    else:
        output = np.empty((len(mass), D), dtype=np.float64)
        for start in range(0, D, 128):
            stop = min(D, start + 128)
            rhs = alpha * operator_mo.dot(values[mask, start:stop].astype(np.float64))
            output[:, start:stop] = solution.solve(rhs)
    exponent = float(config.get("confidence_power", 1.0))
    output /= np.maximum(mass, 1e-12) ** exponent
    output[mass[:, 0] <= 1e-12] = observed_mean
    result[~mask] = output
    return result


def _spectral_kernel_imputation(values, mask, config, observed_mean):
    """Select feature donors by spectral distance and shortest-path distance."""
    global _SPECTRAL_BASIS
    from scipy.sparse.csgraph import shortest_path
    from scipy.sparse.linalg import eigsh

    if _SPECTRAL_BASIS is None:
        init = np.random.default_rng(2026).normal(size=N)
        eigenvalues, eigenvectors = eigsh(_graph_operator("symmetric"), k=192,
                                         which="LA", v0=init, tol=1e-7)
        order = np.argsort(eigenvalues)[::-1]
        _SPECTRAL_BASIS = eigenvalues[order], eigenvectors[:, order]
    eigenvalues, eigenvectors = _SPECTRAL_BASIS
    dimension = int(config.get("spectral_dim", 56))
    embedding = eigenvectors[:, 1:dimension+1].copy()
    deg = torch.bincount(EDGE_INDEX[0], minlength=N).detach().cpu().numpy()
    embedding *= np.sqrt(deg.mean() / deg)[:, None]
    embedding *= np.exp(-4. * (1 - eigenvalues[1:dimension+1]))[None, :]
    observed = np.flatnonzero(mask)
    missing = np.flatnonzero(~mask)
    donor_count = min(len(observed), int(config.get("donors", 24)))
    reference = embedding[observed]
    reference_sq = np.square(reference).sum(axis=1)
    bandwidth = float(config.get("kernel_bandwidth", .4))
    locality = float(config.get("kernel_locality", .45))
    distances=None
    if locality:
        key = ("shortest", mask.tobytes())
        if key not in _DONOR_AUX:
            _DONOR_AUX[key] = shortest_path(_graph_operator("random_walk"),
                                           indices=observed, directed=False, unweighted=True).T
            while len(_DONOR_AUX) > 5:
                _DONOR_AUX.popitem(last=False)
        distances = _DONOR_AUX[key]
    neighbor_indices, edge_weights = [], []
    for left in range(0, len(missing), 128):
        ids = missing[left:left+128]
        query = embedding[ids]
        sqdist = np.maximum(0., np.square(query).sum(axis=1)[:,None] +
                            reference_sq[None,:] - 2 * query @ reference.T)
        # Set the spectral scale using each query's local donor distances.
        local_scale = np.maximum(np.partition(sqdist,donor_count-1,axis=1)[:,donor_count-1],1e-7)
        penalty = sqdist / (bandwidth * local_scale[:,None])
        if distances is not None:
            penalty += locality * distances[ids]
        best = np.argpartition(penalty,donor_count-1,axis=1)[:,:donor_count]
        best_cost = np.take_along_axis(penalty,best,axis=1)
        weights = np.exp(-(best_cost - best_cost.min(axis=1,keepdims=True)))
        weights /= weights.sum(axis=1,keepdims=True)
        neighbor_indices.append(best)
        edge_weights.append(weights)
    donors = np.concatenate(neighbor_indices)
    weights = np.concatenate(edge_weights)
    operator = sp.csr_matrix((weights.ravel(),
        (np.repeat(np.arange(len(missing)),donor_count),donors.ravel())),
        shape=(len(missing),len(observed)))
    result = values.astype(np.float64).copy()
    result[missing] = operator.dot(values[observed].astype(np.float64))
    return result


def _residual_imputation(values, mask, config, prior):
    """Correct graph-based predictions using residuals at observed nodes."""
    operator = _graph_operator(config.get("graph_operator", "symmetric"))
    # Recompute a smooth prior at observed nodes from its graph neighborhood.
    # The saved prior preserves observed rows, so its unmodified residual is zero.
    state = prior.astype(np.float64)
    rw = _graph_operator("random_walk")
    smooth = rw.dot(rw.dot(state))
    boundary = values[mask] - smooth[mask]
    residual = np.zeros_like(state)
    residual[mask] = boundary
    mass = mask.astype(np.float64)[:, None]
    for _ in range(int(config.get("correction_steps", 16))):
        residual = operator.dot(residual)
        mass = operator.dot(mass)
        residual[mask] = boundary
        mass[mask] = 1.0
    return np.clip(smooth + float(config.get("mix_weight", .75)) *
                   residual / np.maximum(mass, 1e-12), 0., 1.)


def _project_imputation(values, mask, config, prior, observed_mean):
    """Suppress word-noise directions using an observed-only low-rank basis."""
    from scipy.linalg import qr, svd

    centered = values[mask].astype(np.float64) - observed_mean
    dimension = min(int(config.get("latent_dim", 32)), len(centered)-1, D)
    if dimension < 1:
        return prior.astype(np.float64)
    width = min(dimension+8,len(centered),D)
    rng = np.random.default_rng(2026)
    samples = centered @ rng.normal(size=(D,width))
    orthogonal, _ = qr(samples,mode="economic")
    orthogonal, _ = qr(centered @ (centered.T @ orthogonal),mode="economic")
    _, singular_values, directions = svd(orthogonal.T @ centered,full_matrices=False)
    basis = directions[:dimension]
    strength = float(config.get("latent_shrink",0))
    spectral_scale = singular_values[:dimension] ** 2
    weight = spectral_scale / np.maximum(spectral_scale + strength*spectral_scale[0],1e-12)
    prior_centered = prior.astype(np.float64) - observed_mean
    reconstruction = observed_mean + ((prior_centered @ basis.T) * weight) @ basis
    fraction = float(config.get("latent_weight",.5))
    return (1-fraction) * prior + fraction * np.clip(reconstruction,0,1)


def _multiscale_imputation(values, mask, config, observed_mean):
    """Prefer short paths where they already carry enough observation mass."""
    operator = _graph_operator(config.get("graph_operator","symmetric"))
    short_steps = int(config.get("short_steps",8))
    long_steps = int(config.get("steps",60))
    assert 0 < short_steps < long_steps
    boundary = np.column_stack((values, mask.astype(np.float32))).astype(np.float64)
    state = boundary.copy()
    for step in range(1,long_steps+1):
        state = operator.dot(state)
        state[mask] = boundary[mask]
        if step == short_steps:
            early = state.copy()
    short_mass, long_mass = early[:,-1:], state[:,-1:]
    short_estimate = early[:,:-1] / np.maximum(short_mass,1e-12)
    long_estimate = state[:,:-1] / np.maximum(long_mass,1e-12)
    fraction = np.clip(short_mass / np.maximum(long_mass,1e-12),0,1)
    fraction **= float(config.get("scale_preference",1))
    result = fraction*short_estimate + (1-fraction)*long_estimate
    result[long_mass[:,0] <= 1e-12] = observed_mean
    return result


def _nonbacktracking_imputation(values, mask, config, observed_mean):
    """Follow donor paths while downweighting immediate reversals."""
    adjacency = _graph_operator("random_walk").copy()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    targets, neighbors = adjacency.nonzero()
    edge_ids = targets * N + neighbors
    reverse = np.searchsorted(edge_ids, neighbors * N + targets)
    assert np.array_equal(edge_ids[reverse], neighbors * N + targets)
    gather = sp.csr_matrix(
        (np.ones(len(targets)), (targets, np.arange(len(targets)))), shape=(N, len(targets))
    )
    degree = np.bincount(targets, minlength=N)
    donors = np.flatnonzero(mask)
    donor_index = np.full(N, -1)
    donor_index[donors] = np.arange(len(donors))
    boundary = np.flatnonzero(mask[neighbors])
    donor_columns = donor_index[neighbors[boundary]]
    reversal = float(config.get("reversal_penalty", .8))
    assert 0 <= reversal < 1
    scale = (degree[neighbors] - reversal)[:, None]
    messages = np.zeros((len(targets), len(donors)), dtype=np.float64)
    messages[boundary, donor_columns] = 1
    for _ in range(int(config.get("steps", 18))):
        total = gather @ messages
        messages = np.maximum((total[neighbors] - reversal * messages[reverse]) / scale, 0)
        messages[boundary] = 0
        messages[boundary, donor_columns] = 1
    weights = gather @ messages
    return _weighted_donor_mean(weights, values[mask].astype(np.float64), observed_mean)


def _donor_power_imputation(values, mask, config, observed_mean):
    """Transform graph hitting probabilities before averaging observed donors."""
    operator = _graph_operator(config.get("graph_operator", "symmetric"))
    donors = np.flatnonzero(mask)
    boundary = np.eye(len(donors))
    weights = np.zeros((N, len(donors)))
    weights[mask] = boundary
    for _ in range(int(config.get("steps", 40))):
        weights = operator @ weights
        weights[mask] = boundary
    mass = weights.sum(axis=1, keepdims=True)
    posterior = weights / np.maximum(mass, 1e-12)
    exponent = float(config.get("donor_power", 1.0))
    if config.get("entropy_power", False) and len(donors) > 1:
        entropy = -np.sum(posterior * np.log(np.maximum(posterior, 1e-12)), axis=1, keepdims=True)
        exponent = 1 + (exponent - 1) * entropy / np.log(len(donors))
    return _weighted_donor_mean(posterior ** exponent, values[mask].astype(np.float64), observed_mean)


def _walk_ridge_imputation(values, mask, config, observed_mean):
    """Regress observed words on a positive-semidefinite mixture of even walks."""
    from scipy.linalg import solve
    from contextlib import nullcontext

    try:
        from threadpoolctl import threadpool_limits
        blas = threadpool_limits(limits=2, user_api="blas")
    except ImportError:
        blas = nullcontext()
    graph = _graph_operator("symmetric")
    donors = np.flatnonzero(mask)
    term = np.zeros((N, len(donors)))
    term[donors, np.arange(len(donors))] = 1
    powers = tuple(int(step) for step in config.get("kernel_powers", [2, 6, 14]))
    assert powers and all(step > 0 and step % 2 == 0 for step in powers)
    kernel = np.zeros_like(term)
    for step in range(1, max(powers) + 1):
        term = graph @ term
        if step in powers:
            kernel += term / len(powers)
    covariance = kernel[mask].copy()
    regularization = float(config.get("kernel_ridge", .05)) * covariance.diagonal().mean()
    covariance.flat[::len(covariance) + 1] += regularization
    target = values[mask].astype(np.float64) - observed_mean
    with blas:
        weights = solve(covariance, target, assume_a="pos")
        return np.clip(observed_mean + kernel @ weights, 0, 1)


def _degree_calibrated_mass(values, mask, config, prior):
    """Calibrate each reconstructed word count using observed nodes of similar degree."""
    degree = np.log1p(np.asarray(_graph_operator("random_walk").getnnz(axis=1)).ravel() - 1)
    distances = degree[~mask, None] - degree[None, mask]
    weights = np.exp(-0.5 * (distances / float(config.get("degree_bandwidth", .55))) ** 2)
    observed_count = values[mask].sum(axis=1, dtype=np.float64)
    predicted_count = weights @ observed_count / np.maximum(weights.sum(axis=1), 1e-12)
    output = prior.astype(np.float64, copy=True)
    current_count = output[~mask].sum(axis=1)
    blend = float(config.get("mass_blend", .5))
    multiplier = (1 - blend) + blend * predicted_count / np.maximum(current_count, 1e-12)
    output[~mask] *= np.clip(multiplier, .25, 4)[:, None]
    return np.clip(output, 0, 1)


def _cross_fitted_mixture(x_observed, observed_rows, config):
    """Choose a feature-level blend by hiding only nodes whose words are visible."""
    observed_ids = np.flatnonzero(observed_rows.detach().cpu().numpy())
    prior = float(config.get("mix_weight", .5))
    shrink = float(config.get("blend_shrink", .25))
    hide_count = max(1, len(observed_ids) // 6)
    numerator, denominator = 0., 0.
    permutation = np.random.default_rng(2026).permutation(observed_ids)
    for held in np.array_split(permutation[:3 * hide_count], 3):
        if len(observed_ids) <= len(held) or not len(held):
            continue
        held_ids = torch.as_tensor(held, device=observed_rows.device)
        reduced = observed_rows.clone()
        reduced[held_ids] = False
        reduced_input = torch.where(reduced[:, None], x_observed, 0)
        left = custom_impute(reduced_input, reduced, config["left"])[held_ids].double()
        right = custom_impute(reduced_input, reduced, config["right"])[held_ids].double()
        delta = right - left
        numerator += float(((x_observed[held_ids] - left) * delta).sum())
        denominator += float(delta.square().sum())
    fitted = np.clip(numerator / denominator, 0., 1.) if denominator > 1e-12 else prior
    weight = shrink * prior + (1 - shrink) * fitted
    left = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
    right = custom_impute(x_observed, observed_rows, config["right"]).cpu().numpy()
    return left.astype(np.float64) + weight * (right.astype(np.float64) - left)


def _community_prior(values, mask, config, prior, observed_mean):
    """Blend the current estimate with word frequencies in graph communities."""
    from scipy.cluster.vq import kmeans2
    from scipy.sparse.linalg import eigsh

    groups = int(config.get("community_groups", 24))
    key = ("community", groups)
    if key not in _DONOR_AUX:
        initial = np.random.default_rng(2026).normal(size=N)
        eigenvalues, vectors = eigsh(_graph_operator("symmetric"), k=17, which="LA", v0=initial)
        embedding = vectors[:, np.argsort(eigenvalues)[:-1]]
        embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-12)
        _, membership = kmeans2(embedding, groups, iter=35, minit="++", seed=2026)
        _DONOR_AUX[key] = membership
        while len(_DONOR_AUX) > 5:
            _DONOR_AUX.popitem(last=False)
    membership = _DONOR_AUX[key]
    counts = np.bincount(membership[mask], minlength=groups)
    sums = np.zeros((groups, values.shape[1]))
    np.add.at(sums, membership[mask], values[mask])
    regularization = float(config.get("community_prior_count", 4.))
    averages = (sums + regularization * observed_mean) / (counts[:, None] + regularization)
    weight = float(config.get("mix_weight", .25))
    return (1 - weight) * prior + weight * averages[membership]


def _cooccurrence_refinement(values, mask, config, prior, observed_mean):
    """Transfer a fraction of predicted word mass to reliable companion words."""
    from scipy.linalg.blas import dsyrk

    visible = np.ascontiguousarray(values[mask], dtype=np.float64)
    upper = np.triu(dsyrk(1. / len(visible), visible, trans=1))
    joint = upper + np.triu(upper, 1).T
    covariance = np.maximum(joint - observed_mean[:, None] * observed_mean, 0.)
    spread = np.sqrt(np.maximum(observed_mean * (1. - observed_mean), 1e-8))
    affinity = covariance / spread[:, None] / spread
    support = joint * len(visible)
    affinity *= support / (support + 4)
    np.fill_diagonal(affinity, 0.)
    width = min(values.shape[1], int(config.get("word_neighbors", 16)))
    ids = np.argpartition(affinity, -width, axis=1)[:, -width:]
    strengths = np.take_along_axis(affinity, ids, axis=1)
    strengths /= np.maximum(strengths.sum(axis=1, keepdims=True), 1e-12)
    operator = sp.csr_matrix(
        (strengths.ravel(), (ids.ravel(), np.repeat(np.arange(len(ids)), width))),
        shape=affinity.shape,
    )
    output = prior.astype(np.float64, copy=True)
    missing = output[~mask]
    transfer = (operator @ missing.T).T
    mass = transfer.sum(axis=1, keepdims=True)
    active = mass[:, 0] > 1e-12
    transfer[active] *= missing[active].sum(axis=1, keepdims=True) / mass[active]
    strength = float(config.get("mix_weight", .15))
    missing[active] = (1 - strength) * missing[active] + strength * transfer[active]
    output[~mask] = np.clip(missing, 0., 1.)
    return output


def _biharmonic_imputation(values, mask, config, observed_mean):
    """Infer graph signals with a squared-Laplacian smoothness penalty."""
    from scipy.sparse.linalg import splu

    identity = sp.eye(N, format="csr")
    operator = identity - _graph_operator("symmetric")
    order = float(config.get("laplacian_order_mix", .75))
    precision = (1 - order) * operator + order * (operator @ operator)
    precision += float(config.get("laplacian_regularization", .02)) * identity
    missing = ~mask
    boundary = -precision[missing, :][:, mask]
    solve = splu(precision[missing, :][:, missing].tocsc()).solve
    centered = values[mask].astype(np.float64) - observed_mean
    output = values.astype(np.float64, copy=True)
    if mask.sum() < values.shape[1]:
        output[missing] = np.clip(observed_mean + solve(boundary.toarray()) @ centered, 0., 1.)
    else:
        for start in range(0, values.shape[1], 128):
            columns = slice(start, start + 128)
            output[missing, columns] = np.clip(
                observed_mean[columns] + solve(boundary @ centered[:, columns]), 0., 1.
            )
    return output


def _soft_rank_imputation(mask, config, prior):
    """Suppress weak words gradually and retain each predicted row's total mass."""
    output = prior.astype(np.float64, copy=True)
    missing = output[~mask]
    width = min(int(config.get("soft_word_rank", 128)), missing.shape[1])
    threshold = np.partition(missing, -width, axis=1)[:, [-width]]
    shrunk = np.maximum(missing - float(config.get("soft_word_strength", .35)) * threshold, 0)
    mass = shrunk.sum(axis=1, keepdims=True)
    active = mass[:, 0] > 1e-12
    missing[active] = shrunk[active] * missing[active].sum(axis=1, keepdims=True) / mass[active]
    output[~mask] = np.clip(missing, 0., 1.)
    return output


@torch.no_grad()
def custom_impute(x_observed, observed_rows, config):
    """Use observed features and graph only; no original hidden features or labels.

    Feature Propagation: repeatedly diffuse and restore every observed boundary.
    Normalized FP divides by a similarly diffused observation mass, reducing
    degree/coverage attenuation. All observed vectors stay exactly unchanged.
    """
    mask = observed_rows.detach().cpu().numpy().astype(bool)
    values = x_observed.detach().cpu().numpy()
    keys = ("imputer", "steps", "alpha", "graph_operator", "init", "mass_normalize",
            "mean_shrink", "topk", "power", "feature_scale", "temperature", "donors",
            "bootstrap_steps", "conductance_strength", "confidence_power",
            "spectral_dim", "ridge", "spectral_damping", "left", "right", "mix_weight",
            "kernel_locality", "kernel_bandwidth", "correction_steps",
            "latent_dim", "latent_weight", "latent_shrink", "short_steps", "scale_preference",
            "idf_power", "background_subtract", "graph_contrast",
            "reversal_penalty", "donor_power", "entropy_power", "kernel_powers", "kernel_ridge",
            "degree_bandwidth", "mass_blend", "blend_shrink", "community_groups",
            "community_prior_count", "word_neighbors", "laplacian_order_mix",
            "laplacian_regularization", "soft_word_rank", "soft_word_strength")
    parameters = {k: config[k] for k in keys if k in config}
    signature = _hashlib.sha256(values.tobytes() + mask.tobytes() +
        _json.dumps(parameters, sort_keys=True).encode() + _graph_content_signature() +
        b"imputation-implementation-2").hexdigest()
    feature_dir = CACHE_ROOT / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    feature_path = feature_dir / (signature + ".npy")
    if signature in _IMPUTE_MEMORY:
        array = _IMPUTE_MEMORY.pop(signature)
        _IMPUTE_MEMORY[signature] = array
        return torch.as_tensor(array, device=x_observed.device, dtype=x_observed.dtype)
    if feature_path.exists():
        array = np.load(feature_path, allow_pickle=False)
    else:
        observed_mean = values[mask].mean(axis=0, dtype=np.float64)
        method = str(config.get("imputer", "fp"))
        if method == "mean":
            result = np.broadcast_to(observed_mean, values.shape).copy()
        elif method == "zero":
            result = np.zeros(values.shape, dtype=np.float64)
        elif method in ("fp", "normalized_fp", "random_walk_fp"):
            operator_kind = config.get("graph_operator", "random_walk" if method == "random_walk_fp" else "symmetric")
            operator = _graph_operator(operator_kind)
            alpha = float(config.get("alpha", 1.0))
            if config.get("init", "zero") == "mean":
                result = np.broadcast_to(observed_mean, values.shape).copy()
            else:
                result = np.zeros(values.shape, dtype=np.float64)
            result[mask] = values[mask]
            confidence = mask.astype(np.float64)[:, None]
            for _ in range(int(config.get("steps", 20))):
                result = alpha * operator.dot(result) + (1.0 - alpha) * observed_mean
                result[mask] = values[mask]
                if method == "normalized_fp":
                    confidence = alpha * operator.dot(confidence) + (1.0 - alpha)
                    confidence[mask] = 1.0
            if method == "normalized_fp":
                reached = confidence[:, 0] > 1e-12
                exponent = float(config.get("confidence_power", 1.0))
                result[reached] /= confidence[reached] ** exponent
                result[~reached] = observed_mean
        elif method in ("walk_kernel", "distance_kernel"):
            result = _kernel_imputation(values, mask, config, observed_mean)
        elif method == "adaptive_fp":
            result = _adaptive_imputation(values, mask, config, observed_mean)
        elif method == "spectral_ridge":
            result = _spectral_imputation(values, mask, config, observed_mean)
        elif method == "harmonic":
            result = _harmonic_imputation(values, mask, config, observed_mean)
        elif method == "spectral_kernel":
            result = _spectral_kernel_imputation(values, mask, config, observed_mean)
        elif method == "residual_fp":
            prior = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            result = _residual_imputation(values, mask, config, prior)
        elif method == "latent_projection":
            prior = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            result = _project_imputation(values, mask, config, prior, observed_mean)
        elif method == "multiscale_fp":
            result = _multiscale_imputation(values, mask, config, observed_mean)
        elif method == "nonbacktracking":
            result = _nonbacktracking_imputation(values, mask, config, observed_mean)
        elif method == "donor_power":
            result = _donor_power_imputation(values, mask, config, observed_mean)
        elif method == "walk_ridge":
            result = _walk_ridge_imputation(values, mask, config, observed_mean)
        elif method == "degree_mass":
            prior = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            result = _degree_calibrated_mass(values, mask, config, prior)
        elif method == "crossfit_blend":
            result = _cross_fitted_mixture(x_observed, observed_rows, config)
        elif method == "community_prior":
            prior = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            result = _community_prior(values, mask, config, prior, observed_mean)
        elif method == "word_cooccurrence":
            prior = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            result = _cooccurrence_refinement(values, mask, config, prior, observed_mean)
        elif method == "biharmonic":
            result = _biharmonic_imputation(values, mask, config, observed_mean)
        elif method == "soft_rank":
            prior = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            result = _soft_rank_imputation(mask, config, prior)
        elif method == "blend":
            # Combine two feature estimates before the single GCN is trained.
            left = custom_impute(x_observed, observed_rows, config["left"]).cpu().numpy()
            right = custom_impute(x_observed, observed_rows, config["right"]).cpu().numpy()
            weight = float(config.get("mix_weight", .5))
            result = (1.0 - weight) * left.astype(np.float64) + weight * right
        else:
            raise ValueError("Unknown label-free imputer: " + method)
        missing = ~mask
        if config.get("mass_normalize", False):
            target_mass = values[mask].sum(axis=1).mean()
            mass = result[missing].sum(axis=1, keepdims=True)
            result[missing] *= target_mass / np.maximum(mass, 1e-12)
        shrink = float(config.get("mean_shrink", 0.0))
        if shrink:
            result[missing] = (1.0 - shrink) * result[missing] + shrink * observed_mean
        idf_power = float(config.get("idf_power",0))
        subtract = float(config.get("background_subtract",0))
        if idf_power or subtract:
            original_mass = result[missing].sum(axis=1,keepdims=True)
            vocabulary = np.maximum(result[missing] - subtract * observed_mean,0.)
            vocabulary *= (observed_mean+.02) ** (-idf_power)
            adjusted_mass = vocabulary.sum(axis=1,keepdims=True)
            usable = adjusted_mass[:,0] > 1e-12
            adjusted = result[missing].copy()
            adjusted[usable] = vocabulary[usable] * original_mass[usable] / adjusted_mass[usable]
            result[missing] = adjusted
        contrast = float(config.get("graph_contrast",0))
        if contrast:
            baseline = result[missing].copy()
            neighborhood = _graph_operator("random_walk").dot(result)[missing]
            sharpened = np.maximum(baseline + contrast*(baseline-neighborhood),0.)
            mass = sharpened.sum(axis=1,keepdims=True)
            valid = mass[:,0] > 1e-12
            baseline[valid] = sharpened[valid] * baseline[valid].sum(axis=1,keepdims=True) / mass[valid]
            result[missing] = baseline
        power = float(config.get("power", 1.0))
        if power != 1.0:
            result[missing] = np.maximum(result[missing], 0.0) ** power
        topk = int(config.get("topk", 0))
        if topk:
            scores = result[missing]
            keep = np.argpartition(scores, -min(topk, D), axis=1)[:, -min(topk, D):]
            sparse_values = np.zeros_like(scores)
            rr = np.arange(scores.shape[0])[:, None]
            sparse_values[rr, keep] = scores[rr, keep]
            result[missing] = sparse_values
        result[missing] *= float(config.get("feature_scale", 1.0))
        result[mask] = values[mask]
        array = np.ascontiguousarray(result.astype(np.float32))
        if not np.isfinite(array).all():
            raise FloatingPointError("Nonfinite imputation")
        assert np.array_equal(array[mask], values[mask])
        np.save(feature_path, array, allow_pickle=False)
    assert array.shape == values.shape and np.array_equal(array[mask], values[mask])
    _IMPUTE_MEMORY[signature] = array
    while len(_IMPUTE_MEMORY) > 6:
        _IMPUTE_MEMORY.popitem(last=False)
    return torch.as_tensor(array, device=x_observed.device, dtype=x_observed.dtype)
