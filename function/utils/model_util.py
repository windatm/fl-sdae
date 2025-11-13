import numpy as np
import copy
import torch
from sklearn.cluster import KMeans
import math

def average_nn_parameters(parameters):
    """
    Averages passed parameters.

    :param parameters: nn model named parameters
    :type parameters: list
    """
    new_params = {}
    for name in parameters[0].keys():
        new_params[name] = sum(
            [param[name].data for param in parameters]) / len(parameters)

    return new_params


def attention_average_nn_parameters(parameters, attentions):
    """
    Averages based on attention passed parameters.

    :param parameters: nn model named parameters
    :type parameters: list
    :param attentions: attention-based aggregation coefficient
    :type parameters: list
    """
    new_params = {}
    for name in parameters[0].keys():
        new_params[name] = sum(
            [param[name].data * coef for (param, coef) in zip(parameters, attentions)])

    return new_params

def kmeans_cluster_parameters_and_get_min_center(parameters, list_loss, K):
    """
    Cluster parameters based on the given loss functions using K-means algorithm.
    Print the center of the cluster with smallest center.

    :param parameters: List of dictionaries representing parameters of the neural network.
    :type parameters: list
    :param list_loss: List of loss functions corresponding to the list of dictionaries above.
    :type list_loss: list
    :param K: Number of clusters.
    :type K: int
    :return: List of dictionaries representing parameters of the neural network in the cluster with smallest center.
    :rtype: list
    """
    if K <= 0 or K >= len(list_loss):
        return parameters

    # Convert list_loss to numpy array for easier manipulation
    np_list_loss = np.asarray(list_loss, dtype=np.float32)

    # Reshape list_loss to column vector
    np_list_loss_reshaped = np_list_loss.reshape(-1, 1)

    # Use KMeans clustering
    kmeans = KMeans(n_clusters=K)
    kmeans.fit(np_list_loss_reshaped)

    # Get cluster centers
    cluster_centers = kmeans.cluster_centers_

    # Print cluster centers
    #print("Cluster Centers:")
    #for i, center in enumerate(cluster_centers):
        #print(f"Cluster {i + 1} center:", center)

    # Find cluster with smallest center
    min_center_idx = np.argmin(np.linalg.norm(cluster_centers, axis=1))

    # Get cluster labels
    cluster_labels = kmeans.labels_

    # Find indices of parameters in the cluster with smallest center
    min_center_indices = np.where(cluster_labels == min_center_idx)[0]

    # Get parameters in the cluster with smallest center
    min_center_params = [parameters[idx] for idx in min_center_indices]

    return min_center_params


def get_worker_num_from_model_file_name(model_file_name):
    """
    :param model_file_name: string
    """
    return int(model_file_name.split("_")[1])


def get_epoch_num_from_model_file_name(model_file_name):
    """
    :param model_file_name: string
    """
    return int(model_file_name.split("_")[2].split(".")[0])


def get_suffix_from_model_file_name(model_file_name):
    """
    :param model_file_name: string
    """
    return model_file_name.split("_")[3].split(".")[0]


def get_model_files_for_worker(model_files, worker_id):
    """
    :param model_files: list[string]
    :param worker_id: int
    """
    worker_model_files = []

    for model in model_files:
        worker_num = get_worker_num_from_model_file_name(model)

        if worker_num == worker_id:
            worker_model_files.append(model)

    return worker_model_files


def get_model_files_for_epoch(model_files, epoch_num):
    """
    :param model_files: list[string]
    :param epoch_num: int
    """
    epoch_model_files = []

    for model in model_files:
        model_epoch_num = get_epoch_num_from_model_file_name(model)

        if model_epoch_num == epoch_num:
            epoch_model_files.append(model)

    return epoch_model_files


def get_model_files_for_suffix(model_files, suffix):
    """
    :param model_files: list[string]
    :param suffix: string
    """
    suffix_only_model_files = []

    for model in model_files:
        model_suffix = get_suffix_from_model_file_name(model)

        if model_suffix == suffix:
            suffix_only_model_files.append(model)

    return suffix_only_model_files

def _vectorize(sd, device):
    """Ghép toàn bộ tham số của state_dict thành 1 vector 1D trên device."""
    flats = [p.reshape(-1).to(device) for p in sd.values()]
    return torch.cat(flats)


def _pairwise_distance(w_list, device):
    """Ma trận khoảng cách đối xứng NxN theo ||wi - wj||^2."""
    vecs = [_vectorize(copy.deepcopy(w), device) for w in w_list]
    n = len(vecs)
    D = torch.zeros(n, n, device=device)
    for i, vi in enumerate(vecs):
        for j in range(i, n):
            diff = vi - vecs[j]
            d = torch.dot(diff, diff)
            D[i, j] = D[j, i] = d
    return D

def krum(w_locals, c, args):
    """
    Krum:
      - Tính tổng khoảng cách của mỗi client tới (n-c-2) client khác,
      - sắp xếp tăng dần, chọn client đầu tiên
    """
    device = getattr(args, "device", torch.device("cpu"))
    D = _pairwise_distance(w_locals, device)      
    n = len(w_locals)
    if n <= 2 or n < 2 * c + 3:
        return average_nn_parameters(w_locals), -1  

    m = max(n - c - 2, 1)                       

    scores = []
    for i in range(n):
        di = torch.cat([D[i, :i], D[i, i+1:]])  
        topm = di.topk(m, largest=False).values 
        scores.append(topm.sum())

    chosen_idx = int(torch.tensor(scores).argmin().item())
    return copy.deepcopy(w_locals[chosen_idx]), chosen_idx

def multikrum(w_locals, c, args):
    device = getattr(args, "device", torch.device("cpu"))
    n = len(w_locals)
    if n == 0:
        raise ValueError("multi_krum: empty")
    if n == 1:
        return copy.deepcopy(w_locals[0])
    if n < 2 * c + 3:
        return average_nn_parameters(w_locals)

    D = _pairwise_distance(w_locals, device)  
    m = max(n - c - 2, 1)                     
    scores = []
    for i in range(n):
        di = torch.cat([D[i, :i], D[i, i+1:]])
        topm = di.topk(m, largest=False).values
        scores.append(topm.sum().item())

    k = m                                     # multi-krum: pick k = n - c - 2
    idxs = sorted(range(n), key=lambda i: scores[i])[:k]
    chosen = [copy.deepcopy(w_locals[i]) for i in idxs]
    return average_nn_parameters(chosen)

def _coord_trim_exact(tensors, b):
    x = torch.stack(tensors, dim=0)  # (n, *shape)
    n = x.shape[0]
    if n <= 1:
        return x[0].clone()
    b = min(int(b), (n - 1) // 2)
    if b == 0:
        return x.mean(dim=0)
    flat = x.reshape(n, -1).sort(dim=0).values
    kept = flat[b:n-b, :].mean(dim=0)
    return kept.reshape_as(x[0])


def trimmedmean(w_locals, c, args):
    n = len(w_locals)
    if n == 0:
        raise ValueError("trimmed_mean: empty list")
    if n == 1:
        return copy.deepcopy(w_locals[0])

    b = min(int(c), (n - 1) // 2) 
    names = list(w_locals[0].keys())
    out = {}
    for name in names:
        tensors = [sd[name].detach() for sd in w_locals]
        out[name] = _coord_trim_exact(tensors, b)
    return out

def _sd_add_(dst, src, alpha=1.0):
    for k in dst.keys():
        dst[k].add_(src[k], alpha=alpha)

def _sd_sub(a, b):
    out = {}
    for k in a.keys():
        out[k] = (a[k] - b[k])
    return out

def _stack_deltas(deltas, device):
    vecs = []
    for sd in deltas:
        v = _vectorize(sd, device)
        vecs.append(v)
    return torch.stack(vecs, dim=0)  # (n, P)

def foolsgold(parameters, args, base_params=None):
    """
    FoolsGold aggregation (coordinate-free, trên delta):
      - base = average(parameters) nếu không truyền vào
      - delta_i = w_i - base
      - tính cosine-similarity giữa delta_i theo lịch sử vòng hiện tại
      - pardoning + logit để ra trọng số alpha_i
      - new = base + sum_i alpha_i * delta_i
    """
    n = len(parameters)
    if n == 0:
        raise ValueError("foolsgold: empty list")
    if n == 1:
        return copy.deepcopy(parameters[0])

    device = getattr(args, "device", torch.device("cpu"))

    if base_params is None:
        base_params = average_nn_parameters(parameters)

    deltas = [_sd_sub(p, base_params) for p in parameters]
    X = _stack_deltas(deltas, device)  # (n, P)

    eps = 1e-12
    X_norm = X.norm(p=2, dim=1, keepdim=True).clamp_min(eps)
    Xn = X / X_norm

    cs = Xn @ Xn.t()
    cs = cs - torch.diag_embed(torch.diag(cs))

    maxcs = cs.max(dim=1).values + eps  # (n,)
    cs_adj = cs.clone()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if maxcs[i] < maxcs[j]:
                cs_adj[i, j] = cs_adj[i, j] * (maxcs[i] / maxcs[j])

    wv = 1.0 - cs_adj.max(dim=1).values
    wv = torch.clamp(wv, 0.0, 1.0)

    mx = torch.clamp(wv.max(), min=eps)
    wv = wv / mx
    wv = torch.where(wv == 1.0, torch.tensor(0.99, device=wv.device), wv)

    kappa = float(getattr(args, "fg_kappa", 1.0))
    wv = kappa * (torch.log((wv / (1.0 - wv)).clamp_min(eps)) + 0.5)
    wv = torch.clamp(wv, 0.0, 1.0)  # clip ra [0,1]

    out = {k: v.clone() for k, v in base_params.items()}
    for i in range(n):
        _sd_add_(out, deltas[i], alpha=float(wv[i].item()))

    return out
