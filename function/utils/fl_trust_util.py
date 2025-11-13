from typing import List, Dict, Tuple, Iterable, Optional, Sequence, Any
import torch
from torch import nn

EPS = 1e-12

# ==================== Helper: flatten / unflatten ====================

def _ordered_keys(ref_state: Dict[str, torch.Tensor]) -> Tuple[str, ...]:
    # state_dict vốn là OrderedDict; giữ nguyên thứ tự khóa
    return tuple(ref_state.keys())

def _flatten_by_order(state: Dict[str, torch.Tensor],
                      keys: Iterable[str],
                      device: Optional[torch.device] = None,
                      dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Ghép tất cả tensor trong state theo đúng thứ tự 'keys' thành 1 vector."""
    vecs = []
    for k in keys:
        t = state[k]
        if not torch.is_tensor(t):
            continue
        t = t.detach()
        if t.dtype != dtype:
            t = t.to(dtype=dtype)
        if device is not None:
            t = t.to(device)
        vecs.append(t.reshape(-1))
    if not vecs:
        return torch.tensor([], device=device, dtype=dtype)
    return torch.cat(vecs, dim=0)

def _vector_to_state_dict(vec: torch.Tensor,
                          ref_state: Dict[str, torch.Tensor],
                          keys: Iterable[str]) -> Dict[str, torch.Tensor]:
    """Chuyển ngược 1 vector -> state_dict theo shape và dtype của ref_state."""
    out: Dict[str, torch.Tensor] = {}
    offset = 0
    for k in keys:
        t_ref = ref_state[k]
        numel = t_ref.numel()
        if numel == 0:
            out[k] = t_ref.detach().clone()
            continue
        piece = vec[offset: offset + numel]
        piece = piece.reshape(t_ref.shape).to(dtype=t_ref.dtype, device=t_ref.device)
        out[k] = piece
        offset += numel
    return out

def _cosine(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    den = (u.norm(p=2) * v.norm(p=2)).clamp_min(EPS)
    return (u @ v) / den

# ==================== Utilities for picking reconstruction ====================

def _ensure_2d(t: torch.Tensor) -> torch.Tensor:
    """Đưa tensor về dạng [B, F] nếu có thể (flatten theo chiều còn lại)."""
    if t.dim() == 2:
        return t
    if t.dim() > 2:
        b = t.shape[0]
        return t.reshape(b, -1)
    # 1D hoặc khác: thêm batch dim
    return t.reshape(1, -1)

def _pick_reconstruction_from_outputs(out_obj: Any, x: torch.Tensor) -> torch.Tensor:
    """
    Chọn tensor đầu ra phù hợp để tính MSE với x:
      - Nếu là tensor: trả về luôn (sẽ kiểm tra/chỉnh shape sau).
      - Nếu là (list/tuple): ưu tiên phần tử có shape == x.shape,
        rồi đến phần tử có cùng số feature cuối ([-1] bằng nhau),
        nếu không có thì lấy phần tử có F lớn nhất (gần với input nhất).
      - Nếu là dict: ưu tiên các khóa phổ biến ('recon', 'x_recon', 'reconstruction', 'x_hat', 'output'),
        sau đó rơi về quy tắc shape như trên.
    """
    # Chuẩn hóa x về 2D để so sánh
    x2 = _ensure_2d(x)

    # Case 1: single tensor
    if torch.is_tensor(out_obj):
        return _ensure_2d(out_obj)

    # Chuẩn hóa thành danh sách các candidate tensor
    candidates: Sequence[torch.Tensor] = ()

    if isinstance(out_obj, (list, tuple)):
        candidates = [t for t in out_obj if torch.is_tensor(t)]
    elif isinstance(out_obj, dict):
        # ưu tiên theo khóa gợi ý reconstruction
        prefer_keys = ["recon", "x_recon", "reconstruction", "x_hat", "output"]
        for k in prefer_keys:
            if k in out_obj and torch.is_tensor(out_obj[k]):
                return _ensure_2d(out_obj[k])
        # nếu không có, gom tất cả tensor
        candidates = [t for t in out_obj.values() if torch.is_tensor(t)]

    # Không có tensor nào -> lỗi
    if not candidates:
        raise RuntimeError("[FL-Trust] Không tìm được tensor output hợp lệ từ mô hình để tính MSE.")

    # 1) Ưu tiên tensor có shape trùng hoàn toàn
    for t in candidates:
        t2 = _ensure_2d(t)
        if t2.shape == x2.shape:
            return t2
        
    # 2) Ưu tiên tensor có cùng số feature (chiều cuối) với x
    for t in candidates:
        t2 = _ensure_2d(t)
        if t2.shape[-1] == x2.shape[-1]:
            return t2

    # 3) Fallback: lấy tensor có số feature lớn nhất (gần input nhất)
    t_best = max(candidates, key=lambda z: _ensure_2d(z).shape[-1])
    return _ensure_2d(t_best)

# ==================== Server update on root data (g0) ====================

@torch.no_grad()
def _clone_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}

def _first_batch(dl):
    for batch in dl:
        return batch
    return None

def _get_inputs(batch):
    # DataLoader có thể trả (x), (x, y) hoặc dict. Với AE, mục tiêu = x.
    if isinstance(batch, (list, tuple)):
        x = batch[0]
    elif isinstance(batch, dict):
        x = batch.get("x", batch.get("features", None))
        if x is None:
            x = next(iter(batch.values()))
    else:
        x = batch
    return x

def compute_server_update_g0(model: nn.Module,
                             root_loader,
                             loss_fn: nn.Module,
                             lr: float,
                             device: torch.device,
                             keys_for_flatten: Optional[Tuple[str, ...]] = None) -> torch.Tensor:
    """
    Tính vector cập nhật phía server (g0) bằng cách fine-tune 1 mini-batch trên root set.

    ### BẮT ĐẦU TÍCH HỢP FL-TRUST ###
    Vá chọn đúng "reconstruction" để MSE với x:
    - Nếu model trả tuple/list/dict, tự động chọn tensor phù hợp (shape == x hoặc cùng F).
    ### KẾT THÚC TÍCH HỢP FL-TRUST ###
    """
    model = model.to(device)
    model.train()

    ref_state = _clone_weights(model)
    if keys_for_flatten is None:
        keys_for_flatten = _ordered_keys(ref_state)
    w0_vec = _flatten_by_order(ref_state, keys_for_flatten, device=device)

    batch = _first_batch(root_loader)
    if batch is None:
        return torch.zeros_like(w0_vec)

    x = _get_inputs(batch)
    x = x.to(device)

    opt = torch.optim.SGD(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)

    out = model(x)
    # ### BẮT ĐẦU TÍCH HỢP FL-TRUST ###
    recon = _pick_reconstruction_from_outputs(out, x)
    # ### KẾT THÚC TÍCH HỢP FL-TRUST ###
    loss = loss_fn(recon, _ensure_2d(x))
    loss.backward()
    opt.step()

    new_state = model.state_dict()
    w1_vec = _flatten_by_order(new_state, keys_for_flatten, device=device)
    g0 = w1_vec - w0_vec
    return g0

# ==================== FL-Trust aggregation (server side) ====================

def fltrust_aggregate(global_model: nn.Module,
                      client_states: List[Dict[str, torch.Tensor]],
                      root_loader,
                      loss_fn: nn.Module,
                      lr: float,
                      device: torch.device) -> Dict[str, torch.Tensor]:
    """
    FL-Trust:
      1) Tính g0 từ root data tại server.
      2) TS_i = ReLU( cos(gi, g0) ).
      3) Chuẩn hóa gi về cùng độ lớn với g0.
      4) g = trung bình có trọng số theo TS_i.
      5) w_new = w_old + g.
    """
    ref_state = global_model.state_dict()
    keys = _ordered_keys(ref_state)

    w_vec = _flatten_by_order(ref_state, keys, device=device)
    g0 = compute_server_update_g0(global_model, root_loader, loss_fn, lr, device, keys_for_flatten=keys)

    g0_norm = g0.norm(p=2).clamp_min(EPS)
    weighted_sum = torch.zeros_like(w_vec)
    ts_sum = 0.0

    for cs in client_states:
        gi = _flatten_by_order(cs, keys, device=device) - w_vec
        ci = _cosine(gi, g0)
        tsi = torch.clamp(ci, min=0.0)                        # ReLU(cos)
        gi_bar = (g0_norm / gi.norm(p=2).clamp_min(EPS)) * gi # chuẩn hóa độ lớn

        weighted_sum = weighted_sum + (tsi * gi_bar)
        ts_sum += float(tsi.item())

    g = g0 if ts_sum <= EPS else (weighted_sum / ts_sum)
    w_new = w_vec + g
    new_state = _vector_to_state_dict(w_new, ref_state, keys)