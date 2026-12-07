"""Loss functions shared by the affine fits and VoxelMorph training (PyTorch, inputs shaped (batch, channel, H, W))."""
import torch
import torch.nn.functional as F


def ncc_loss(y_true, y_pred, weight=None, win=9):
    """Negative local normalized cross-correlation (squared), as in VoxelMorph.

    Variances are clamped at 0 and the correlation at 1: in large flat areas (e.g. a log-scaled background) float32
    rounding makes the variances slightly negative, which otherwise lets the correlation blow up and training diverge.

    Parameters
    ----------
    y_true, y_pred : torch.Tensor
        Images, shape (B, 1, H, W).
    weight : torch.Tensor or None
        Per-pixel weight (e.g. 0 in excluded regions), shape (B, 1, H, W).
    win : int
        Window size (pixels).

    Returns
    -------
    torch.Tensor
        Scalar loss in [-1, 0]; lower is more similar.
    """
    nd = y_true.dim() - 2
    kernel = torch.ones([1, 1] + [win] * nd, device=y_true.device)
    conv = getattr(F, f"conv{nd}d")
    pad = win // 2
    n = win ** nd
    i_img, j_img = y_true, y_pred
    i_sum, j_sum = conv(i_img, kernel, padding=pad), conv(j_img, kernel, padding=pad)
    i2_sum, j2_sum = conv(i_img * i_img, kernel, padding=pad), conv(j_img * j_img, kernel, padding=pad)
    ij_sum = conv(i_img * j_img, kernel, padding=pad)
    u_i, u_j = i_sum / n, j_sum / n
    cross = ij_sum - u_j * i_sum - u_i * j_sum + u_i * u_j * n
    i_var = (i2_sum - 2 * u_i * i_sum + u_i * u_i * n).clamp(min=0)
    j_var = (j2_sum - 2 * u_j * j_sum + u_j * u_j * n).clamp(min=0)
    cc = (cross * cross / (i_var * j_var + 1e-5)).clamp(max=1)
    return -(cc.mean() if weight is None else (cc * weight).sum() / weight.sum())


def smoothness_loss(flow):
    """Mean squared spatial gradient of a field (diffusion regularizer).

    Parameters
    ----------
    flow : torch.Tensor
        Shape (B, ndim, H, W).

    Returns
    -------
    torch.Tensor
        Scalar.
    """
    nd = flow.dim() - 2
    total = 0.0
    for d in range(2, 2 + nd):
        a = [slice(None)] * flow.dim()
        b = [slice(None)] * flow.dim()
        a[d], b[d] = slice(1, None), slice(None, -1)
        total = total + torch.mean((flow[tuple(a)] - flow[tuple(b)]) ** 2)
    return total / nd


def jacobian_determinant(disp):
    """Jacobian determinant of x + disp(x) by forward differences.

    Parameters
    ----------
    disp : torch.Tensor
        Displacement field, shape (B, ndim, H, W).

    Returns
    -------
    torch.Tensor
        Shape (B, H-1, W-1); values <= 0 mean folding.
    """
    nd = disp.dim() - 2
    core = tuple(slice(0, -1) for _ in range(nd))
    grads = []
    for d in range(nd):
        hi = [slice(0, -1)] * nd
        hi[d] = slice(1, None)
        grads.append(disp[(slice(None), slice(None)) + tuple(hi)] - disp[(slice(None), slice(None)) + core])
    jac = torch.stack(grads, dim=-1).movedim(1, -2) + torch.eye(nd, device=disp.device)
    return torch.det(jac)
