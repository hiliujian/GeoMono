import json
from pathlib import Path
import torch


@torch.inference_mode()
def fit_prior(keys, data, candidates, semantics, model, output, dataset='Cityscapes'):
    from .camera import intrinsics
    from .detector import pixels, reverse_at, visible
    from .reference import reference_grid
    from .settings import H, W
    from ..instances import at_frame, candidate_grids, image_path
    rows = []
    for index, key in enumerate(keys, 1):
        grid, _, groups = candidate_grids(Path(candidates) / (key + '.npz'), H, W)
        if not len(groups) or not (grid >= 0).any():
            continue
        _, road, _, _, _ = reference_grid(Path(semantics) / (key + '.npz'), grid)
        K = intrinsics(H, W, grid.device, data, key)
        frame = int(key.split('__')[2])
        paths = [image_path(data, at_frame(key, frame + offset, data)) for offset in (-1, 0, 1)]
        flow, _ = model.triplet(paths, H, W, endpoints=True)
        f, c = K.diag()[:2], K[:2, 2]
        xy = pixels(grid.device)
        road = road & (grid < 0)
        for side in (0, 1):
            forward = flow[2 * side].permute(1, 2, 0).double()
            target = xy + forward
            backward = reverse_at(flow[2 * side + 1].permute(1, 2, 0), target)
            cycle = (forward + backward).square().sum(-1)
            fitted = fit_ground(xy, forward, road, cycle, visible(target) & torch.isfinite(cycle), f, c)
            if fitted is None:
                continue
            homography, _, residual, _ = fitted
            U, D, V = torch.linalg.svd(homography * torch.linalg.det(homography).sign())
            if D[1] <= 0:
                continue
            homography = U @ torch.diag(D / D[1]) @ V
            a, b = D[0] / D[1], D[2] / D[1]
            cosine = ((1 + a * b) / (a + b)).clamp(-1, 1)
            sine = (1 - cosine.square()).clamp_min(0).sqrt()
            matrix = torch.eye(3, device=f.device, dtype=f.dtype).repeat(2, 1, 1)
            matrix[:, 0, 0] = cosine
            matrix[:, 2, 2] = cosine
            matrix[:, 0, 2] = torch.stack((sine, -sine))
            matrix[:, 2, 0] = -matrix[:, 0, 2]
            rotations = U @ matrix @ V
            normals = torch.linalg.svd(homography[None] - rotations).Vh[:, 0]
            normal = normals[normals[:, 1].abs().argmax()]
            signal = ((a - b) * f.mean()).square()
            weight = signal / (signal + 1 / 6 + residual.square().sum(-1).median())
            rows.append(torch.cat((normal * normal[1].sign(), weight[None])))
        if index % 32 == 0 or index == len(keys):
            print('Road prior', index, '/', len(keys), 'observations', len(rows), flush=True)
    if not rows:
        raise ValueError('The training RGB road observations do not define a road prior')
    observations = torch.stack(rows)
    vectors, weights = observations[:, :3], observations[:, 3]
    normal = (weights[:, None] * vectors).sum(0)
    normal = normal / normal.norm()
    for _ in range(200):
        influence = weights / (vectors - normal).norm(dim=1).clamp_min(torch.finfo(weights.dtype).eps)
        update = (influence[:, None] * vectors).sum(0)
        update = update / update.norm()
        if float((update - normal).norm()) < torch.finfo(weights.dtype).eps ** .5:
            break
        normal = update
    delta = vectors - normal
    radius = delta.norm(dim=1)
    robust = weights * torch.minimum(torch.ones_like(weights), radius.median() / radius.clamp_min(torch.finfo(weights.dtype).eps))
    covariance = (delta.T * robust) @ delta / robust.sum()
    if not torch.isfinite(normal).all() or not torch.isfinite(covariance).all():
        raise ValueError('The RGB road prior is not finite')
    result = dict(normal=normal.tolist(), covariance=covariance.tolist(), observations=len(weights),
                  source=f'RGB road homographies from the unlabelled {dataset} training split')
    path = Path(output)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)
    return result

def homogeneous(x):
    return torch.cat((x, torch.ones_like(x[..., :1])), -1)

def road_projection(h, point, f, c):
    ray = homogeneous((point - c) / f)
    proj = ray @ h.T
    valid = torch.isfinite(proj).all(-1) & (proj[..., 2] > 0)
    den = torch.where(valid, proj[..., 2], 1.0)
    dst = proj[..., :2] / den[..., None]
    jac_y = (h[:2, 1] - dst * h[2, 1]) * (f / f[1]) / den[..., None]
    return (dst * f + c, jac_y, valid)

def fit_ground(xy, flow, road, cycle, visible_flow, f, c):
    cells = (xy % 2 == 0).all(-1)
    alternating = (xy[..., 0] // 2 + xy[..., 1] // 2) % 2 == 0
    support = road & visible_flow & cells
    (fit, check) = (support & alternating, support & ~alternating)
    if int(fit.sum()) < 4 or not check.any():
        return None
    x = homogeneous((xy[fit] - c) / f)
    dest = xy[fit] + flow[fit]
    q = (dest - c) / f
    zero = torch.zeros_like(x)
    J = torch.stack((torch.cat((x, zero, -q[:, :1] * x[:, :2]), 1), torch.cat((zero, x, -q[:, 1:] * x[:, :2]), 1)), 1)
    variance = cycle[fit] / 2 + 1 / 6
    weight = variance.reciprocal()
    for _ in range(3):
        weighted = weight[:, None, None] * J
        normal = torch.einsum('nai,naj->ij', J, weighted)
        target = torch.einsum('nai,na->i', weighted, q)
        (param, status) = torch.linalg.solve_ex(normal, target)
        if int(status) or not torch.isfinite(param).all():
            return None
        h = torch.cat((param, param.new_ones(1))).reshape(3, 3)
        pred = x @ h.T
        residual = (pred[:, :2] / pred[:, 2:] - q) * f
        weight = torch.nan_to_num((variance + residual.square().sum(-1)).reciprocal())
    pt = xy[check].double()
    (dst, _, ok) = road_projection(h, pt, f, c)
    observed = pt + flow[check]
    residual = observed - dst
    ok &= torch.isfinite(residual).all(-1)
    if not ok.any():
        return None
    return (h, pt[ok], residual[ok], cycle[check][ok] / 2 + 1 / 6)
