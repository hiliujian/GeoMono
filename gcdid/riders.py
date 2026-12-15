import numpy as np
import torch
from torch.nn import functional as F

HUMAN = ("person", "pedestrian", "rider", "cyclist", "bicyclist", "motorcyclist")
CYCLE = ("bicycle", "motorcycle", "motorbike")

def observed_cycle(flow, flipped):
    (batch, _, _, height, width) = flow.shape
    (dtype, device) = (flow.dtype, flow.device)
    (yy, xx) = torch.meshgrid(torch.arange(height, device=device, dtype=dtype), torch.arange(width, device=device, dtype=dtype), indexing='ij')
    pixel = torch.stack((xx, yy))
    limits = pixel.new_tensor((width - 1, height - 1))[:, None, None]
    start = pixel[None, None]
    dst = start + flow[:, ::2]
    finite = torch.isfinite(dst).all(2)
    inside = finite & (dst >= 0).all(2) & (dst <= limits).all(2)
    dst = torch.where(inside[:, :, None], dst, start)
    grid = (2 * dst / limits - 1).flatten(0, 1).permute(0, 2, 3, 1)
    reverse = F.grid_sample(flow[:, 1::2].flatten(0, 1), grid, mode='bilinear', align_corners=True)
    back = dst + reverse.reshape(batch, 2, 2, height, width)
    returned = torch.isfinite(back).all(2) & (back >= 0).all(2) & (back <= limits).all(2)
    observed = (inside & returned).all(1)
    extent = (back - start).abs().amax(1)
    extent = torch.where(observed[:, None], extent, 0.0)
    return (torch.where(flipped[:, None, None], observed.flip(-1), observed), torch.where(flipped[:, None, None, None], extent.flip(-1), extent))

def pair_roles(names, device):
    human = torch.tensor([name in HUMAN for name in names], device=device, dtype=torch.bool)
    cycle = torch.tensor([name in CYCLE for name in names], device=device, dtype=torch.bool)
    return (human, cycle)

def contact_edges(grid, selected, human, cycle):
    if not grid.is_cuda:
        raise ValueError('Rider pairing requires CUDA masks')
    n = len(selected)
    if not n or not (human.any() and cycle.any() and selected.any()):
        return None
    (height, width) = grid.shape
    (y, x) = torch.where(grid >= 0)
    idx = grid[y, x].long()
    area = torch.bincount(idx, minlength=n).clamp_min(1)
    xmin = x.new_full((n,), width).scatter_reduce_(0, idx, x, reduce='amin')
    xmax = x.new_full((n,), -1).scatter_reduce_(0, idx, x, reduce='amax')
    ymin = y.new_full((n,), height).scatter_reduce_(0, idx, y, reduce='amin')
    centre_x = torch.zeros(n, device=grid.device).scatter_add_(0, idx, x.float()) / area
    centre_y = torch.zeros_like(centre_x).scatter_add_(0, idx, y.float()) / area
    delta = torch.arange(-1, 2, device=grid.device)
    px = torch.arange(width, device=grid.device)
    adjacent_x = px + delta[:, None]
    qx = adjacent_x.clamp(0, width - 1)
    first = grid[:-1][None].expand(len(delta), -1, -1).long()
    second = grid[1:][:, qx].transpose(0, 1).long()
    h = first.clamp_min(0)
    b = second.clamp_min(0)
    possible = (first >= 0) & (second >= 0) & human[h] & cycle[b] & (selected[h] | selected[b]) & (ymin[h] < ymin[b]) & (centre_y[h] < centre_y[b]) & (centre_x[h] >= xmin[b]) & (centre_x[h] <= xmax[b]) & (adjacent_x == qx)[:, None]
    if not possible.any():
        return None
    (k, row, col) = torch.where(possible)
    (h, b) = (first[k, row, col], second[k, row, col])
    (bx, by) = (qx[k, col], row + 1)
    return (h, b, row, col, by, bx)

def confirm_edges(grid, n, flow, edges):
    if flow.device != grid.device:
        raise ValueError('Rider pairing requires CUDA flow')
    (h, b, row, col, by, bx) = edges
    (observed, extent) = observed_cycle(flow[None], grid.new_zeros((1,), dtype=torch.bool))
    first_step = flow[::2][:, :, row, col]
    next_step = flow[::2][:, :, by, bx]
    displacement = torch.stack((bx - col, by - row))
    bound = displacement.abs() + 1 + extent[0, :, row, col] + extent[0, :, by, bx]
    agrees = ((displacement + next_step - first_step).abs() <= bound).all(dim=0).all(dim=0)
    agrees &= observed[0, row, col] & observed[0, by, bx]
    key = h * n + b
    seen = torch.bincount(key, minlength=n * n).reshape(n, n)
    stable = torch.bincount(key[agrees], minlength=n * n).reshape(n, n)
    evidence = torch.where(stable > seen - stable, stable, 0)
    best_human = (evidence == evidence.amax(0, keepdim=True)) & (evidence > 0)
    best_cycle = (evidence == evidence.amax(1, keepdim=True)) & (evidence > 0)
    unique = best_human & best_cycle & (best_human.sum(0, keepdim=True) == 1) & (best_cycle.sum(1, keepdim=True) == 1)
    return unique.nonzero()

def mounted_pairs(grid, count, pairs):
    (height, width) = grid.shape
    (y, x) = torch.where(grid >= 0)
    ids = grid[y, x].long()
    left = x.new_full((count,), width).scatter_reduce_(0, ids, x, reduce='amin')
    right = x.new_full((count,), -1).scatter_reduce_(0, ids, x, reduce='amax')
    bottom = y.new_full((count,), -1).scatter_reduce_(0, ids, y, reduce='amax')
    (people, cycles) = pairs.T
    cycle_centre = left[cycles] + right[cycles]
    contained = (2 * left[people] <= cycle_centre) & (cycle_centre <= 2 * right[people])
    visible = (bottom[cycles] > bottom[people]) & (bottom[cycles] < height - 1)
    return pairs[contained & visible]



def pack_instances(source, owner, pairs):
    total = len(source['labels'])
    device = owner.device
    keep = torch.ones(total, device=device, dtype=torch.bool)
    (humans, cycles) = pairs.T
    keep[humans] = False
    remaining = torch.where(keep)[0]
    remap = torch.full((total + 1,), -1, device=device, dtype=torch.int32)
    remap[1:][keep] = torch.arange(len(remaining), device=device, dtype=torch.int32)
    remap[humans + 1] = remap[cycles + 1]
    merged = remap[owner.long() + 1]
    cpu_keep = keep.cpu().numpy()
    fields = {name: source[name][cpu_keep].copy() for name in ('labels', 'scores', 'src', 'ids')}
    fields['labels'][np.isin(remaining.cpu().numpy(), cycles.cpu().numpy())] = 4
    (boxes, bits, offsets, areas) = ([], [], [0], [])
    shift = torch.arange(7, -1, -1, device=device)
    for index in range(len(remaining)):
        occupied = merged == index
        (ys, xs) = torch.where(occupied)
        if len(xs):
            box = torch.stack((xs.min(), ys.min(), xs.max(), ys.max())).tolist()
            (x0, y0, x1, y1) = box
            bitmap = occupied[y0:y1 + 1, x0:x1 + 1].flatten().to(torch.uint8)
        else:
            box = [0, 0, 0, 0]
            bitmap = torch.zeros(1, device=device, dtype=torch.uint8)
        padded = torch.nn.functional.pad(bitmap, (0, -len(bitmap) % 8))
        packed = (padded.view(-1, 8) << shift).sum(1).to(torch.uint8).cpu().numpy()
        boxes.append(box)
        bits.append(packed)
        offsets.append(offsets[-1] + len(packed))
        areas.append(len(xs))
    fields.update(boxes=np.asarray(boxes, dtype=source['boxes'].dtype).reshape(-1, 4), masks_bits=np.concatenate(bits) if bits else np.zeros(0, dtype=np.uint8), masks_off=np.asarray(offsets, dtype=np.int32), areas=np.asarray(areas, dtype=np.int32), height=np.int32(owner.shape[0]), width=np.int32(owner.shape[1]), n_raw=source['n_raw'], n_sam_masks=source['n_sam_masks'], provenance=source['provenance'])
    return (fields, merged, remaining, remap)
