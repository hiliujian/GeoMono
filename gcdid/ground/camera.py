from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch


NORMALIZED_K = ((0.58, 0, 0.5, 0),
                (0, 1.92, 0.5, 0),
                (0, 0, 1, 0),
                (0, 0, 0, 1))


@lru_cache(maxsize=16)
def geometry(data):
    path = Path(data) / 'geometry.json'
    return json.loads(path.read_text()) if path.is_file() else {}


@lru_cache(maxsize=4096)
def camera_values(data, folder):
    return np.loadtxt(Path(data) / folder / 'camera.txt', delimiter=',').tolist()


def normalized_intrinsics(data=None, folder=None, device=None):
    calibrated = data is not None and geometry(str(data)).get('dataset') == 'cityscapes'
    if calibrated:
        values = camera_values(str(data), folder)
        rows = ((values[0], 0, values[2], 0), (0, values[4], values[5], 0),
                (0, 0, 1, 0), (0, 0, 0, 1))
    else:
        rows = NORMALIZED_K
    matrix = (np.array(rows, dtype=np.float32) if device is None
              else torch.tensor(rows, device=device, dtype=torch.float32))
    if calibrated:
        if device is not None:
            matrix = matrix.double()
        matrix[0] /= 1024
        matrix[1] /= 384
        if device is not None:
            matrix = matrix.float()
    return matrix


def intrinsics(height, width, device, data=None, key=None):
    folder = '/'.join(key.split('__')[:2]) if key is not None else None
    matrix = normalized_intrinsics(data, folder, device)[:3, :3]
    matrix[0] *= width
    matrix[1] *= height
    return matrix.double()
