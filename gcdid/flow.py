from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import os
import sys,json
import numpy as np
from PIL import Image
import torch
from gcdid.sampling import resize_rgb


class FlowModel:
    def __init__(self,root,cache=None):
        self.root = Path(root)
        from gcdid.temporal import output_path
        self.cache = output_path(cache) if cache is not None else None
        self.model = None
        self.signature = None
        if self.cache is None:
            self.load()

    def load(self):
        root = self.root
        sys.path.insert(0,str(root/'third_party/WAFT'))
        from model.waft_a1 import WAFT

        config = root / 'third_party/WAFT/config/a1/tar-c-t.json'
        self.model = WAFT(SimpleNamespace(**json.loads(config.read_text()))).eval().cuda()
        weights=torch.load(root/'models/waft/tar-c-t.pth',map_location='cpu',weights_only=False)
        self.model.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()})

    @staticmethod
    def image(path,height,width):
        with Image.open(path) as source:
            rgb=torch.from_numpy(np.array(source.convert('RGB'))).cuda()
        return resize_rgb(rgb,height,width)

    @torch.inference_mode()
    def pair(self,a,b):
        """Forward and reverse inference in one GPU batch."""
        if self.model is None:
            self.load()
        return self.model(torch.stack((a, b)), torch.stack((b, a)))['flow'][-1]

    @torch.inference_mode()
    def triplet(self, paths, height, width, *, endpoints=False):
        destination = None
        if self.cache is not None:
            if self.signature is None:
                digest = sha256()
                files = [self.root / name for name in ('models/waft/tar-c-t.pth',
                         'third_party/WAFT/config/a1/tar-c-t.json', 'gcdid/flow.py', 'gcdid/sampling.py')]
                files.extend(sorted((self.root / 'third_party/WAFT/model').rglob('*.py')))
                for path in files:
                    with path.open('rb') as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b''):
                            digest.update(block)
                self.signature = digest.hexdigest()
            stamp = sha256((self.signature + str((height, width, endpoints))).encode())
            for path in paths:
                stamp.update(Path(path).read_bytes())
            identity = stamp.hexdigest()
            destination = self.cache / (identity + '.npz')
            if destination.is_file():
                with np.load(destination, allow_pickle=False) as source:
                    adjacent = torch.as_tensor(source['flow'], device='cuda')
                    return (adjacent, torch.as_tensor(source['endpoint'], device='cuda')) if endpoints else adjacent
        before, center, after = (self.image(path, height, width) for path in paths)
        adjacent = torch.cat((self.pair(center, before), self.pair(center, after))).float()
        endpoint = self.pair(before, after).float() if endpoints else None
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(f'.{os.getpid()}.tmp')
            arrays = dict(flow=adjacent.cpu().numpy())
            if endpoints:
                arrays['endpoint'] = endpoint.cpu().numpy()
            try:
                with temporary.open('wb') as stream:
                    np.savez(stream, **arrays)
                temporary.replace(destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
        if endpoints:
            return adjacent, endpoint
        return adjacent
