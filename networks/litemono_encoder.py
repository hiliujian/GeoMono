from pathlib import Path

import torch

from third_party.LiteMono.depth_encoder import DilatedConv, LiteMono


class LiteMonoEncoder(LiteMono):
    def __init__(self, height=192, width=640, pretrained=False):
        if height == 192:
            architecture_size = (192, 640)
        elif (height, width) == (320, 1024):
            architecture_size = (320, 1024)
        else:
            raise ValueError('Lite-Mono supports height 192 or 320x1024')
        super().__init__(model='lite-mono', height=architecture_size[0], width=architecture_size[1])
        self.num_ch_enc = [64, 48, 80, 128, 128]
        if pretrained:
            path = Path(__file__).resolve().parents[1] / 'models/lite-mono-pretrain.pth'
            weights = torch.load(path, map_location='cpu')['model']
            expected = self.state_dict()
            inactive = {name + '.norm.' + field
                        for name, module in self.named_modules() if isinstance(module, DilatedConv)
                        for field in ('weight', 'bias')}
            missing = [name for name, value in expected.items()
                       if (name not in weights and name not in inactive)
                       or (name in weights and weights[name].shape != value.shape)]
            if missing:
                raise ValueError('Incompatible Lite-Mono initialization: ' + repr(missing))
            self.load_state_dict({name: weights.get(name, value)
                                  for name, value in expected.items()}, strict=True)
        self.stem_projection = torch.nn.Conv2d(48, 64, kernel_size=1)

    def forward(self, x):
        features = self.forward_features(x, pyramid=True)
        features[0] = self.stem_projection(features[0])
        return features
