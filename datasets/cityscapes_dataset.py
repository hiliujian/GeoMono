from gcdid.ground.camera import normalized_intrinsics
from .kitti_dataset import KITTIRAWDataset
from torch.utils.data import BatchSampler


class CityscapesDataset(KITTIRAWDataset):
    def check_depth(self):
        return False

    def frame_offset(self, frame_index, offset):
        return frame_index + 2 * offset

    def load_intrinsics(self, folder, frame_index):
        return normalized_intrinsics(self.data_path, folder)


class FullBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size):
        super(FullBatchSampler, self).__init__(sampler, batch_size, False)

    def __iter__(self):
        batch, padding = [], []
        for index in self.sampler:
            if len(padding) < self.batch_size:
                padding.append(index)
            batch.append(index)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            missing = self.batch_size - len(batch)
            repeated = (padding * ((missing + len(padding) - 1) // len(padding)))[:missing]
            yield batch + repeated

    def __len__(self):
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size
