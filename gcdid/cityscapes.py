import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .flow import FlowModel
from .ground.camera import geometry
from .ground.prior import fit_prior
from .ground.settings import H, W
from .instances import at_frame, candidate_names, frame_key, image_path
from .riders import pair_roles, contact_edges, confirm_edges, mounted_pairs, pack_instances
from .road_cache import read_masks
from .sampling import nearest_axis
from .temporal import PROJECT_ROOT, output_path


def atomic_json(path, value):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def write_archive(path, fields):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **fields)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def split_keys(phase):
    path = PROJECT_ROOT / 'splits/cityscapes' / (phase + '_files.txt')
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    keys = [frame_key(line) for line in lines]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate Cityscapes target frames: ' + phase)
    return keys


def source_name(key):
    city, clip, frame, _ = key.split('__')
    return f'{city}__{clip}_{int(frame):06d}.npz'


def profile_files(raw, output, keys):
    images = output / 'images'
    images.mkdir(parents=True, exist_ok=True)
    profile = dict(dataset='cityscapes', frame_step=2, road_prior='road_prior.json',
                   flow_cache=str(output / 'flow'))
    atomic_json(images / 'geometry.json', profile)
    geometry.cache_clear()
    folders = sorted({'/'.join(key.split('__')[:2]) for key in keys})
    for folder in folders:
        city, clip = folder.split('/')
        matches = sorted((raw / 'camera/train' / city).glob(clip + '_*_camera.json'))
        if not matches:
            raise FileNotFoundError('Missing Cityscapes camera file for ' + folder)
        values = json.loads(matches[0].read_text())['intrinsic']
        fx, fy = values['fx'] * .5, values['fy'] * .5
        cx, cy = values['u0'] * .5, values['v0'] * .5
        target = images / folder / 'camera.txt'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f'{fx:f},0.,{cx:f},0.,{fy:f},{cy:f},0.,0.,1.\n')
    return images


def source_image(raw, key):
    city, clip, frame, _ = key.split('__')
    return raw / 'leftImg8bit_sequence/train' / city / f'{clip}_{int(frame):06d}_leftImg8bit.png'


def prepare_image(item):
    raw, images, key = item
    destination = image_path(images, key)
    if destination.is_file():
        return
    source = source_image(raw, key)
    with Image.open(source) as image:
        if image.size != (2048, 1024):
            raise ValueError('Unexpected Cityscapes image size: ' + str(source))
        mode = getattr(Image, 'Resampling', Image).BILINEAR
        image = image.convert('RGB').resize((1024, 512), mode).crop((0, 0, 1024, 384))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(f'.{os.getpid()}.tmp')
        image.save(temporary, format='JPEG', quality=92, subsampling=0)
        temporary.replace(destination)


def prepare_images(raw, images, keys):
    required = sorted({at_frame(key, int(key.split('__')[2]) + offset, images)
                       for key in keys for offset in (-1, 0, 1)})
    missing = [key for key in required if not image_path(images, key).is_file()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, _ in enumerate(pool.map(prepare_image, ((raw, images, key) for key in missing)), 1):
            if index % 1000 == 0:
                print('Cityscapes images', index, '/', len(missing), flush=True)
    absent = [key for key in required if not image_path(images, key).is_file()]
    if absent:
        raise FileNotFoundError('Missing prepared Cityscapes triplets: ' + repr(absent[:3]))
    digest = sha256()
    for key in required:
        metadata = image_path(images, key).stat()
        digest.update(str((key, metadata.st_size, metadata.st_mtime_ns)).encode())
    return len(required), digest.hexdigest()


def decode_owner(source):
    height, width = int(source['height']), int(source['width'])
    owner = torch.full((height, width), -1, device='cuda', dtype=torch.int32)
    bits = torch.as_tensor(source['masks_bits'], device='cuda')
    shifts = torch.arange(7, -1, -1, device='cuda')
    offsets = source['masks_off']
    for index, box in enumerate(source['boxes'].tolist()):
        x0, y0, x1, y1 = map(int, box)
        crop = owner[y0:y1 + 1, x0:x1 + 1]
        packed = bits[int(offsets[index]):int(offsets[index + 1])]
        bitmap = ((packed[:, None] >> shifts) & 1).flatten()[:crop.numel()]
        crop[(crop < 0) & bitmap.reshape_as(crop).bool()] = index
    return owner[:height * 3 // 4]


def preparation_signature(args):
    digest = sha256()
    for name in ('gcdid/cityscapes.py', 'gcdid/riders.py', 'gcdid/sampling.py'):
        digest.update((PROJECT_ROOT / name).read_bytes())
    digest.update(str((args.candidates.resolve(), args.road_masks.resolve())).encode())
    return digest.hexdigest()


def frame_stamp(args, key, signature):
    name = source_name(key)
    candidate = args.candidates / name
    semantic = args.road_masks / name
    metadata = semantic.stat()
    digest = sha256(candidate.read_bytes())
    digest.update(str((signature, metadata.st_size, metadata.st_mtime_ns)).encode())
    return digest.hexdigest()


def read_frame(args, key, signature):
    name = source_name(key)
    stamp = frame_stamp(args, key, signature)
    target = args.output / 'instances' / (key + '.npz')
    semantic_target = args.output / 'semantics' / (key + '.npz')
    if target.is_file() and semantic_target.is_file():
        with np.load(target, allow_pickle=False) as saved, np.load(semantic_target, allow_pickle=False) as sem:
            if str(saved['input_stamp']) == stamp and str(sem['input_stamp']) == stamp:
                return key, stamp, None, None, None, int(saved['merged_pairs'])
    with np.load(args.candidates / name, allow_pickle=False) as source:
        candidate = {field: source[field] for field in source.files}
    semantic = args.road_masks / name
    with np.load(semantic, allow_pickle=False) as source:
        labels = source['labels']
    road = read_masks(semantic)
    return key, stamp, candidate, labels, road, 0


@torch.inference_mode()
def prepare_frame(args, item, model):
    key, stamp, source, labels, road, merged = item
    if source is None:
        return merged
    owner = decode_owner(source)
    height, width = owner.shape
    road = road.to(device=owner.device).bool().any(0)[:height]
    y, x = nearest_axis(height, H, owner.device), nearest_axis(width, W, owner.device)
    grid = owner[y[:, None], x]
    names = candidate_names(source['labels'])
    human, cycle = pair_roles(names, owner.device)
    selected = torch.ones(len(names), device=owner.device, dtype=torch.bool)
    edges = contact_edges(grid, selected, human, cycle)
    pairs = owner.new_empty((0, 2), dtype=torch.long)
    if edges is not None:
        frame = int(key.split('__')[2])
        paths = [image_path(args.output / 'images', at_frame(key, frame + step, args.output / 'images'))
                 for step in (-1, 0, 1)]
        adjacent, _ = model.triplet(paths, H, W, endpoints=True)
        pairs = mounted_pairs(grid, len(names), confirm_edges(grid, len(names), adjacent, edges))
    packed, merged_owner, _, _ = pack_instances(source, owner, pairs)
    if not torch.equal(owner >= 0, merged_owner >= 0):
        raise ValueError('Rider fusion changed the foreground extent: ' + key)
    for person, vehicle in pairs.tolist():
        if not (source['labels'][person] in (3, 4) and source['labels'][vehicle] in (5, 6)):
            raise ValueError('Invalid rider-role pair: ' + key)
    packed.update(input_stamp=np.asarray(stamp), merged_pairs=np.int32(len(pairs)))
    semantic = dict(labels=labels, owner=owner.to(torch.int16).cpu().numpy(),
                    road=road.cpu().numpy(), proposal_sources=source['src'],
                    image_height=np.int32(height), image_width=np.int32(width), input_stamp=np.asarray(stamp))
    write_archive(args.output / 'semantics' / (key + '.npz'), semantic)
    write_archive(args.output / 'instances' / (key + '.npz'), packed)
    return len(pairs)


def prepare(args):
    import fcntl
    args.output = output_path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return prepare_inputs(args)


def prepare_inputs(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Cityscapes geometry preparation requires CUDA')
    torch.set_num_threads(1)
    args.output = output_path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    train, validation = split_keys('train'), split_keys('val')
    images = profile_files(args.data, args.output, train + validation)
    unique_images, image_signature = prepare_images(args.data, images, train + validation)
    if not train or set(train) & set(validation):
        raise ValueError('Invalid Cityscapes train/validation target split')
    for directory in ('instances', 'semantics'):
        (args.output / directory).mkdir(exist_ok=True)
    signature = preparation_signature(args)
    model = FlowModel(PROJECT_ROOT, args.output / 'flow')
    complete, merged = 0, 0
    manifest_digest = sha256(image_signature.encode())
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        window = 8
        pending = {index: pool.submit(read_frame, args, key, signature)
                   for index, key in enumerate(train[:window])}
        for index, key in enumerate(train):
            item = pending.pop(index).result()
            manifest_digest.update((key + ':' + item[1]).encode())
            merged += prepare_frame(args, item, model)
            if index + window < len(train):
                pending[index + window] = pool.submit(read_frame, args, train[index + window], signature)
            complete += 1
            if complete % 100 == 0 or complete == len(train):
                status = dict(stage='instance_fusion', completed=complete, required=len(train),
                              merged_pairs=merged, seconds=round(time.monotonic() - start, 1),
                              candidate_source=str(args.candidates), device='cuda')
                atomic_json(args.output / 'status.json', status)
                print('Cityscapes input preparation', status, flush=True)
    expected = {key + '.npz' for key in train}
    for name in ('instances', 'semantics'):
        actual = {path.name for path in (args.output / name).glob('*.npz')}
        if actual != expected:
            raise ValueError('Cityscapes input frame set differs from the training split: ' + name)
    for path in sorted(images.glob('*/*/camera.txt')):
        manifest_digest.update(path.read_bytes())
    profile = geometry(str(images)).copy()
    profile['input_manifest_sha256'] = manifest_digest.hexdigest()
    atomic_json(images / 'geometry.json', profile)
    geometry.cache_clear()
    prior = images / 'road_prior.json'
    prior_stamp = sha256((signature + profile['input_manifest_sha256'] + '\n'.join(train)).encode() +
                        (PROJECT_ROOT / 'gcdid/ground/prior.py').read_bytes()).hexdigest()
    marker = args.output / 'prior-model.json'
    valid_prior = prior.is_file() and marker.is_file() and json.loads(marker.read_text()).get('signature') == prior_stamp
    if not valid_prior:
        from .precompute import reference_keys
        fit_prior(reference_keys('cityscapes'), images, args.output / 'instances',
                  args.output / 'semantics', model, prior)
        atomic_json(marker, dict(signature=prior_stamp))
    summary = dict(stage='inputs_complete', training_frames=len(train), validation_frames=len(validation),
                   triplet_images=unique_images, merged_pairs=merged, candidate_source=str(args.candidates),
                   semantic_source=str(args.road_masks), signature=signature, geometry_device='cuda',
                   input_manifest_sha256=profile['input_manifest_sha256'],
                   train_keys_sha256=sha256('\n'.join(train).encode()).hexdigest())
    atomic_json(args.output / 'summary.json', summary)
    atomic_json(args.output / 'status.json', summary)
    print('Cityscapes inputs ready', summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=PROJECT_ROOT / 'data/cityscapes')
    parser.add_argument('--candidates', type=Path, default=PROJECT_ROOT / 'candidates/cityscapes_dynamic_mask')
    parser.add_argument('--road-masks', type=Path, default=PROJECT_ROOT / 'data/cityscapes_road_masks')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'tmp/cache/cityscapes')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
