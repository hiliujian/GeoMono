# Exploiting Ground Geometry for Self-Supervised Monocular Depth Estimation in Dynamic Scenes (GeoMono)

## ⏳ Training

### KITTI

To train GeoMono with MPViT-S at 640×192, run

```bash
bash run_train.sh kitti_640 0
```

To train at 1024×320, run

```bash
WIDTH=1024 HEIGHT=320 bash run_train.sh kitti_1024 0
```

### Cityscapes

To train at 512×192, run

```bash
DATASET=cityscapes bash run_train.sh cityscapes_512 0
```

### Other encoders

To use Lite-Mono or ResNet-18, set `--depth_backbone` as in these KITTI examples.

```bash
EXTRA="--depth_backbone lite_mono" bash run_train.sh kitti_litemono 0
EXTRA="--depth_backbone resnet18" bash run_train.sh kitti_resnet18 0
```

<details>
<summary>Training data and pretrained weights</summary>

| Input | Path |
| --- | --- |
| KITTI Raw rectified JPEGs | `data/kitti/` |
| KITTI instance and road masks (NPZ) | `candidates/kitti_dynamic_mask/` and `data/road_masks/` |
| Cityscapes sequences and calibration | `data/cityscapes/leftImg8bit_sequence/train/` and `data/cityscapes/camera/train/` |
| Cityscapes instance and road masks (NPZ) | `candidates/cityscapes_dynamic_mask/` and `data/cityscapes_road_masks/` |
| WAFT-A1 weights | `models/waft/tar-c-t.pth` |
| MPViT-S or Lite-Mono initialization | `models/mpvit_small.pth` or `models/lite-mono-pretrain.pth` |

</details>

## 📊 KITTI evaluation

To evaluate a downloaded model without training, first run `bash setup_env.sh`.

Export the ground truth for the Eigen split once using the KITTI Raw calibration files and Velodyne scans.

```bash
.venv_train/bin/python export_gt_depth.py --data_path data/kitti --split eigen
```

To evaluate the final checkpoint from the 640×192 run, use

```bash
bash evaluate.sh tmp/kitti_640/models/weights_19 0
```

For other checkpoints, pass the folder containing `encoder.pth` and `depth.pth`. Keep `opt.json` one level above it so the evaluator can identify the encoder.

## 📦 Trained models

| Dataset | Resolution | MPViT-S | Lite-Mono | ResNet-18 |
| --- | --- | --- | --- | --- |
| KITTI | 640×192 | [Download](https://drive.google.com/drive/folders/1X3smuqAgHky60S1aZNEjXT5hLqLEY1ht) | [Download](https://drive.google.com/drive/folders/1Bn_V61z_cMP5Yc01trZ_8kOAVdE7ebzl) | [Download](https://drive.google.com/drive/folders/1sWj15lA-iFRRqo57ZmKLThbb52Zkoy_m) |
| KITTI | 1024×320 | [Download](https://drive.google.com/drive/folders/1uaQlqpRe-PYUo1vZLktB5gZV0V8tyT9k) | [Download](https://drive.google.com/drive/folders/1eOXb3JfqBcUHSLipii_eYvPC0aJoXmzE) | [Download](https://drive.google.com/drive/folders/1nxLaYLjMml9JB-C-1k6oeOg9ml7AowUM) |
| Cityscapes | 512×192 | [Download](https://drive.google.com/drive/folders/1xGllmuHi3PVf86x9_eYiEIkmKYe4FSwE) | [Download](https://drive.google.com/drive/folders/1AA5aIZN-9CLqwPiY1KXuxHhFW3Qh6l9u) | [Download](https://drive.google.com/drive/folders/1Bs4IVs3_fYMTJbxKsx2u-ZG-Ii3ATE47) |
