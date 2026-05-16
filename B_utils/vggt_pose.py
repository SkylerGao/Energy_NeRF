import logging
from pathlib import Path

import numpy as np
import torch


def resolve_vggt_pose_path(path_value, data_name):
    if path_value:
        return Path(path_value).expanduser()
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "B_dataset" / "vggt-synthetic" / data_name / "train.npy"


def normalize_frame_names(names):
    if names is None:
        return None
    return [Path(name).name for name in names]


def order_vggt_poses(vggt_poses, vggt_names=None, train_image_names=None):
    if train_image_names is None or vggt_names is None:
        return vggt_poses

    vggt_names = normalize_frame_names(vggt_names)
    train_image_names = normalize_frame_names(train_image_names)
    pose_map = dict(zip(vggt_names, vggt_poses))
    missing = [name for name in train_image_names if name not in pose_map]
    if missing:
        raise KeyError("VGGT pose file is missing training frame: {}".format(missing[0]))
    return np.stack([pose_map[name] for name in train_image_names], axis=0)


def estimate_scale_from_all_cameras(source_c2w, reference_c2w, align_rot, align_camera_id):
    source_ref_center = source_c2w[align_camera_id, :3, 3]
    reference_ref_center = reference_c2w[align_camera_id, :3, 3]
    source_offsets = source_c2w[:, :3, 3] - source_ref_center
    reference_offsets = reference_c2w[:, :3, 3] - reference_ref_center
    rotated_source_offsets = source_offsets @ align_rot.T
    denom = torch.sum(rotated_source_offsets ** 2).clamp_min(1e-8)
    scale = torch.sum(reference_offsets * rotated_source_offsets) / denom
    return float(scale.detach().cpu())


def parse_align_scale(align_scale):
    if align_scale is None:
        return None
    if isinstance(align_scale, str):
        align_scale = align_scale.strip().lower()
        if align_scale in ("", "auto", "all", "all_cameras"):
            return None
    return float(align_scale)


def align_poses_by_single_camera(source_c2w, reference_c2w, align_camera_id=0, align_scale=None):
    source_c2w = torch.as_tensor(source_c2w, dtype=torch.float32)
    reference_c2w = torch.as_tensor(reference_c2w, dtype=torch.float32)
    if source_c2w.shape != reference_c2w.shape:
        raise ValueError("VGGT poses and GT poses must have the same shape, got {} and {}".format(
            tuple(source_c2w.shape),
            tuple(reference_c2w.shape)))

    align_camera_id = int(align_camera_id)
    if align_camera_id < 0 or align_camera_id >= source_c2w.shape[0]:
        raise IndexError("vggt_align_camera_id={} is outside [0, {}).".format(
            align_camera_id,
            source_c2w.shape[0]))

    source_ref = source_c2w[align_camera_id]
    gt_ref = reference_c2w[align_camera_id]
    align_rot = gt_ref[:3, :3] @ source_ref[:3, :3].T
    align_scale = parse_align_scale(align_scale)
    if align_scale is None:
        align_scale = estimate_scale_from_all_cameras(
            source_c2w,
            reference_c2w,
            align_rot,
            align_camera_id)
    align_trans = gt_ref[:3, 3] - align_scale * (align_rot @ source_ref[:3, 3])

    aligned = source_c2w.clone()
    aligned[:, :3, :3] = align_rot @ source_c2w[:, :3, :3]
    aligned[:, :3, 3] = align_scale * (source_c2w[:, :3, 3] @ align_rot.T) + align_trans
    aligned[:, 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=aligned.dtype)
    return aligned, align_scale


def load_aligned_vggt_poses(sys_param, reference_c2w):
    path = resolve_vggt_pose_path(sys_param.get("vggt_pose_path", ""), sys_param["data_name"])
    if not path.is_file():
        raise FileNotFoundError("VGGT pose file not found: {}".format(path))

    data = np.load(path, allow_pickle=True).item()
    pose_key = sys_param.get("vggt_pose_key", "poses_all")
    if pose_key not in data:
        raise KeyError("VGGT pose key '{}' not found in {}".format(pose_key, path))

    vggt_poses = np.asarray(data[pose_key], dtype=np.float32)
    if str(sys_param.get("vggt_pose_type", "c2w")).lower() == "w2c":
        vggt_poses = np.linalg.inv(vggt_poses)

    vggt_poses = order_vggt_poses(
        vggt_poses,
        vggt_names=data.get(sys_param.get("vggt_name_key", "names"), None),
        train_image_names=sys_param.get("train_image_names", None))

    aligned, align_scale = align_poses_by_single_camera(
        vggt_poses,
        reference_c2w,
        align_camera_id=sys_param.get("vggt_align_camera_id", 0),
        align_scale=sys_param.get("vggt_align_scale", None))
    logging.info("VGGT pose init loaded from: {}".format(path))
    logging.info("VGGT poses aligned by camera id {} with scale {}".format(
        int(sys_param.get("vggt_align_camera_id", 0)),
        align_scale))
    return aligned
