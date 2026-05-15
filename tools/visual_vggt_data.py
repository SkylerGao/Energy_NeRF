import argparse
import json
import torch
import numpy as np
from pathlib import Path

try:
    import open3d as o3d
except ImportError:
    o3d = None


class Visual_All_Data():
    # backend 可选: "o3d"/"open3d" 或 "matplotlib"/"mpl"
    def __init__(self, backend="o3d"):
        self.backend = self._normalize_backend(backend)
        self.window_h = 720
        self.window_w = 1080
        self.background_color = [1.0, 1.0, 1.0]
        self.vis_window = None
        self._mpl_points = []

    def _normalize_backend(self, backend):
        backend = backend.lower()
        if backend in ("o3d", "open3d"):
            return "o3d"
        if backend in ("matplotlib", "mpl"):
            return "matplotlib"
        raise ValueError('backend must be one of: "o3d", "open3d", "matplotlib", "mpl"')

    def _require_o3d(self):
        if o3d is None:
            raise ImportError('Open3D is not installed. Please use backend="matplotlib" or install open3d.')
        return o3d

    def _require_matplotlib(self):
        import matplotlib.pyplot as plt

        return plt

    # 初始化绘图的模板
    def setting_show_window(self):
        if self.backend == "o3d":
            o3d_module = self._require_o3d()
            vis = o3d_module.visualization.VisualizerWithKeyCallback()
            vis.create_window(width=self.window_w, height=self.window_h)
            render_option = vis.get_render_option()
            render_option.background_color = np.array(self.background_color)
            self.vis_window = vis
            return vis

        plt = self._require_matplotlib()
        fig = plt.figure(figsize=(self.window_w / 100, self.window_h / 100), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        fig.patch.set_facecolor(self.background_color)
        ax.set_facecolor(self.background_color)
        ax.grid(True, alpha=0.25)
        text_color = "white" if np.mean(self.background_color) < 0.5 else "black"
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.xaxis.label.set_color(text_color)
        ax.yaxis.label.set_color(text_color)
        ax.zaxis.label.set_color(text_color)
        ax.tick_params(colors=text_color)
        ax.title.set_color(text_color)
        self.vis_window = (fig, ax)
        self._mpl_points = []
        return self.vis_window

    def _to_numpy(self, data):
        if data is None:
            return None
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        return np.asarray(data)

    def _prepare_poses(self, c2w_rt, order=None):
        c2w_rt = self._to_numpy(c2w_rt)
        if order is not None:
            order_copy = sorted(order)
            index_map = {id_order: idx for idx, id_order in enumerate(order_copy)}
            c2w_rt = np.stack([c2w_rt[index_map[id_order]] for id_order in order], axis=0)

        poses = []
        for c2w in c2w_rt:
            if c2w.shape == (3, 4):
                c2w = np.vstack([c2w, np.array([0, 0, 0, 1], dtype=c2w.dtype)])
            assert c2w.shape == (4, 4), "RT matrix must be 4x4 or 3x4"
            poses.append(c2w.astype(np.float64))
        return poses

    def _camera_points(self, c2w, cam_width, cam_height, f):
        points = np.array(
            [
                [0, 0, 0],
                [-cam_width, -cam_height, f],
                [cam_width, -cam_height, f],
                [cam_width, cam_height, f],
                [-cam_width, cam_height, f],
            ],
            dtype=np.float64,
        )
        points_h = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
        return (c2w @ points_h.T).T[:, :3]

    # 绘制相机外形。Open3D 后端返回 geometry list；Matplotlib 后端会直接画到 ax。
    def draw_camera(
        self,
        c2w,
        cam_width=0.32 / 2,
        cam_height=0.24 / 2,
        f=0.10,
        color=(0, 1, 0),
        show_axis=True,
        ax=None,
    ):
        if self.backend == "o3d":
            return self._draw_camera_o3d(c2w, cam_width, cam_height, f, color, show_axis)

        if ax is None:
            _, ax = self.setting_show_window()
        points = self._draw_camera_matplotlib(ax, c2w, cam_width, cam_height, f, color, show_axis)
        return points

    def _draw_camera_o3d(self, c2w, cam_width, cam_height, f, color, show_axis):
        o3d_module = self._require_o3d()
        points = [[0, 0, 0], [-cam_width, -cam_height, f], [cam_width, -cam_height, f],
                  [cam_width, cam_height, f], [-cam_width, cam_height, f]]
        lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
        colors = [color for _ in range(len(lines))]

        line_set = o3d_module.geometry.LineSet()
        line_set.points = o3d_module.utility.Vector3dVector(points)
        line_set.lines = o3d_module.utility.Vector2iVector(lines)
        line_set.colors = o3d_module.utility.Vector3dVector(colors)
        line_set.transform(c2w)

        if show_axis:
            axis = o3d_module.geometry.TriangleMesh.create_coordinate_frame()
            axis.scale(min(cam_width, cam_height), np.array([0.0, 0.0, 0.0]))
            axis.transform(c2w)
            return [line_set, axis]
        return [line_set]

    def _draw_camera_matplotlib(self, ax, c2w, cam_width, cam_height, f, color, show_axis):
        points = self._camera_points(c2w, cam_width, cam_height, f)
        lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
        for start, end in lines:
            seg = points[[start, end]]
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, linewidth=1.2)

        if show_axis:
            origin = c2w[:3, 3]
            axis_len = min(cam_width, cam_height)
            axis_colors = ("r", "g", "b")
            for axis_id, axis_color in enumerate(axis_colors):
                direction = c2w[:3, axis_id] * axis_len
                ax.quiver(
                    origin[0],
                    origin[1],
                    origin[2],
                    direction[0],
                    direction[1],
                    direction[2],
                    color=axis_color,
                    linewidth=1.0,
                    arrow_length_ratio=0.25,
                )
        return points

    def _camera_size_from_intr(self, intr, scale):
        if intr is None:
            return 0.32 / 2 * scale, 0.24 / 2 * scale, 0.10 * scale

        intr_scale = 0.01 * scale
        return intr[0, 2] * 2 * intr_scale, intr[1, 2] * 2 * intr_scale, intr[0, 0] * intr_scale

    def _set_axes_equal(self, ax, points):
        points = np.asarray(points)
        if points.size == 0:
            return
        xyz_min = points.min(axis=0)
        xyz_max = points.max(axis=0)
        center = (xyz_min + xyz_max) * 0.5
        radius = np.max(xyz_max - xyz_min) * 0.5
        radius = max(radius, 1e-6)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)

    # c2w_rt:[N, 3, 4] 或者 [N, 4, 4]
    # 把相机可视化出来
    def draw_c2w_in_space(
        self,
        c2w_rt,
        intrs=None,
        scale=1.0,
        cam_color=(0, 1, 0),
        show_window=None,
        order=None,
        show_axis=True,
        draw_trajectory=False,
        title=None,
        save_path=None,
        elev=20,
        azim=-60,
    ):
        poses = self._prepare_poses(c2w_rt, order=order)
        intrs = self._to_numpy(intrs)

        if self.backend == "o3d":
            return self._draw_c2w_o3d(poses, intrs, scale, cam_color, show_window, show_axis)

        return self._draw_c2w_matplotlib(
            poses,
            intrs,
            scale,
            cam_color,
            show_window,
            show_axis,
            draw_trajectory,
            title,
            save_path,
            elev,
            azim,
        )

    def _draw_c2w_o3d(self, poses, intrs, scale, cam_color, show_window, show_axis):
        vis_window = self.setting_show_window() if show_window is None else show_window

        geometries = []
        for ii, c2w in enumerate(poses):
            intr = None if intrs is None else intrs[ii]
            cam_width, cam_height, f = self._camera_size_from_intr(intr, scale)
            geometries.extend(
                self._draw_camera_o3d(
                    c2w,
                    cam_width=cam_width,
                    cam_height=cam_height,
                    f=f,
                    color=cam_color,
                    show_axis=show_axis,
                )
            )

        for geometry in geometries:
            vis_window.add_geometry(geometry)
        return vis_window

    def _draw_c2w_matplotlib(
        self,
        poses,
        intrs,
        scale,
        cam_color,
        show_window,
        show_axis,
        draw_trajectory,
        title,
        save_path,
        elev,
        azim,
    ):
        if show_window is None:
            fig, ax = self.setting_show_window()
        elif isinstance(show_window, tuple):
            fig, ax = show_window
        else:
            ax = show_window
            fig = ax.figure

        all_points = []
        centers = []
        for ii, c2w in enumerate(poses):
            intr = None if intrs is None else intrs[ii]
            cam_width, cam_height, f = self._camera_size_from_intr(intr, scale)
            points = self._draw_camera_matplotlib(
                ax,
                c2w,
                cam_width=cam_width,
                cam_height=cam_height,
                f=f,
                color=cam_color,
                show_axis=show_axis,
            )
            all_points.extend(points)
            centers.append(c2w[:3, 3])

        centers = np.asarray(centers)
        if draw_trajectory and len(centers) > 1:
            ax.plot(
                centers[:, 0],
                centers[:, 1],
                centers[:, 2],
                color=cam_color,
                linewidth=1.0,
                alpha=0.7,
            )
            all_points.extend(centers)

        self._mpl_points.extend(all_points)
        self._set_axes_equal(ax, self._mpl_points)
        ax.view_init(elev=elev, azim=azim)
        if title:
            ax.set_title(title)
            ax.title.set_color("white" if np.mean(self.background_color) < 0.5 else "black")
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        return fig, ax

    # 显示所有绘制结果
    def show_window(self, vis_window=None):
        vis_window = self.vis_window if vis_window is None else vis_window
        if self.backend == "o3d":
            if vis_window is None:
                raise ValueError("No Open3D window to show.")
            vis_window.run()
            vis_window.destroy_window()
            return

        plt = self._require_matplotlib()
        plt.show()

    def save_window(self, save_path, vis_window=None):
        vis_window = self.vis_window if vis_window is None else vis_window
        if self.backend == "o3d":
            if vis_window is None:
                raise ValueError("No Open3D window to save.")
            vis_window.poll_events()
            vis_window.update_renderer()
            vis_window.capture_screen_image(str(save_path), do_render=True)
            return

        if isinstance(vis_window, tuple):
            fig = vis_window[0]
        else:
            fig = vis_window.figure
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())


def infer_scene_name(vggt_npy_path):
    return Path(vggt_npy_path).resolve().parent.name


def format_scene_name(scene_name):
    return scene_name[:1].upper() + scene_name[1:]


def make_pose_compare_save_path(save_path, scene_name):
    save_path = Path(save_path)
    scene_file_name = f"{format_scene_name(scene_name)}_Pose_Compare.png"
    if save_path.suffix:
        return save_path.parent / scene_file_name
    return save_path / scene_file_name


def find_blender_scene_dir(scene_name, blender_root=None):
    candidate_roots = []
    if blender_root is not None:
        candidate_roots.append(Path(blender_root).expanduser())
    candidate_roots.extend(
        [
            Path("/home/A_DataSets0/nerf_synthetic"),
            Path("/home/gaoyu/gaussian-splatting/data/nerf_synthetic"),
            Path("/home/gaoyu/GS_Pose_ori/dataset/nerf_synthetic"),
            Path("/home/gaoyu/Energy_GS/dataset/nerf_synthetic"),
        ]
    )

    tried = []
    for root in candidate_roots:
        scene_dir = root / scene_name
        tried.append(scene_dir)
        if (scene_dir / "transforms_train.json").is_file():
            return scene_dir

    tried_msg = "\n".join(str(path) for path in tried)
    raise FileNotFoundError(f"Cannot find Blender scene '{scene_name}'. Tried:\n{tried_msg}")


def infer_synthetic_zlim(scene_dir, splits=("train", "val", "test"), tol=1e-5):
    centers = []
    for split in splits:
        json_path = Path(scene_dir) / f"transforms_{split}.json"
        if not json_path.is_file():
            continue
        with open(json_path, "r") as f:
            json_file = json.load(f)

        for frame in json_file["frames"]:
            pose = np.asarray(frame["transform_matrix"], dtype=np.float64)
            centers.append(pose[:3, 3])

    if not centers:
        raise ValueError(f"No camera centers found in Blender transforms under: {scene_dir}")

    centers = np.asarray(centers)
    z_min = float(centers[:, 2].min())
    z_max = float(centers[:, 2].max())
    if z_min >= -tol and z_max > tol:
        return (0.0, 1.0), "hemisphere"
    return (-1.0, 1.0), "unit_sphere"


def adjust_zlim_to_visible_poses(zlim, *pose_sets, tol=1e-5):
    centers = []
    for poses in pose_sets:
        poses = np.asarray(poses)
        if poses.size == 0:
            continue
        centers.append(poses[:, :3, 3])

    if not centers:
        return zlim, False

    centers = np.concatenate(centers, axis=0)
    z_min = float(centers[:, 2].min())
    z_max = float(centers[:, 2].max())
    if z_min < zlim[0] - tol or z_max > zlim[1] + tol:
        return (-1.0, 1.0), True
    return zlim, False


def set_fixed_matplotlib_axes(ax, zlim):
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((2.0, 2.0, abs(zlim[1] - zlim[0])))


def blender_pose_transform(poses):
    # Blender JSON uses OpenGL camera axes; this project trains/visualizes c2w in OpenCV axes.
    pose_flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    return poses @ pose_flip


def load_blender_split_poses(scene_dir, split):
    json_path = Path(scene_dir) / f"transforms_{split}.json"
    with open(json_path, "r") as f:
        json_file = json.load(f)

    names = []
    poses = []
    for frame in json_file["frames"]:
        frame_name = Path(frame["file_path"]).name + ".png"
        pose = np.asarray(frame["transform_matrix"], dtype=np.float64)
        names.append(frame_name)
        poses.append(pose)

    poses = blender_pose_transform(np.stack(poses, axis=0))
    return names, poses


def transform_poses_pca_like_training(poses):
    # Keep this consistent with B_dataset/dataset_Blender.py::transform_poses_pca.
    poses = torch.as_tensor(poses, dtype=torch.float32)
    trans = poses[:, :3, 3]
    trans_mean = torch.mean(trans, dim=0)
    trans_centered = trans - trans_mean

    trans_centered_np = trans_centered.detach().cpu().numpy()
    eigval, eigvec = np.linalg.eig(trans_centered_np.T @ trans_centered_np)
    eigval = torch.from_numpy(eigval)
    eigvec = torch.from_numpy(eigvec)
    inds = torch.argsort(eigval.real, descending=True)
    rot = eigvec[:, inds].real.T.to(torch.float32)

    if torch.linalg.det(rot) < 0:
        rot = torch.diag(torch.tensor([1.0, 1.0, -1.0])) @ rot

    transform_mat = torch.cat([rot, rot @ -trans_mean[:, None]], dim=-1)
    transform_mat = torch.cat([transform_mat, torch.tensor([[0, 0, 0, 1.0]])], dim=0)
    poses_recentered = transform_mat @ poses

    if poses_recentered.mean(axis=0)[2, 1] < 0:
        axis_flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        poses_recentered = axis_flip @ poses_recentered
        transform_mat = axis_flip @ transform_mat

    scale_factor = 1.0 / torch.max(torch.abs(poses_recentered[:, :3, 3]))
    poses_recentered[:, :3, 3] *= scale_factor
    poses_recentered[:, 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(poses_recentered.shape[0], 1)
    transform_mat = torch.diag(torch.tensor([scale_factor] * 3 + [1.0])) @ transform_mat
    return poses_recentered.detach().cpu().numpy(), transform_mat.detach().cpu().numpy(), float(scale_factor)


def load_blender_train_poses(scene_dir, vggt_names=None):
    split_data = {}
    for split in ("train", "val", "test"):
        split_data[split] = load_blender_split_poses(scene_dir, split)

    # Training code applies PCA to train+val+test together, then slices train/val/test back out.
    all_poses = np.concatenate([split_data[split][1] for split in ("train", "val", "test")], axis=0)
    all_pca_poses, _, pose_scale = transform_poses_pca_like_training(all_poses)

    train_count = len(split_data["train"][0])
    train_names = split_data["train"][0]
    train_pca_poses = all_pca_poses[:train_count]

    frame_pose_map = dict(zip(train_names, train_pca_poses))
    if vggt_names is None:
        names = train_names
    else:
        names = [Path(name).name for name in vggt_names]

    missing = [name for name in names if name not in frame_pose_map]
    if missing:
        raise KeyError(f"{len(missing)} VGGT frames are missing in Blender JSON. First missing: {missing[0]}")

    poses = np.stack([frame_pose_map[name] for name in names], axis=0)
    return poses, pose_scale


def estimate_similarity_transform(source_points, target_points):
    source_points = np.asarray(source_points, dtype=np.float64)
    target_points = np.asarray(target_points, dtype=np.float64)
    assert source_points.shape == target_points.shape
    assert source_points.ndim == 2 and source_points.shape[1] == 3

    source_mean = source_points.mean(axis=0)
    target_mean = target_points.mean(axis=0)
    source_centered = source_points - source_mean
    target_centered = target_points - target_mean

    covariance = source_centered.T @ target_centered / source_points.shape[0]
    u, singular_values, vt = np.linalg.svd(covariance)
    sign_fix = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        sign_fix[-1, -1] = -1.0

    rotation = vt.T @ sign_fix @ u.T
    source_variance = np.mean(np.sum(source_centered ** 2, axis=1))
    scale = np.sum(singular_values * np.diag(sign_fix)) / source_variance
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def estimate_pose_similarity_transform(source_poses, reference_poses):
    source_poses = np.asarray(source_poses, dtype=np.float64)
    reference_poses = np.asarray(reference_poses, dtype=np.float64)

    relative_rotations = reference_poses[:, :3, :3] @ np.transpose(source_poses[:, :3, :3], (0, 2, 1))
    u, _, vt = np.linalg.svd(relative_rotations.mean(axis=0))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt

    source_points = source_poses[:, :3, 3]
    target_points = reference_poses[:, :3, 3]
    source_mean = source_points.mean(axis=0)
    target_mean = target_points.mean(axis=0)
    source_centered = source_points - source_mean
    target_centered = target_points - target_mean
    rotated_source_centered = (rotation @ source_centered.T).T

    scale = np.sum(target_centered * rotated_source_centered) / np.sum(source_centered ** 2)
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def rotation_errors_degrees(aligned_poses, reference_poses):
    rel_rotations = np.transpose(reference_poses[:, :3, :3], (0, 2, 1)) @ aligned_poses[:, :3, :3]
    traces = np.trace(rel_rotations, axis1=1, axis2=2)
    cos_angles = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angles))


def align_poses_to_reference(source_poses, reference_poses, method="poses"):
    source_poses = np.asarray(source_poses, dtype=np.float64)
    reference_poses = np.asarray(reference_poses, dtype=np.float64)
    if method == "centers":
        scale, rotation, translation = estimate_similarity_transform(
            source_poses[:, :3, 3],
            reference_poses[:, :3, 3],
        )
    elif method == "poses":
        scale, rotation, translation = estimate_pose_similarity_transform(source_poses, reference_poses)
    else:
        raise ValueError('method must be "poses" or "centers"')

    aligned_poses = source_poses.copy()
    aligned_poses[:, :3, :3] = rotation @ source_poses[:, :3, :3]
    aligned_poses[:, :3, 3] = scale * (rotation @ source_poses[:, :3, 3].T).T + translation

    center_error = aligned_poses[:, :3, 3] - reference_poses[:, :3, 3]
    center_rmse = float(np.sqrt(np.mean(np.sum(center_error ** 2, axis=1))))
    rotation_errors = rotation_errors_degrees(aligned_poses, reference_poses)
    return aligned_poses, dict(
        scale=float(scale),
        rotation=rotation,
        translation=translation,
        center_rmse=center_rmse,
        rotation_mean_error=float(rotation_errors.mean()),
        rotation_median_error=float(np.median(rotation_errors)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npy", default="B_dataset/vggt-synthetic/hotdog/train.npy")
    parser.add_argument("--blender-root", default=None)
    parser.add_argument("--backend", choices=["o3d", "open3d", "matplotlib", "mpl"], default="mpl")
    parser.add_argument("--align-method", choices=["poses", "centers"], default="poses")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument(
        "--save-path",
        default="results/debug_visualizations",
        help="Output directory or file path. The saved file is named <Scene>_Pose_Compare.png.",
    )
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--show-axis", action="store_true", help="Show small RGB coordinate axes at each camera center.")
    parser.add_argument(
        "--no-axis",
        action="store_true",
        help="Compatibility option. Overrides --show-axis and hides camera-center axes.",
    )
    parser.add_argument(
        "--keep-training-z-display",
        action="store_true",
        help="Do not invert the Matplotlib Z axis. The poses are always kept in training coordinates; this only changes display orientation.",
    )
    args = parser.parse_args()

    vis_tools = Visual_All_Data(backend=args.backend)

    npy_file = args.npy
    data = np.load(npy_file, allow_pickle=True).item()

    for key in data.keys():
        print(f"{key}: {data[key].shape if isinstance(data[key], np.ndarray) else type(data[key])}")

    scene_name = infer_scene_name(npy_file)
    blender_scene_dir = find_blender_scene_dir(scene_name, args.blender_root)
    display_zlim, display_distribution = infer_synthetic_zlim(blender_scene_dir)
    blender_poses, blender_pose_scale = load_blender_train_poses(blender_scene_dir, data.get("names"))
    vggt_poses_aligned, align_info = align_poses_to_reference(
        data["poses_all"],
        blender_poses,
        method=args.align_method,
    )
    display_zlim, zlim_adjusted = adjust_zlim_to_visible_poses(display_zlim, blender_poses, vggt_poses_aligned)
    show_axis = args.show_axis and not args.no_axis

    print(f"Blender scene: {blender_scene_dir}")
    print(f"Blender GT coordinate: PCA-normalized training coordinates")
    print(f"Synthetic camera distribution: {display_distribution}; display zlim={display_zlim}")
    if zlim_adjusted:
        print("Display: zlim expanded to keep PCA-normalized camera centers visible.")
    print(f"Blender PCA pose scale: {blender_pose_scale:.6f}")
    print(f"Alignment method: {args.align_method}")
    print(f"Aligned VGGT->Blender scale: {align_info['scale']:.6f}")
    print(f"Camera-center alignment RMSE: {align_info['center_rmse']:.6f}")
    print(f"Rotation mean/median error: {align_info['rotation_mean_error']:.3f}/{align_info['rotation_median_error']:.3f} deg")

    vis_window = vis_tools.draw_c2w_in_space(
        blender_poses,
        scale=args.scale,
        cam_color=([0.7, 0.2, 0.7]),
        show_axis=show_axis,
        title=f"{scene_name}: Blender GT poses + aligned VGGT poses",
    )
    vis_window = vis_tools.draw_c2w_in_space(
        vggt_poses_aligned,
        scale=args.scale,
        cam_color=([0.0, 0.6, 0.7]),
        show_axis=show_axis,
        show_window=vis_window,
    )

    if args.backend in ("matplotlib", "mpl"):
        fig, ax = vis_window
        ax.plot([], [], [], color=[0.7, 0.2, 0.7], label="Blender GT")
        ax.plot([], [], [], color=[0.0, 0.6, 0.7], label="VGGT aligned")
        ax.legend(loc="upper right")
        set_fixed_matplotlib_axes(ax, display_zlim)
        if not args.keep_training_z_display:
            ax.invert_zaxis()
            print("Display: Matplotlib Z axis inverted for upright hemisphere view; pose values remain in training coordinates.")
        if args.save_path:
            save_path = make_pose_compare_save_path(args.save_path, scene_name)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            vis_tools.save_window(save_path, vis_window=vis_window)
            print(f"Saved figure: {save_path}")

    if not args.no_show:
        vis_tools.show_window(vis_window=vis_window)

    print("data.keys(): ", data.keys())
