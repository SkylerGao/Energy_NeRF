import numpy as np
import torch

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
        ax.set_box_aspect((1, 1, 1))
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
