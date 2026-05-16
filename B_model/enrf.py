import torch
import logging
import os
import time
import lpips
import random
import math
import torchvision

import numpy as np
import torch.nn as nn
import torch.distributed as dist
import prettytable as pt
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torchvision.transforms.functional as torchvision_F

from torch_scatter import segment_coo, scatter_max
from torchvision import transforms
from pathlib import Path
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
from B_utils import Patch_Func
from B_utils import Visual_All_Data
from B_utils.vggt_pose import load_aligned_vggt_poses

from .mlp import Dens_MLP, RGB_MLP
from .hash import Dens_Grids, RGB_Grids, GridEncoder2D, Dens_Mask
from .render import Dense2Alpha_Custom_Flow
from .render import Alpha2Weight_Custom_Flow
from .external.pohsun_ssim import pytorch_ssim
from .camera_pose import LearnableCameraPose

# ENRF方法
class ENRF(nn.Module):
    def __init__(self, sys_param, log=True):
        super(ENRF, self).__init__()
        if log:
            logging.info('Creating ENRF Model...')
        #################### 参数始化 ######################
        self.sys_param = sys_param
        # 设备
        self.device = self.sys_param["device_type"]
        # 保存路径
        self.val_img_pth = self.sys_param["val_root"]
        # 测试渲染路径
        self.render_img_pth = self.sys_param["test_root"]
        # 权重保存路径
        self.weight_ckpt_pth = self.sys_param["weight_root"]
        # 数据的名称
        self.data_name = self.sys_param['data_name']
        self.run_name = self.data_name
        # 数据集的类型，不同类型数据集影响光线映射的方法
        self.data_type = self.sys_param['data_type']
        # 训练时候的像素数量(光线数量)
        self.batch = self.sys_param['batch']
        # 当前数据集定义的near和far
        self.data_near = float(self.sys_param["data_near"])
        self.data_far  = float(self.sys_param["data_far"])
        # 是否使用透明背景
        self.opaque_bg = self.sys_param["opaque_bg"]
        # rgb背景填充数据
        self.bg_rgbs = float(self.sys_param.get("bg_color", 1.0))
        # 图片的长宽
        self.image_h = self.sys_param['image_h']
        self.image_w = self.sys_param['image_w']
        # 理想归一化的光线距离,mipnerf360中的0-1的部分
        self.sdist_near = 0.0
        self.sdist_far = 1.0
        # 渲染时候的batch
        self.render_batch = self.sys_param['test_batch']
        # 采样点数量
        self.sample_numbs = self.sys_param["sample_numb"] 
        # 是否使用occupancy mask做空间裁剪
        self.use_mask = self.sys_param.get("use_mask", True)
        self.use_contraction = self.data_type == "Mipnerf360" and bool(self.sys_param.get("contract_mip360", False))
        self.use_rgb_hash = self.data_type == "Mipnerf360" and bool(self.sys_param.get("use_rgb_hash", False))
        self.rgb_hash_mode = str(self.sys_param.get("rgb_hash_mode", "add"))
        self.mip360_field_mode = str(self.sys_param.get("mip360_field_mode", "single"))
        self.use_dual_mip360_field = self.use_contraction and self.mip360_field_mode == "dual"
        self.contract_far = float(self.sys_param.get("contract_far", 4.0))
        self.contract_inner_ratio = float(self.sys_param.get("contract_inner_ratio", 0.5))
        self.contract_inner_ratio = min(max(self.contract_inner_ratio, 0.05), 0.95)
        self.run_tag = str(self.sys_param.get("run_tag", "")).strip()
        self.mip360_sampling = str(self.sys_param.get("mip360_sampling", "linear"))
        self.learnable_camera_pose = bool(self.sys_param.get("learnable_camera_pose", False))
        self.pose_lr_rot = float(self.sys_param.get("pose_lr_rot", self.sys_param.get("opt_lr_max", 1e-3)))
        self.pose_lr_trans = float(self.sys_param.get("pose_lr_trans", self.sys_param.get("opt_lr_max", 1e-3)))
        legacy_pose_noise = float(self.sys_param.get("pose_init_noise", 0.0))
        self.pose_rot_init_noise = float(self.sys_param.get("pose_rot_init_noise", legacy_pose_noise))
        self.pose_trans_init_noise = float(self.sys_param.get("pose_trans_init_noise", legacy_pose_noise))
        self.pose_vis_scale = float(self.sys_param.get("pose_vis_scale", 1.0))
        self.anchor_camera_numb = max(0, int(self.sys_param.get("anchor_camera_numb", 0)))
        self.pose_init_source = str(self.sys_param.get("pose_init_source", "gt_noise")).lower()
        self.mip360_proposal_samples = int(self.sys_param.get("mip360_proposal_samples",
                                                              max(64, self.sample_numbs // 3)))
        if self.run_tag:
            self.run_name = "{}_{}".format(self.data_name, self.run_tag)
        # Blender在PCA后会同步缩放near/far；按有效深度范围给采样步长。
        if self.data_type == "Blender":
            self.d_step_siz = (self.data_far - self.data_near) / self.sample_numbs
        elif self.use_contraction:
            self.contract_far = max(self.contract_far, self.data_near + 1e-4)
            self.d_step_siz = (self.contract_far - self.data_near) / self.sample_numbs
        else:
            self.d_step_siz = 2.0 / self.sample_numbs
        # 记录时间
        self.nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())

        if log:
            logging.info('Sample Step Size: {}'.format(self.d_step_siz))
            
        #################### 功能初始化 ###################### 
        # 例化zipnerf中的网格编码
        self.geo_hash = Dens_Grids(self.sys_param)
        self.rgb_hash = RGB_Grids(self.sys_param) if self.use_rgb_hash else None
        self.far_geo_hash = Dens_Grids(self.sys_param) if self.use_dual_mip360_field else None
        self.far_rgb_hash = RGB_Grids(self.sys_param) if (self.use_dual_mip360_field and self.use_rgb_hash) else None
        self.density_mlp  = Dens_MLP(self.sys_param)
        self.color_mlp    = RGB_MLP(self.sys_param)
        # 计算函数
        self.dense2alpha  = Dense2Alpha_Custom_Flow().apply
        self.alpha2weight = Alpha2Weight_Custom_Flow().apply
        # 占用网格蒙版
        self.mask_cache = Dens_Mask(self.sys_param) if self.use_mask else None
        self.camera_pose = None
        if self.learnable_camera_pose:
            train_c2w = self.sys_param.get("train_c2w", None)
            if train_c2w is None:
                raise ValueError("learnable_camera_pose=True requires train_c2w from dataset.")
            init_c2w = self.load_initial_camera_poses(train_c2w)
            rot_init_noise = self.pose_rot_init_noise
            trans_init_noise = self.pose_trans_init_noise
            if self.pose_init_source == "vggt" and not bool(self.sys_param.get("vggt_add_init_noise", False)):
                rot_init_noise = 0.0
                trans_init_noise = 0.0
            self.camera_pose = LearnableCameraPose(
                init_c2w,
                self.device,
                rot_init_noise=rot_init_noise,
                trans_init_noise=trans_init_noise,
                anchor_camera_ids=self.select_anchor_camera_ids(len(train_c2w)),
                reference_c2w=train_c2w)
            logging.info("Learnable camera pose enabled: {} train cameras, init source: {}".format(
                int(self.sys_param.get("train_camera_numb", len(train_c2w))),
                self.pose_init_source))
            if self.camera_pose.anchor_camera_ids.numel() > 0:
                logging.info("Anchor cameras fixed to GT pose: {}".format(
                    self.camera_pose.anchor_camera_ids.detach().cpu().tolist()))
        
        #################### 测试 ######################
        # Sparse sampling is generated per ray in sample_intervals().
        # Keeping a dense [near, far] tensor is catastrophic for mip360 because
        # far is intentionally huge and the unit-sphere intersection clips it.
        self.z_vals = None
        
    # batch: 训练数据
    # step_r: 当前训练轮数占总轮数的百分比，和BARF中的step_r一样，范围[0,1]
    def forward(self, batch, epoch, cur_step, should_show=False, set_batch=None):
        self.is_show = should_show
        # 不同情况batch不同, 渲染阶段的batch和训练不一样
        if set_batch is None:
            cur_batch = self.batch
        else:
            cur_batch = set_batch
        # 分解数据, 调整数据格式，符合后续的计算维度
        batch = batch.to(self.device)
        rays_d = batch[..., 0:3]
        rays_o = batch[..., 3:6]
        rays_o, rays_d = self.maybe_adjust_rays_with_camera_pose(batch, rays_o, rays_d)
        outputs = {}

        if self.use_contraction and self.mip360_sampling == "hierarchical":
            return self.forward_hierarchical(batch, rays_o, rays_d, epoch, cur_step, cur_batch)
        
        ############################ 采样阶段 ############################
        # 生成体密度空间采样信息
        # 采样点 xyz_pts:[X, 3]
        # 每个采样点所在光线的ID ray_id:[X]
        # 采样点在所在光线的局部ID step_id:[X]
        # 每个光线有多少 total_steps:[batch]
        xyz_pts, ray_id, step_id, total_steps, z_vals, delta_vals = self.sample_intervals(rays_o, rays_d, self.d_step_siz)
        hash_xyz_pts = self.contract_points(xyz_pts) if self.use_contraction else xyz_pts
        
        if self.use_mask and (epoch > 0) and (self.mask_cache is not None): 
            mask = self.mask_cache.query(hash_xyz_pts)
            if mask.sum() == 0:
                mask = mask | (step_id < 8)
            xyz_pts = xyz_pts[mask]
            hash_xyz_pts = hash_xyz_pts[mask]
            ray_id = ray_id[mask]
            step_id = step_id[mask]
            z_vals  = z_vals[mask]
            if delta_vals is not None:
                delta_vals = delta_vals[mask]

        dense_enc, rgb_enc = self.encode_points(xyz_pts, hash_xyz_pts)
        # [X, 1]
        # self.nvtx_push("density_mlp")
        final_density = self.density_mlp(dense_enc)
        # self.nvtx_pop()
        # self.nvtx_push("color_mlp")
        final_colors = self.color_mlp(rays_d[ray_id], rgb_enc)
        # self.nvtx_pop()
        # 体密度转alpha
        # self.nvtx_push("dense2alpha")
        if delta_vals is None:
            alpha = self.dense2alpha(final_density, self.d_step_siz)
        else:
            alpha = 1.0 - torch.exp(-final_density * delta_vals[:, None].to(final_density.dtype))
        # self.nvtx_pop()
        # alpha转weight
        # self.nvtx_push("alpha2weight")
        weight, alphainv_last = self.alpha2weight(alpha, ray_id, cur_batch)
        # self.nvtx_pop()
        # 最终rgb合成
        rgb_final = segment_coo(src=(weight * final_colors),
                                index = ray_id,
                                out = torch.zeros([cur_batch, 3], device=self.device),
                                reduce='sum')
        # 合成背景颜色
        rgb_final += alphainv_last * self.bg_rgbs
        
        # 如果能跳过空间中的采样点，就mask掉
        if self.use_mask and self.training and cur_step >= 0 and cur_step % 100 == 0 and self.mask_cache is not None:
            self.mask_cache.update(hash_xyz_pts.detach(), alpha.detach())
               
        dist_z_vals, dist_dt = self.distortion_loss_coords(z_vals, delta_vals)
        outputs["dist_weights"] = weight
        outputs["dist_ray_id"]  = ray_id
        outputs["dist_z_vals"]  = dist_z_vals
        outputs["dist_dt"]      = dist_dt
        outputs["dist_nrays"]   = cur_batch
        outputs["opacity"]      = 1.0 - alphainv_last
                     
        if self.batch_has_rgb(batch):
            outputs["gt_rgbs"] = batch[..., 9:12]
            
        outputs["pd_rgbs"] = rgb_final
        
        return outputs

    def forward_hierarchical(self, batch, rays_o, rays_d, epoch, cur_step, cur_batch):
        n_prop = min(max(16, int(self.mip360_proposal_samples)), max(16, self.sample_numbs - 16))
        n_fine = max(16, self.sample_numbs - n_prop)
        n_rays = rays_o.shape[0]
        dtype = rays_o.dtype
        device = self.device

        edges = torch.linspace(0.0, 1.0, n_prop + 1, device=device, dtype=dtype)
        u0 = edges[:-1].expand(n_rays, n_prop)
        u1 = edges[1:].expand(n_rays, n_prop)
        if self.training:
            u = u0 + torch.rand((n_rays, n_prop), device=device, dtype=dtype) * (u1 - u0)
        else:
            u = 0.5 * (u0 + u1)
        z_coarse = self.depth_from_unit_interval(u).clamp(max=self.contract_far - 1e-6)
        dt_coarse = (self.depth_from_unit_interval(u1) - self.depth_from_unit_interval(u0)).clamp_min(1e-6)

        coarse_ray_id = torch.repeat_interleave(torch.arange(n_rays, device=device), n_prop)
        coarse_xyz = rays_o[coarse_ray_id] + rays_d[coarse_ray_id] * z_coarse.reshape(-1, 1)
        coarse_hash_xyz = self.contract_points(coarse_xyz)
        coarse_dense_enc, coarse_rgb_enc = self.encode_points(coarse_xyz, coarse_hash_xyz)
        coarse_density = self.density_mlp(coarse_dense_enc)
        coarse_colors = self.color_mlp(rays_d[coarse_ray_id], coarse_rgb_enc)
        coarse_alpha = 1.0 - torch.exp(-coarse_density * dt_coarse.reshape(-1, 1).to(coarse_density.dtype))
        coarse_weight, coarse_alphainv_last = self.alpha2weight(coarse_alpha, coarse_ray_id, cur_batch)
        coarse_rgb = segment_coo(src=(coarse_weight * coarse_colors),
                                 index=coarse_ray_id,
                                 out=torch.zeros([cur_batch, 3], device=device),
                                 reduce='sum')
        coarse_rgb += coarse_alphainv_last * self.bg_rgbs

        with torch.no_grad():
            z_fine = self.sample_pdf(z_coarse, coarse_weight.reshape(n_rays, n_prop), n_fine, det=not self.training)

        z_vals, _ = torch.sort(torch.cat([z_coarse, z_fine], dim=-1), dim=-1)
        mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        near = torch.full((n_rays, 1), float(self.data_near), device=device, dtype=dtype)
        far = torch.full((n_rays, 1), float(self.contract_far), device=device, dtype=dtype)
        lower = torch.cat([near, mids], dim=-1)
        upper = torch.cat([mids, far], dim=-1)
        delta_vals = (upper - lower).clamp_min(1e-6)

        total_steps = torch.full((n_rays,), z_vals.shape[-1], device=device, dtype=torch.int64)
        ray_id = torch.repeat_interleave(torch.arange(n_rays, device=device), total_steps)
        step_id = torch.arange(ray_id.numel(), device=device, dtype=torch.int64) - torch.repeat_interleave(
                    torch.cat([torch.zeros(1, device=device, dtype=torch.int64),
                    total_steps.cumsum(0)[:-1]]), total_steps)
        z_flat = z_vals.reshape(-1)
        xyz_pts = rays_o[ray_id] + rays_d[ray_id] * z_flat[:, None]
        hash_xyz_pts = self.contract_points(xyz_pts)

        if self.use_mask and (epoch > 0) and (self.mask_cache is not None):
            mask = self.mask_cache.query(hash_xyz_pts)
            if mask.sum() == 0:
                mask = mask | (step_id < 8)
            xyz_pts = xyz_pts[mask]
            hash_xyz_pts = hash_xyz_pts[mask]
            ray_id = ray_id[mask]
            step_id = step_id[mask]
            z_flat = z_flat[mask]
            delta_vals = delta_vals.reshape(-1)[mask]
        else:
            delta_vals = delta_vals.reshape(-1)

        dense_enc, rgb_enc = self.encode_points(xyz_pts, hash_xyz_pts)
        final_density = self.density_mlp(dense_enc)
        final_colors = self.color_mlp(rays_d[ray_id], rgb_enc)
        alpha = 1.0 - torch.exp(-final_density * delta_vals[:, None].to(final_density.dtype))
        weight, alphainv_last = self.alpha2weight(alpha, ray_id, cur_batch)
        rgb_final = segment_coo(src=(weight * final_colors),
                                index=ray_id,
                                out=torch.zeros([cur_batch, 3], device=device),
                                reduce='sum')
        rgb_final += alphainv_last * self.bg_rgbs

        if self.use_mask and self.training and cur_step >= 0 and cur_step % 100 == 0 and self.mask_cache is not None:
            self.mask_cache.update(hash_xyz_pts.detach(), alpha.detach())

        dist_z_vals, dist_dt = self.distortion_loss_coords(z_flat, delta_vals)
        outputs = {
            "dist_weights": weight,
            "dist_ray_id": ray_id,
            "dist_z_vals": dist_z_vals,
            "dist_dt": dist_dt,
            "dist_nrays": cur_batch,
            "opacity": 1.0 - alphainv_last,
            "coarse_pd_rgbs": coarse_rgb,
            "pd_rgbs": rgb_final,
        }
        if self.batch_has_rgb(batch):
            outputs["gt_rgbs"] = batch[..., 9:12]
        return outputs

    def get_optimizer_param_groups(self, base_lr):
        if self.camera_pose is None:
            return [{"params": list(self.parameters()), "lr": base_lr, "name": "nerf"}]

        nerf_params = []
        pose_params = set(self.camera_pose.parameters())
        for param in self.parameters():
            if param not in pose_params:
                nerf_params.append(param)

        groups = [{"params": nerf_params, "lr": base_lr, "lr_scale": 1.0, "name": "nerf"}]
        groups.append({"params": [self.camera_pose.cam_rot_delta],
                       "lr": self.pose_lr_rot,
                       "lr_scale": self.pose_lr_rot / base_lr,
                       "name": "cam_rot_delta"})
        groups.append({"params": [self.camera_pose.cam_trans_delta],
                       "lr": self.pose_lr_trans,
                       "lr_scale": self.pose_lr_trans / base_lr,
                       "name": "cam_trans_delta"})
        return groups

    def batch_has_rgb(self, batch):
        if self.learnable_camera_pose:
            return batch.shape[-1] >= 16
        return batch.shape[-1] >= 12

    def select_anchor_camera_ids(self, train_camera_numb):
        anchor_numb = min(self.anchor_camera_numb, int(train_camera_numb))
        if anchor_numb <= 0:
            return torch.empty(0, dtype=torch.long)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(self.sys_param.get("seed", 0)) + 20260515)
        anchor_ids = torch.randperm(int(train_camera_numb), generator=generator)[:anchor_numb]
        return torch.sort(anchor_ids).values

    def load_initial_camera_poses(self, train_c2w):
        if self.pose_init_source in ("gt", "gt_noise", "noise"):
            return train_c2w
        if self.pose_init_source == "vggt":
            return load_aligned_vggt_poses(self.sys_param, train_c2w).to(torch.float32)
        raise ValueError("Unsupported pose_init_source: {}".format(self.pose_init_source))

    def maybe_adjust_rays_with_camera_pose(self, batch, rays_o, rays_d):
        if self.camera_pose is None or batch.shape[-1] < 16:
            return rays_o, rays_d
        cam_ids = batch[..., 12].long()
        valid = cam_ids >= 0
        if not torch.any(valid):
            return rays_o, rays_d

        rays_o_new = rays_o.clone()
        rays_d_new = rays_d.clone()
        adj_rays_d, adj_rays_o = self.camera_pose(cam_ids[valid], batch[..., 13:16][valid])
        rays_d_new[valid] = adj_rays_d
        rays_o_new[valid] = adj_rays_o
        return rays_o_new, rays_d_new

    @torch.no_grad()
    def camera_pose_errors(self):
        if self.camera_pose is None:
            return 0.0, 0.0

        gt_c2w = self.camera_pose.reference_c2w
        pd_c2w = self.camera_pose.adjusted_c2w()
        rel_rot = pd_c2w[:, :3, :3] @ gt_c2w[:, :3, :3].transpose(-1, -2)
        trace = rel_rot.diagonal(offset=0, dim1=-1, dim2=-2).sum(dim=-1)
        rot_cos = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
        rot_err_deg = torch.rad2deg(torch.acos(rot_cos)).mean()
        trans_err = torch.linalg.norm(pd_c2w[:, :3, 3] - gt_c2w[:, :3, 3], dim=-1).mean()
        return float(rot_err_deg.detach().cpu()), float(trans_err.detach().cpu())

    @torch.no_grad()
    def save_camera_pose_compare(self, epoch):
        if self.camera_pose is None:
            return None

        was_training = self.training
        self.eval()
        gt_c2w = self.camera_pose.reference_c2w.detach().cpu()
        pd_c2w = self.camera_pose.adjusted_c2w().detach().cpu()
        anchor_ids = self.camera_pose.anchor_camera_ids.detach().cpu()
        pose_ids = torch.arange(gt_c2w.shape[0], dtype=torch.long)
        if anchor_ids.numel() > 0:
            anchor_mask = torch.zeros(gt_c2w.shape[0], dtype=torch.bool)
            anchor_mask[anchor_ids] = True
            optim_ids = pose_ids[~anchor_mask]
        else:
            optim_ids = pose_ids

        save_dir = os.path.join(Path(self.val_img_pth),
                                Path(self.run_name + "_" + self.nowtime),
                                Path("camera_pose"))
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(Path(save_dir), Path("Epoch_{}_pose_compare.png".format(epoch)))

        vis_tools = Visual_All_Data(backend="matplotlib")
        title = "{} camera pose compare - epoch {}".format(self.run_name, epoch)
        if optim_ids.numel() > 0:
            vis_window = vis_tools.draw_c2w_in_space(
                gt_c2w[optim_ids],
                scale=self.pose_vis_scale,
                cam_color=(0.72, 0.16, 0.72),
                show_axis=False,
                title=title)
            fig, ax = vis_tools.draw_c2w_in_space(
                pd_c2w[optim_ids],
                scale=self.pose_vis_scale,
                cam_color=(0.0, 0.55, 0.70),
                show_window=vis_window,
                show_axis=False)
        else:
            vis_window = None
            fig = None
            ax = None
        if anchor_ids.numel() > 0:
            fig, ax = vis_tools.draw_c2w_in_space(
                gt_c2w[anchor_ids],
                scale=self.pose_vis_scale * 1.15,
                cam_color=(0.90, 0.05, 0.05),
                show_window=vis_window,
                show_axis=False,
                title=title if vis_window is None else None)

        legend_handles = []
        if optim_ids.numel() > 0:
            legend_handles.extend([
                Line2D([0], [0], color=(0.72, 0.16, 0.72), lw=2, label="GT pose"),
                Line2D([0], [0], color=(0.0, 0.55, 0.70), lw=2, label="Optimized pose"),
            ])
        if anchor_ids.numel() > 0:
            legend_handles.append(
                Line2D([0], [0], color=(0.90, 0.05, 0.05), lw=2, label="Anchor pose"))
        ax.legend(handles=legend_handles, loc="upper right")
        self.set_pose_compare_axes_from_gt(ax, gt_c2w)
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        if was_training:
            self.train()

        logging.info("保存相机位姿对比图:{}".format(save_path))
        return save_path

    def set_pose_compare_axes_from_gt(self, ax, gt_c2w):
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(-1.0, 1.0)
        ax.set_box_aspect((1, 1, 1))

    def encode_points(self, xyz_pts, hash_xyz_pts):
        if not self.use_dual_mip360_field:
            dense_enc = self.geo_hash(hash_xyz_pts)
            if self.rgb_hash is not None:
                rgb_hash_enc = self.rgb_hash(hash_xyz_pts)
                if self.rgb_hash_mode == "cat":
                    rgb_enc = torch.cat([dense_enc, rgb_hash_enc], dim=-1)
                elif self.rgb_hash_mode == "add" and rgb_hash_enc.shape[-1] == dense_enc.shape[-1]:
                    rgb_enc = dense_enc + rgb_hash_enc
                else:
                    rgb_enc = rgb_hash_enc
            else:
                rgb_enc = dense_enc
            return dense_enc, rgb_enc

        norm = torch.linalg.norm(xyz_pts, dim=-1)
        near_mask = norm <= 1.0
        dense_enc = xyz_pts.new_zeros((xyz_pts.shape[0], self.geo_hash.dime_ot))
        rgb_enc = xyz_pts.new_zeros((xyz_pts.shape[0], self.color_mlp.hash_out_dim))

        if near_mask.any():
            near_xyz = xyz_pts[near_mask].clamp(-1.0, 1.0)
            near_dense = self.geo_hash(near_xyz)
            dense_enc[near_mask] = near_dense
            if self.rgb_hash is not None:
                near_rgb = self.rgb_hash(near_xyz)
                if self.rgb_hash_mode == "cat":
                    rgb_enc[near_mask] = torch.cat([near_dense, near_rgb], dim=-1)
                elif self.rgb_hash_mode == "add" and near_rgb.shape[-1] == near_dense.shape[-1]:
                    rgb_enc[near_mask] = near_dense + near_rgb
                else:
                    rgb_enc[near_mask] = near_rgb
            else:
                rgb_enc[near_mask] = near_dense

        far_mask = ~near_mask
        if far_mask.any():
            far_xyz = self.contract_far_points(xyz_pts[far_mask])
            far_dense = self.far_geo_hash(far_xyz)
            dense_enc[far_mask] = far_dense
            if self.far_rgb_hash is not None:
                far_rgb = self.far_rgb_hash(far_xyz)
                if self.rgb_hash_mode == "cat":
                    rgb_enc[far_mask] = torch.cat([far_dense, far_rgb], dim=-1)
                elif self.rgb_hash_mode == "add" and far_rgb.shape[-1] == far_dense.shape[-1]:
                    rgb_enc[far_mask] = far_dense + far_rgb
                else:
                    rgb_enc[far_mask] = far_rgb
            else:
                rgb_enc[far_mask] = far_dense

        return dense_enc, rgb_enc

    def distortion_loss_coords(self, z_vals, delta_vals):
        if not self.use_contraction:
            return z_vals, delta_vals if delta_vals is not None else self.d_step_siz

        denom = max(self.contract_far - self.data_near, 1e-6)
        dist_z_vals = ((z_vals - self.data_near) / denom).clamp(0.0, 1.0)
        if delta_vals is None:
            dist_dt = self.d_step_siz / denom
        else:
            dist_dt = (delta_vals / denom).clamp_min(1e-6)
        return dist_z_vals, dist_dt

    def encode_density_points(self, xyz_pts, hash_xyz_pts):
        if not self.use_dual_mip360_field:
            return self.geo_hash(hash_xyz_pts)

        norm = torch.linalg.norm(xyz_pts, dim=-1)
        near_mask = norm <= 1.0
        dense_enc = xyz_pts.new_zeros((xyz_pts.shape[0], self.geo_hash.dime_ot))

        if near_mask.any():
            dense_enc[near_mask] = self.geo_hash(xyz_pts[near_mask].clamp(-1.0, 1.0))
        far_mask = ~near_mask
        if far_mask.any():
            dense_enc[far_mask] = self.far_geo_hash(self.contract_far_points(xyz_pts[far_mask]))

        return dense_enc

    def contract_points(self, xyz_pts):
        """Contract unbounded 360 coordinates into the hash grid domain.

        This keeps the renderer in an instant-ngp style: samples are still points
        on rays, but far-away samples are folded into a bounded outer shell
        instead of being clipped by the unit sphere.
        """
        if self.use_dual_mip360_field:
            return torch.where(torch.linalg.norm(xyz_pts, dim=-1, keepdim=True) <= 1.0,
                               xyz_pts.clamp(-1.0, 1.0),
                               self.contract_far_points(xyz_pts))

        norm = torch.linalg.norm(xyz_pts, dim=-1, keepdim=True).clamp_min(1e-6)
        direction = xyz_pts / norm
        inner = self.contract_inner_ratio
        outer_radius = inner + (1.0 - inner) * (1.0 - 1.0 / norm)
        return torch.where(norm <= 1.0, xyz_pts * inner, outer_radius * direction)

    def contract_far_points(self, xyz_pts):
        norm = torch.linalg.norm(xyz_pts, dim=-1, keepdim=True).clamp_min(1.0 + 1e-6)
        direction = xyz_pts / norm
        return (1.0 - 1.0 / norm) * direction

    # # rays_o 和 rays_d 必须要PCA之后获得，并且rays_d需要是单位向量
    # def sample_intervals(self, rays_o, rays_d, step_siz):
    #     # 1. 计算光线和单位圆的相交距离
    #     # x(t)=o+td 和 ∥x−c∥^2=R 联合求解，解二次方程
    #     a = (rays_d * rays_d).sum(dim=-1)
    #     b = 2.0 * (rays_o * rays_d).sum(dim=-1)
    #     c = (rays_o * rays_o).sum(dim=-1) - 1.0
    #     b2_4ac = b * b - 4 * a * c
    #     # 如果是False表示不相交
    #     hit = b2_4ac >= 0
    #     # 二次方程求根公式, 防止b2_4ac是负数
    #     sqrt_b2_4ac = torch.sqrt(torch.clamp(b2_4ac, min=0.0))
    #     # 经过相机中心的光线距离球面两端的距离
    #     t0 = (-b - sqrt_b2_4ac) / (2*a + 1e-8)
    #     t1 = (-b + sqrt_b2_4ac) / (2*a + 1e-8)
    #     # 长边距离，短边距离
    #     t_min = torch.minimum(t0, t1)
    #     t_max = torch.maximum(t0, t1)
    #     # 和单位圆比，拿到最终的光线长度计算数据
    #     near_t = torch.as_tensor(0., device=self.device)
    #     far_t  = torch.as_tensor(2.,  device=self.device)
    #     t_min = torch.maximum(t_min, near_t)
    #     t_max = torch.minimum(t_max, far_t)
    #     # 无效区间：不相交 或 t_max<=t_min
    #     valid = hit & (t_max > t_min)
        
    #     # 2. 对齐到 step_siz 长度开始采样：从 ceil(t_min/step)*step 开始作为采样起点
    #     # 这样保证每个采样点的起始距离都是从 step_siz 长度开始的
    #     step = torch.tensor(step_siz, device=self.device)
    #     t_start = torch.ceil(t_min / step) * step        # [N]
    #     # 如果 ceil 之后跑到了 t_max 右侧，则这条光线无采样
    #     valid = valid & (t_start <= t_max)
        
    #     # 3. 每条光线采样数：n = floor((t_max - t_start)/step) + 1
    #     total_steps = torch.zeros_like(t_min, dtype=torch.int64)
    #     total_steps[valid] = (torch.floor((t_max[valid] - t_start[valid]) / step).to(torch.int64) + 1)
    #     total_steps = total_steps.clamp(min=0)
        
    #     # 3. 生成采样点ID 和 生成step_id
    #     # ray_id 中的数据表示每个采样点属于哪条 ray
    #     ray_id = torch.repeat_interleave(torch.arange(rays_o.shape[0], device=self.device), total_steps)
    #     if ray_id.numel() == 0:
    #         xyz_samples = rays_o.new_zeros((0, 3), device=self.device)
    #         step_id = ray_id.new_zeros((0,), dtype=torch.int64, device=self.device)
    #         z_vals = rays_o.new_zeros((0,), device=self.device)
    #         return xyz_samples, ray_id, step_id, total_steps, z_vals

    #     step_id = torch.arange(ray_id.numel(), device=self.device, dtype=torch.int64) - torch.repeat_interleave(
    #                         torch.cat([torch.zeros(1, device=self.device, dtype=torch.int64),
    #                         total_steps.cumsum(0)[:-1]]), total_steps)
        
    #     # 5. 生成 z_vals：z = t_start[ray] + step_id * step
    #     z_vals = t_start[ray_id] + step_id.to(step.dtype) * step  # [X]
    #     # 添加 jitter
    #     if self.training:
    #         z_vals = z_vals + torch.rand_like(z_vals) * self.d_step_siz  # 只加 [0, dt)
    #     else:
    #         z_vals = z_vals + 0.5 * self.d_step_siz 
    
    #     xyz_samples = rays_o[ray_id] + rays_d[ray_id] * z_vals[:, None]
        
    #     return xyz_samples, ray_id, step_id, total_steps, z_vals
    
    # rays_o 和 rays_d 必须要PCA之后获得，并且rays_d需要是单位向量
    def sample_intervals(self, rays_o, rays_d, step_siz):
        if self.use_contraction:
            if self.mip360_sampling == "importance":
                return self.sample_importance_intervals(rays_o, rays_d)

            step = torch.as_tensor(step_siz, device=self.device)
            total_steps = torch.full((rays_o.shape[0],),
                                     int(self.sample_numbs),
                                     device=self.device,
                                     dtype=torch.int64)
            ray_id = torch.repeat_interleave(torch.arange(rays_o.shape[0], device=self.device), total_steps)
            if ray_id.numel() == 0:
                xyz_samples = rays_o.new_zeros((0, 3), device=self.device)
                step_id = ray_id.new_zeros((0,), dtype=torch.int64, device=self.device)
                z_vals = rays_o.new_zeros((0,), device=self.device)
                return xyz_samples, ray_id, step_id, total_steps, z_vals, None

            step_id = torch.arange(ray_id.numel(), device=self.device, dtype=torch.int64) - torch.repeat_interleave(
                            torch.cat([torch.zeros(1, device=self.device, dtype=torch.int64),
                            total_steps.cumsum(0)[:-1]]), total_steps)

            u0 = step_id.to(step.dtype) / float(self.sample_numbs)
            u1 = (step_id.to(step.dtype) + 1.0) / float(self.sample_numbs)
            if self.training:
                u = u0 + torch.rand_like(u0) * (u1 - u0)
            else:
                u = 0.5 * (u0 + u1)
            z_vals = self.depth_from_unit_interval(u)
            z0 = self.depth_from_unit_interval(u0)
            z1 = self.depth_from_unit_interval(u1)
            delta_vals = (z1 - z0).clamp_min(1e-6)
            z_vals = torch.minimum(z_vals, torch.as_tensor(self.contract_far, device=self.device) - 1e-6)
            xyz_samples = rays_o[ray_id] + rays_d[ray_id] * z_vals[:, None]

            return xyz_samples, ray_id, step_id, total_steps, z_vals, delta_vals

        # 1. 计算光线和单位圆的相交距离
        # x(t)=o+td 和 ∥x−c∥^2=R 联合求解，解二次方程
        a = (rays_d * rays_d).sum(dim=-1)
        b = 2.0 * (rays_o * rays_d).sum(dim=-1)
        c = (rays_o * rays_o).sum(dim=-1) - 1.0
        b2_4ac = b * b - 4 * a * c
        # 如果是False表示不相交
        hit = b2_4ac >= 0
        # 二次方程求根公式, 防止b2_4ac是负数
        sqrt_b2_4ac = torch.sqrt(torch.clamp(b2_4ac, min=0.0))
        # 经过相机中心的光线距离球面两端的距离
        t0 = (-b - sqrt_b2_4ac) / (2*a + 1e-8)
        t1 = (-b + sqrt_b2_4ac) / (2*a + 1e-8)
        # 长边距离，短边距离
        t_min = torch.minimum(t0, t1)
        t_max = torch.maximum(t0, t1)
        # 和单位圆比，拿到最终的光线长度计算数据
        near_t = torch.as_tensor(self.data_near, device=self.device)
        far_t  = torch.as_tensor(self.data_far,  device=self.device)
        t_min = torch.maximum(t_min, near_t)
        t_max = torch.minimum(t_max, far_t)
        # 无效区间：不相交 或 t_max<=t_min
        valid = hit & (t_max > t_min)
        
        # 2. 对齐到 step_siz 长度开始采样：从 ceil(t_min/step)*step 开始作为采样起点
        # 这样保证每个采样点的起始距离都是从 step_siz 长度开始的
        step = torch.tensor(step_siz, device=self.device)
        t_start = torch.ceil(t_min / step) * step        # [N]
        # 如果 ceil 之后跑到了 t_max 右侧，则这条光线无采样
        valid = valid & (t_start <= t_max)
        
        # 3. 每条光线采样数：n = floor((t_max - t_start)/step) + 1
        total_steps = torch.zeros_like(t_min, dtype=torch.int64)
        total_steps[valid] = (torch.floor((t_max[valid] - t_start[valid]) / step).to(torch.int64) + 1)
        total_steps = total_steps.clamp(min=0)
        
        # 3. 生成采样点ID 和 生成step_id
        # ray_id 中的数据表示每个采样点属于哪条 ray
        ray_id = torch.repeat_interleave(torch.arange(rays_o.shape[0], device=self.device), total_steps)
        if ray_id.numel() == 0:
            xyz_samples = rays_o.new_zeros((0, 3), device=self.device)
            step_id = ray_id.new_zeros((0,), dtype=torch.int64, device=self.device)
            z_vals = rays_o.new_zeros((0,), device=self.device)
            return xyz_samples, ray_id, step_id, total_steps, z_vals, None

        step_id = torch.arange(ray_id.numel(), device=self.device, dtype=torch.int64) - torch.repeat_interleave(
                            torch.cat([torch.zeros(1, device=self.device, dtype=torch.int64),
                            total_steps.cumsum(0)[:-1]]), total_steps)
        
        # 5. 生成 z_vals：z = t_start[ray] + step_id * step
        z_vals = t_start[ray_id] + step_id.to(step.dtype) * step  # [X]
        # 添加 jitter
        if self.training:
            z_vals = z_vals + torch.rand_like(z_vals) * self.d_step_siz  # 只加 [0, dt)
        else:
            z_vals = z_vals + 0.5 * self.d_step_siz 
        z_vals = torch.minimum(z_vals, t_max[ray_id] - 1e-6)
    
        xyz_samples = rays_o[ray_id] + rays_d[ray_id] * z_vals[:, None]
        
        return xyz_samples, ray_id, step_id, total_steps, z_vals, None

    def sample_importance_intervals(self, rays_o, rays_d):
        n_prop = min(max(16, int(self.mip360_proposal_samples)), max(16, self.sample_numbs - 16))
        n_fine = max(16, self.sample_numbs - n_prop)
        n_total = n_prop + n_fine
        n_rays = rays_o.shape[0]
        dtype = rays_o.dtype
        device = self.device

        prop_edges = torch.linspace(0.0, 1.0, n_prop + 1, device=device, dtype=dtype)
        u0 = prop_edges[:-1].expand(n_rays, n_prop)
        u1 = prop_edges[1:].expand(n_rays, n_prop)
        if self.training:
            u_prop = u0 + torch.rand((n_rays, n_prop), device=device, dtype=dtype) * (u1 - u0)
        else:
            u_prop = 0.5 * (u0 + u1)
        z_prop = self.depth_from_unit_interval(u_prop).clamp(max=self.contract_far - 1e-6)
        dz_prop = (self.depth_from_unit_interval(u1) - self.depth_from_unit_interval(u0)).clamp_min(1e-6)

        with torch.no_grad():
            xyz_prop = rays_o[:, None, :] + rays_d[:, None, :] * z_prop[..., None]
            xyz_flat = xyz_prop.reshape(-1, 3)
            hash_flat = self.contract_points(xyz_flat)
            dense_enc = self.encode_density_points(xyz_flat, hash_flat)
            sigma = self.density_mlp(dense_enc).reshape(n_rays, n_prop)
            alpha = 1.0 - torch.exp(-sigma * dz_prop)
            trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]),
                                             (1.0 - alpha + 1e-6).clamp_min(1e-6)], dim=-1),
                                  dim=-1)[:, :-1]
            weights = alpha * trans
            z_fine = self.sample_pdf(z_prop, weights, n_fine, det=not self.training)

        z_vals, _ = torch.sort(torch.cat([z_prop, z_fine], dim=-1), dim=-1)
        near = torch.full((n_rays, 1), float(self.data_near), device=device, dtype=dtype)
        far = torch.full((n_rays, 1), float(self.contract_far), device=device, dtype=dtype)
        mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        lower = torch.cat([near, mids], dim=-1)
        upper = torch.cat([mids, far], dim=-1)
        delta_vals = (upper - lower).clamp_min(1e-6)

        total_steps = torch.full((n_rays,), n_total, device=device, dtype=torch.int64)
        ray_id = torch.repeat_interleave(torch.arange(n_rays, device=device), total_steps)
        step_id = torch.arange(ray_id.numel(), device=device, dtype=torch.int64) - torch.repeat_interleave(
                    torch.cat([torch.zeros(1, device=device, dtype=torch.int64),
                    total_steps.cumsum(0)[:-1]]), total_steps)

        z_flat = z_vals.reshape(-1)
        xyz_samples = rays_o[ray_id] + rays_d[ray_id] * z_flat[:, None]
        return xyz_samples, ray_id, step_id, total_steps, z_flat, delta_vals.reshape(-1)

    def sample_pdf(self, z_vals, weights, n_samples, det=False):
        weights = weights.detach() + 1e-5
        pdf = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        cdf = torch.cumsum(pdf, dim=-1)
        cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)

        if det:
            u = torch.linspace(0.0, 1.0, n_samples, device=z_vals.device, dtype=z_vals.dtype)
            u = u.expand(z_vals.shape[0], n_samples)
        else:
            u = torch.rand((z_vals.shape[0], n_samples), device=z_vals.device, dtype=z_vals.dtype)
        u = u.contiguous()

        inds = torch.searchsorted(cdf, u, right=True)
        below = (inds - 1).clamp_min(0)
        above = inds.clamp_max(cdf.shape[-1] - 1)
        inds_g = torch.stack([below, above], dim=-1)
        matched_shape = (inds_g.shape[0], inds_g.shape[1], cdf.shape[-1])
        cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
        z_mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        z_near = torch.full_like(z_vals[:, :1], float(self.data_near))
        z_far = torch.full_like(z_vals[:, :1], float(self.contract_far))
        z_edges = torch.cat([z_near, z_mids, z_far], dim=-1)
        bins_g = torch.gather(z_edges.unsqueeze(1).expand(matched_shape), 2, inds_g)

        denom = (cdf_g[..., 1] - cdf_g[..., 0]).clamp_min(1e-5)
        t = (u - cdf_g[..., 0]) / denom
        return bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    def depth_from_unit_interval(self, u):
        near = torch.as_tensor(self.data_near, device=self.device, dtype=u.dtype)
        far = torch.as_tensor(self.contract_far, device=self.device, dtype=u.dtype)
        if self.mip360_sampling == "disparity":
            inv_near = 1.0 / near.clamp_min(1e-6)
            inv_far = 1.0 / far.clamp_min(1e-6)
            return 1.0 / (inv_near * (1.0 - u) + inv_far * u).clamp_min(1e-6)
        if self.mip360_sampling == "sqrt":
            return near + (far - near) * (u * u)
        return near + (far - near) * u
    
    
    @torch.no_grad()
    # inputs_data是个存了图片数据的列表
    def render_image(self, inputs_data, step_r, epoch, mode, idx=None, split_name=None, energy_tool=None):
        logging.info("渲染图片中...")
        was_training = self.training
        self.eval()

        all_date_numb = len(inputs_data)
        # 不指定渲染，就随机
        if idx is None:
            cur_idx = random.randint(0, all_date_numb-1)
        else:
            cur_idx = idx

        rgb_list = []
        gt_list = []

        # [640000, 12]
        cur_data = inputs_data[cur_idx]
        is_show = False

        for ii in range(0, cur_data.shape[0], self.render_batch):
            batch_data = cur_data[ii:ii+self.render_batch].to(self.device)
            # 分批次渲染的时候最后一批可能不满足整batch，需要临时调整
            cur_batch = batch_data.shape[0]
            # 计算渲染
            outputs = self.forward(batch_data, epoch, cur_step=-1, should_show=is_show, set_batch=cur_batch)
            # 预测的RGB数值
            pred_rgbs = outputs["pd_rgbs"]
            # 保存
            rgb_list += [pred_rgbs]
            
            # 真值RGB
            if "gt_rgbs" in outputs:
                gt_rgbs = outputs["gt_rgbs"]
                gt_list += [gt_rgbs]
        
        # [N, 3]
        rgb_list = torch.cat(rgb_list, dim=0)
        rgb_img = rgb_list.reshape(self.image_h, self.image_w, 3).cpu()
        rgb_img = rgb_img.permute(2, 0, 1).clamp(0.0, 1.0) # (3, H, W)
   
        # 训练使用val
        if mode == 0:
            img_path = os.path.join(Path(self.val_img_pth), Path(self.run_name + "_" + self.nowtime))
            pd_img_path = os.path.join(Path(img_path), Path("Epoch_"+ str(epoch) + "_" + str(cur_idx) + "_pd.png"))
        elif mode == 1:
            split_dir = split_name if split_name is not None else "test"
            img_path = os.path.join(Path(self.render_img_pth), Path(self.run_name + "_" + self.nowtime), Path(split_dir))
            pd_img_path = os.path.join(Path(img_path), Path("PD_images_"+ str(epoch) + "_" + str(cur_idx) + "_pd.png"))

        os.makedirs(img_path, exist_ok=True)
        if mode == 1:
            transforms.ToPILImage()(rgb_img).convert("RGB").save(pd_img_path)
            logging.info("保存渲染图片:{}".format("PD_images_"+ str(epoch) + "_" + str(cur_idx) + "_pd.png"))
        
        psnr_score, lpips_score, ssim_score = 0.0, 0.0, 0.0

        if "gt_rgbs" in outputs:
            gt_list = torch.cat(gt_list, dim=0)
            gt_rgb_img = gt_list.reshape(self.image_h, self.image_w, 3).cpu()
            gt_rgb_img = gt_rgb_img.permute(2, 0, 1) # (3, H, W)
            
            if mode == 0:
                gt_img_path = os.path.join(Path(img_path), Path("Epoch_"+ str(epoch) + "_" + str(cur_idx) + "_compare.png"))
            else:
                gt_img_path = os.path.join(Path(img_path), Path("GT_images_"+ str(epoch) + "_" + str(cur_idx) + "_gt.png"))
            
            os.makedirs(img_path, exist_ok=True)
            if mode == 0:
                if energy_tool is not None:
                    energy_rgb_img = energy_tool.control_image(gt_rgb_img, step_r)
                else:
                    energy_rgb_img = gt_rgb_img
                gt_save_img = torch.cat([gt_rgb_img, energy_rgb_img, rgb_img], dim=-1)
            else:
                gt_save_img = gt_rgb_img
            transforms.ToPILImage()(gt_save_img.clamp(0.0, 1.0)).convert("RGB").save(gt_img_path)
            logging.info("保存验证对比图:{}".format(gt_img_path))
            psnr_score = self.psnr_score(rgb_img, gt_rgb_img)
            if mode == 0 or self.sys_param.get("full_eval_metrics", False):
                lpips_score = self.lpips_score(rgb_img, gt_rgb_img)
                ssim_score = self.ssim_score(rgb_img, gt_rgb_img)

            logging.info("评估结果_PSNR:{}".format(psnr_score))
            logging.info("评估结果_LPIPS:{}".format(lpips_score))
            logging.info("评估结果_SSIM:{}".format(ssim_score))
        elif mode == 0:
            transforms.ToPILImage()(rgb_img).convert("RGB").save(pd_img_path)
            logging.info("保存渲染图片:{}".format("epoch_"+ str(epoch) + "_pd.png"))

        if was_training:
            self.train()

        return psnr_score, lpips_score, ssim_score

    def init_show_figure(self, show_info=True):
            self.all_fig = plt.figure(figsize=(4,4))
            plt.rcParams['font.family'] = 'serif'
            plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
            plt.rcParams['mathtext.default'] = 'regular'
            self.ax = Axes3D(self.all_fig, auto_add_to_figure=False)
            self.all_fig.add_axes(self.ax)
            self.ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
            self.ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
            self.ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
                
            if show_info:
                self.ax.set_xlabel("X Axis")
                self.ax.set_ylabel("Y Axis")
                self.ax.set_zlabel("Z Axis")
                # self.ax.set_xlim(-3.5, 3.5)
                # self.ax.set_ylim(-3.5, 3.5)
                # self.ax.set_zlim(-1.5, 3.5)
            else:
                self.ax.grid(False)
                self.ax.axis(False)

            plt.ion()
            plt.gca().set_box_aspect((1, 1, 1))

    # 保存模型
    def save_model(self, model, epoch):
        nowtime = time.strftime("%Y-%m-%d-%H-%M-%S.ckpt", time.localtime())
        save_path = os.path.join(Path(self.weight_ckpt_pth), Path(self.run_name), Path(nowtime))
        net  = "{}-EPOCH-{}-".format(self.run_name, epoch)
        self.model_name = net + nowtime
        self.file_path = os.path.join(Path(save_path), Path(self.model_name))

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if self.sys_param["distributed"]:
            if dist.get_rank() == 0:
                torch.save(model.state_dict(), self.file_path)
        else:
            torch.save(model.state_dict(), self.file_path)

        logging.info('\n保存模型:{}'.format(self.model_name))

    def psnr_score(self, image_pred, image_gt):
        value = torch.mean((image_pred-image_gt)**2)  
        return -10*torch.log10(value)

    def lpips_score(self, image_pred, image_gt):
        lpips_loss = lpips.LPIPS(net="alex")
        lpips_value = lpips_loss(image_pred*2-1, image_gt*2-1).item()
        return lpips_value
    
    def ssim_score(self, image_pred, image_gt):
        image_pred = image_pred.unsqueeze(0)
        image_gt = image_gt.unsqueeze(0)
        ssim = pytorch_ssim.ssim(image_pred, image_gt).item()
        return ssim

    # 绘制光线在空间中的分布情况
    # [batch, 1, 1, N, 6, 3]
    def show_rays_in_space(self, sample_pts, rays_o):
        self.init_show_figure()
        # rays_o设置为红色
        colors_sample = np.array([1.0, 0.0, 0.0])
        colors_rays_o = np.array([0.0, 0.0, 1.0])
        sample_pts = np.array(sample_pts.reshape(-1, 3).cpu().detach())
        rays_o_pts = np.array(rays_o.reshape(-1, 3).cpu().detach())
        self.ax.scatter(sample_pts[::1000,0], sample_pts[::1000,1], sample_pts[::1000,2], color=colors_sample, s=3)
        self.ax.scatter(rays_o_pts[::1000,0], rays_o_pts[::1000,1], rays_o_pts[::1000,2], color=colors_rays_o, s=10)        
        plt.show()
        plt.pause(0)

    # 绘制光线在空间中的分布情况
    # [batch, 1, 1, N, 6, 3]
    def draw_rays_in_space(self, sample_pts, rays_o):
        # rays_o设置为红色
        colors_sample = np.array([1.0, 0.0, 0.0])
        colors_rays_o = np.array([0.0, 0.0, 1.0])
        sample_pts = np.array(sample_pts.reshape(-1, 3).cpu().detach())
        rays_o_pts = np.array(rays_o.reshape(-1, 3).cpu().detach())
        self.ax.scatter(sample_pts[::50000,0], sample_pts[::50000,1], sample_pts[::50000,2], color=colors_sample, s=3)
        self.ax.scatter(rays_o_pts[::50000,0], rays_o_pts[::50000,1], rays_o_pts[::50000,2], color=colors_rays_o, s=10)        

    def nvtx_push(self, msg):
        torch.cuda.nvtx.range_push(msg)

    def nvtx_pop(self):
        torch.cuda.nvtx.range_pop()
    
# ENRF修改的基于iNGP的2D对齐版本，仅包含单应变换
class ENRF_2D(nn.Module):
    def __init__(self, sys_param, dataset):
        logging.info('Creating ENGS_2D Alignment Model...')
        super(ENRF_2D, self).__init__()

        #################### 参数始化 ######################
        self.sys_param = sys_param
        self.dataset = dataset
        # 设备
        self.device = self.sys_param["device_type"]
        # 数据的名称
        self.data_name = self.sys_param['data_name'].split(".")[0]
        # 获取当前的时间
        self.nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        # 保存路径
        self.save_root = self.sys_param["out_path"]
        # patch数量
        self.patch_numb = self.sys_param["patch_numb"]
        # patch的尺寸
        self.patch_h = self.sys_param['patch_h']
        self.patch_w = self.sys_param['patch_w']
        # 旋转和平移是否都添加
        self.add_rot = self.sys_param['add_rot']
        self.add_trans = self.sys_param['add_trans']
        # 是否使用BARF
        self.use_BARF = self.sys_param['use_BARF']
        # BARF的阈值
        self.start = self.sys_param['barf_start'] 
        self.end = self.sys_param['barf_end']
        # 是否固定第一个patch
        self.fix_first = self.sys_param["fix_first"]
        # 总步长
        self.total_step = self.sys_param['align_total_step']
        # 哈希编码的level
        self.num_level = self.sys_param["align_L_2D"][0]
        # 哈希表每一层特征宽度，INGP论文中的F
        self.level_dim = self.sys_param["align_F_2D"][0]        
        # 哈希编码
        self.image_hash = GridEncoder2D(self.sys_param)
        # 定义哈希之后的mlp
        self.rgb_mlp_net = self.create_mlp_RGB()
        # 评价函数
        self.lpips_loss = lpips.LPIPS(net="alex").to(self.device)
        # 注册变量，变量 self.warp_param
        self.register_warp_parameters()
        
    def forward(self, step):
        # 生成patch区域的全局索引坐标 [B, p_h*p_w, 2]
        init_grids = self.dataset.init_grids.to(self.device)
        # 如果是固定一个box
        if self.fix_first:
            self.param_rot.data[0, :] = 0.0
            self.param_tns.data[0, :] = 0.0
        # 合并成一个变量
        self.param_rigid = torch.cat([self.param_tns, self.param_rot], dim=-1)    
        # 对畸变进行校正，生成标准图像下的坐标分布
        warped_grids = Patch_Func.warp_grid_rigid(init_grids, self.param_rigid)
        # 当前的进度百分比
        step_r = step/self.total_step
        # xy_grid_warped: [B, p_h*p_w, 2]
        # pred_rgbs: [B, 3, p_h, p_w]
        pred_rgbs = self.iNGP_2D(warped_grids, self.patch_numb, self.patch_h, self.patch_w, step_r)

        return pred_rgbs

    def register_warp_parameters(self):
        if self.add_trans:
            self.register_parameter(name="param_tns", param=nn.Parameter(torch.zeros([self.patch_numb, 2], device=self.device), requires_grad=True))
        else:
            self.param_tns = torch.zeros([self.patch_numb, 2], device=self.device)
        
        if self.add_rot:
            self.register_parameter(name="param_rot", param=nn.Parameter(torch.zeros([self.patch_numb, 1], device=self.device), requires_grad=True))
        else:
            self.param_rot = torch.zeros([self.patch_numb, 1], device=self.device)
    
    # 生成可学习网络，3层的mlp
    def create_mlp_RGB(self):
        input_2D_dim = self.num_level*self.level_dim
        layer_define = [(input_2D_dim, 128), (128, 128), (128, 3)]
        mlp = torch.nn.ModuleList()
        # 循环定义
        for i,(in_c, out_c) in enumerate(layer_define):
            linear = torch.nn.Linear(in_c, out_c)
            mlp.append(linear)
        return mlp.to(self.device)
    
    # 创建2D的zipNeRF
    # inputs_xyz是-1~+1之间的数字
    def iNGP_2D(self, inputs_xyz, n, h, w, r):
        # 转换到0~1
        inputs = (inputs_xyz + 1)/2.0
        # 将尺寸展平
        inputs = inputs.reshape(-1, 2)
        # 输入哈希编码
        # enc_features: [312500, 20]
        feat = self.image_hash(inputs)
        # 生成BARF的mask
        if self.use_BARF:
            mask = self.generate_BARF_mask(r)
            feat = feat*mask
        # mlp
        for layer in self.rgb_mlp_net:
            feat = layer(feat)
            feat = F.leaky_relu(feat)
        # [patch_numb, self.h*self.w, 3]
        rgb_warped = torch.sigmoid(feat)
        # [patch_numb, self.p_h, self.p_w, 3]
        rgb_warped_patch = rgb_warped.reshape(n, h, w, 3)
        # [patch_numb, 3, self.p_h, self.p_w]
        rgb_warped_map = rgb_warped_patch.permute(0, 3, 1, 2)

        return rgb_warped_map

    # 生成面向特征的mask
    def generate_BARF_mask(self, step_r):
        alpha = (step_r - self.start) / (self.end - self.start)*self.num_level
        k = torch.arange(self.num_level, dtype=torch.float32, device=self.device)
        # mask:[self.num_level]
        mask = (1-(alpha-k).clamp_(min=0,max=1).mul_(math.pi).cos_())/2
        # mask = torch.flip(mask, dims=[0])
        mask = torch.repeat_interleave(mask, self.level_dim, 0)
        return mask

    @torch.no_grad()
    def pred_full_image(self):
         # 生成patch区域的全局索引坐标 [1, h*w, 2]
        init_full_grids = self.dataset.init_full_grids.to(self.device)
        # xy_grid_warped: [1, p_h*p_w, 2]
        # pred_rgbs: [1, 3, p_h, p_w]
        pd_imgs = self.iNGP_2D(init_full_grids, 1, self.dataset.img_h, self.dataset.img_w, 1.0)[0]

        return pd_imgs       
    
    @torch.no_grad()
    def generate_results_for_save(self, cur_step, gt_patches, pd_patches):
        # 合并成一个变量
        self.param_rigid = torch.cat([self.param_tns, self.param_rot], dim=-1)  
        cur_corners = Patch_Func.warp_grid_rigid(self.dataset.init_corners.to(self.device), self.param_rigid).detach()
        # 真值框 [3, H, W]
        boxes_gt = self.dataset.visualize_patches(self.dataset.gt_corners).cpu()
        # 优化框 [3, H, W]
        boxes_pd = self.dataset.visualize_patches(cur_corners).cpu()
        # 完整的整张图像 [3, H, W]
        pd_entire_img = self.pred_full_image().cpu()
        # 合并图像 [3, 3*H, W]
        frame_cat = torch.cat([boxes_gt, boxes_pd, pd_entire_img], dim=1)
        img_list = []
        # 处理patches的预测信息
        for i in range(self.patch_numb):
            # 添加颜色
            gt_patch = self.dataset.add_border_to_patch(gt_patches[i],
                                                        border_color=self.dataset.box_colors[i])
            pd_patch = self.dataset.add_border_to_patch(pd_patches[i],
                                                        border_color=self.dataset.box_colors[i])                
            img_list += [torch.cat([gt_patch.detach().cpu(), pd_patch.detach().cpu()], dim=-1)]
        # 对齐尺寸
        patches_cat = torch.cat(img_list, dim=-2)
        target_size_h = int(frame_cat.shape[1])
        target_size_w = int((target_size_h / patches_cat.shape[1]) * patches_cat.shape[2])
        patches_cat = torchvision_F.resize(patches_cat, [target_size_h, target_size_w], 
                                            interpolation=torchvision_F.InterpolationMode.BILINEAR)
        # 合并图像和patches
        final_cat = torch.cat([frame_cat, patches_cat], dim=-1)
        # 保存
        save_path = os.path.join(Path(self.save_root), Path(self.data_name), Path(self.nowtime))
        os.makedirs(save_path, exist_ok=True)
        save_path = os.path.join(Path(save_path), Path("results_{}.png".format(cur_step)))
        torchvision.utils.save_image(final_cat, save_path)
        
    
    # 显示估计的参数, blank是个占位符
    def show_estimate_param(self, step, pd_img):  
        # 表格性能记录
        table = pt.PrettyTable(['STEP',"Patch",'LOSS_X','LOSS_Y','LOSS_R','LOSS_Pose','PSNR','SSIM','LPIPS'])
        p1, p2, p3  = torch.abs(self.dataset.init_noise.to(self.device) - self.param_rigid.detach()).chunk(3, dim=-1)

        for ii in range(p1.shape[0]):
            psnr_score = self.psnr_score(pd_img[ii], self.dataset.gt_patches[ii].to(self.device))
            ssim_score = self.ssim_score(pd_img[ii], self.dataset.gt_patches[ii].to(self.device))
            lpips_score = self.lpips_score(pd_img[ii], self.dataset.gt_patches[ii].to(self.device))
            cur_p1 = p1[ii]
            cur_p2 = p2[ii]
            cur_p3 = p3[ii]
            
            table.add_row([int(step), int(ii), 
                           round(float(cur_p1), 4),\
                           round(float(cur_p2), 4),\
                           round(float(cur_p3), 4),\
                           round(float(cur_p1+cur_p2+cur_p3), 4),\
                           round(float(psnr_score), 4),\
                           round(float(ssim_score), 4),\
                           round(float(lpips_score), 4)])

        print("\n", table)

    
    @torch.no_grad()
    def lpips_score(self, image_pred, image_gt):
        lpips_value = self.lpips_loss(image_pred*2-1, image_gt*2-1)
        lpips_mean = lpips_value.mean()
        return lpips_mean

    @torch.no_grad()
    def psnr_score(self, image_pred, image_gt, valid_mask=None, reduction='mean'):
        def mse(image_pred, image_gt, valid_mask=None, reduction='mean'):
            value = (image_pred-image_gt)**2
            if valid_mask is not None:
                value = value[valid_mask]
            if reduction == 'mean':
                return torch.mean(value)
            return value
        return -10*torch.log10(mse(image_pred, image_gt, valid_mask, reduction))

    @torch.no_grad()
    def ssim_score(self, image_pred, image_gt):
        if image_pred.dim() != 4:
            image_pred = image_pred.unsqueeze(0)
        if image_gt.dim() != 4:
            image_gt = image_gt.unsqueeze(0)

        ssim = pytorch_ssim.ssim(image_pred, image_gt).item()

        return ssim


    
