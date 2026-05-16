import torch
import math
import logging
import os

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import transforms as T
from torch.utils.data import DataLoader, DistributedSampler
from mpl_toolkits.mplot3d import Axes3D

from .dataset_Blender import Blender
from .dataset_Mip360 import Mipnerf360
from .dataset_Alignment import Patch_Rigid

class Data_set(torch.utils.data.Dataset):
    def __init__(self, system_param):
        self.system_param = system_param
        self.mode = self.system_param["mode"]
        self.data_type = self.system_param["data_type"]
        self.data_root = self.system_param["data_root"]
        self.data_name = self.system_param["data_name"]
        self.batch = self.system_param['batch']
        self.device = self.system_param['device_type']
        self.val_img_pth = self.system_param["val_root"]
        self.learnable_camera_pose = bool(self.system_param.get("learnable_camera_pose", False))
        self.use_energy_supervision = (
            self.data_type == "Blender" and
            bool(self.system_param.get("use_energy_supervision", False)))
        self.energy_image_idx_col = None
        self.energy_pixel_idx_col = None
        self.transform = T.ToTensor()

        # Blender数据集
        if self.data_type == 'Blender':
            self.data_near = self.system_param["blender_near"]
            self.data_far  = self.system_param["blender_far"]
            # 使用透明背景
            self.opaque_bg = False
            self.cur_dataset = Blender(self.data_root,
                                        self.data_name,
                                        self.data_near,
                                        self.data_far,
                                        mode=self.mode)
            self.data_near = self.cur_dataset.near
            self.data_far = self.cur_dataset.far
                          
        # MipNeRF360数据集
        elif self.data_type == 'Mipnerf360':
            self.data_near = self.system_param["mipnerf360_near"]
            self.data_far = self.system_param["mipnerf360_far"]
            self.scale_factor = self.system_param["scale_factor"]
            # 测试时候生成的渲染图片数量
            self.numb_test_frames = self.system_param["test_frames"]
            self.holdout_every = self.system_param.get("holdout_every", 8)
            # 使用不透明背景
            self.opaque_bg = True  
            self.cur_dataset = Mipnerf360(self.data_root,
                                        self.data_name,
                                        self.data_near,
                                        self.data_far,
                                        self.numb_test_frames,
                                        self.scale_factor,
                                        self.holdout_every)

        # 2D对齐数据集
        elif self.data_type == 'Alignment':
            self.cur_dataset = Patch_Rigid(self.system_param)
            # 初始噪声
            self.init_noise = self.cur_dataset.noise
            # 初始网格点
            self.init_grids = self.cur_dataset.init_grids_norm
            # 全局网格点
            self.init_full_grids = self.cur_dataset.full_std_grids_norm
            # 初始框的四个角点
            self.init_corners = self.cur_dataset.init_corners_norm
            # 真值框的四个角点
            self.gt_corners = self.cur_dataset.warp_corners_norm
            # 真值RGB
            self.gt_patches = self.cur_dataset.gt_patches
            # 边框颜色
            self.box_colors = self.cur_dataset.box_colors
            # 图像的长和宽
            self.img_w, self.img_h = self.cur_dataset.img_w, self.cur_dataset.img_h
            # 可视化函数
            self.visualize_patches = self.cur_dataset.visualize_patches
            # patch的边界描边函数
            self.add_border_to_patch = self.cur_dataset.add_border_to_patch
                        
        else:
            logging.info("Unsupport DataSets !")
            exit()

        # 测试模式
        if self.mode == 1:
            self.img_h = self.cur_dataset.img_h
            self.img_w = self.cur_dataset.img_w
    
        # 2D对齐模式不读取数据
        if self.mode != 2:
            # 处理信息变成迭代输出
            self.sample_train, self.sample_val, self.sample_test = self.process_data_for_sample(self.cur_dataset)
            # 生成 self.iter_train, self.iter_val, self.iter_test 三个变量
            self.process_sample_for_iter()
            self.update_system_param = self.update_param(system_param) 
        

    def __len__(self):
        if self.mode == 0:
            return len(self.iter_train)
        elif self.mode == 1:
            if isinstance(self.iter_test, dict):
                return sum(len(cur_iter) for cur_iter in self.iter_test.values())
            return len(self.iter_test)
        else:
            logging.info("Unsupport Mode !")
            exit()

    def __getitem__(self, idx):
        if self.mode == 0:           
            return self.iter_train[idx]
        elif self.mode == 1:
            if isinstance(self.iter_test, dict):
                for cur_iter in self.iter_test.values():
                    if idx < len(cur_iter):
                        return cur_iter[idx]
                    idx -= len(cur_iter)
            return self.iter_test[idx]      
        else:
            logging.info("Unsupport Mode !")
            exit()

    def update_param(self, system_param):
        system_param["data_near"] = self.data_near
        system_param["data_far"]  = self.data_far
        system_param["image_h"] = self.cur_dataset.img_h
        system_param["image_w"]  = self.cur_dataset.img_w
        full_epoch_step = math.floor(len(self.iter_train) / self.batch)
        steps_per_epoch = int(system_param.get("steps_per_epoch", 0) or 0)
        system_param["each_epoch_step"] = steps_per_epoch if steps_per_epoch > 0 else full_epoch_step
        system_param["opaque_bg"] = self.opaque_bg
        system_param["learnable_camera_pose"] = self.learnable_camera_pose
        system_param["energy_image_idx_col"] = self.energy_image_idx_col
        system_param["energy_pixel_idx_col"] = self.energy_pixel_idx_col
        if self.learnable_camera_pose:
            system_param["train_c2w"] = self.cur_dataset.dict_train["c2w"].to(torch.float32)
            system_param["train_camera_numb"] = int(self.cur_dataset.dict_train["numb"])
            if "names" in self.cur_dataset.dict_train:
                system_param["train_image_names"] = self.cur_dataset.dict_train["names"]
        
        return system_param

    # 不进行位姿回归方法的迭代项目
    def process_data_for_sample(self, dataset):
        def pkg_samples(rays_d, rays_o, radii, img_plane, rgbs=None, cam_pts=None, train_split=False):
            parts = [rays_d, rays_o, radii, img_plane]
            if rgbs is not None:
                parts.append(rgbs)
            if self.learnable_camera_pose:
                img_numb, rays_per_image = rays_d.shape[:2]
                if train_split:
                    cam_ids = torch.arange(img_numb, dtype=torch.float32).view(-1, 1, 1).expand(-1, rays_per_image, 1)
                else:
                    cam_ids = torch.full((img_numb, rays_per_image, 1), -1.0, dtype=torch.float32)
                parts.extend([cam_ids, cam_pts])
            if self.use_energy_supervision and rgbs is not None:
                img_numb, rays_per_image = rays_d.shape[:2]
                if train_split:
                    image_ids = torch.arange(img_numb, dtype=torch.float32).view(-1, 1, 1).expand(-1, rays_per_image, 1)
                else:
                    image_ids = torch.full((img_numb, rays_per_image, 1), -1.0, dtype=torch.float32)
                pixel_ids = torch.arange(rays_per_image, dtype=torch.float32).view(1, -1, 1).expand(img_numb, -1, 1)
                energy_col_start = sum(part.shape[-1] for part in parts)
                parts.extend([image_ids, pixel_ids])
                if train_split:
                    self.energy_image_idx_col = energy_col_start
                    self.energy_pixel_idx_col = energy_col_start + 1
            return torch.cat([part.to(torch.float32) for part in parts], dim=-1)

        # rays_d/rays_o/radii/img_plane/rgbs: [N, H*W, C]
        sample_all_train = pkg_samples(dataset.rays_d_train,
                                       dataset.rays_o_train,
                                       dataset.radii_train,
                                       dataset.img_plane_train,
                                       dataset.rgbs_train,
                                       dataset.cam_pts_train,
                                       train_split=True)
        
        sample_all_val = pkg_samples(dataset.rays_d_val,
                                     dataset.rays_o_val,
                                     dataset.radii_val,
                                     dataset.img_plane_val,
                                     dataset.rgbs_val,
                                     dataset.cam_pts_val,
                                     train_split=False)

        if self.mode == 0:
            sample_all_test = None
        elif self.data_type == "Mipnerf360" and hasattr(dataset, "rays_d_test_path"):
            sample_all_test = {
                "holdout": pkg_samples(dataset.rays_d_test,
                                       dataset.rays_o_test,
                                       dataset.radii_test,
                                       dataset.img_plane_test,
                                       dataset.rgbs_test,
                                       dataset.cam_pts_test,
                                       train_split=False),
                "orbit": pkg_samples(dataset.rays_d_test_path,
                                     dataset.rays_o_test_path,
                                     dataset.radii_test_path,
                                     dataset.img_plane_test_path,
                                     None,
                                     dataset.cam_pts_test_path,
                                     train_split=False),
            }
        elif dataset.rgbs_test is None:
            sample_all_test = pkg_samples(dataset.rays_d_test,
                                          dataset.rays_o_test,
                                          dataset.radii_test,
                                          dataset.img_plane_test,
                                          None,
                                          dataset.cam_pts_test,
                                          train_split=False)
        else:
            sample_all_test = pkg_samples(dataset.rays_d_test,
                                          dataset.rays_o_test,
                                          dataset.radii_test,
                                          dataset.img_plane_test,
                                          dataset.rgbs_test,
                                          dataset.cam_pts_test,
                                          train_split=False)

        return sample_all_train, sample_all_val, sample_all_test

    # 采样光线，用来进行后续的训练
    def process_sample_for_iter(self):
        # rays_per_image = self.sample_train.shape[1]
        # sample_idx = torch.randperm(rays_per_image)[:self.batch]
        # # 取光线合并成训练需要的数据, [数量X分辨率,12]
        # self.iter_train = self.sample_train[:, sample_idx, :].reshape(-1, 12)
        self.iter_train = self.sample_train.reshape(-1, self.sample_train.shape[-1])
        self.iter_val = self.sample_val
        self.iter_test = self.sample_test
        
    # 绘制所有位姿信息
    def show_all_pose(self, pose_mat, intr_mat):
        # 初始化绘图
        self.init_show_figure(show_info=True)
        # 绘图
        self.show_RT_est_results(pose_mat, intr_mat, show_info=True)
        
        exit()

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

    def show_RT_est_results(self, pose, intr, show_info=True):
        # 判断一下路径是否存在
        save_path = os.path.join(Path(self.val_img_pth), Path(self.data_name), Path("cam_pose"))
        os.makedirs(save_path, exist_ok=True)
        plt.cla()
        # color_gt = (0.7,0.2,0.7)
        color_pd = (0,0.6,0.7)
        self.ax.set_zlim(-0.5, 0.5)
        # [84, 3, 4]
        clip_pose = pose[:, :3, :]
        self.draw_camera_shape(clip_pose, intr, color_pd, cam_size=0.05)
        file_path = os.path.join(Path(save_path), Path("pose.png"))
        plt.savefig(file_path)

    def draw_camera_shape(self, extr_mat, intr_mat, color, cam_size=0.25):
        # extr_mat: [84, 3, 4]
        # intr_mat: [84, 3, 3]
        cam_line = cam_size
        focal = intr_mat[:,0,0]*cam_line/self.cur_dataset.img_w
        cam_pts_1 = torch.stack([-torch.ones_like(focal)*cam_line/2,
                                 -torch.ones_like(focal)*cam_line/2,
                                 -focal], -1)[:,None,:].to(extr_mat.device)
        cam_pts_2 = torch.stack([-torch.ones_like(focal)*cam_line/2,
                                  torch.ones_like(focal)*cam_line/2,
                                 -focal], -1)[:,None,:].to(extr_mat.device)
        cam_pts_3 = torch.stack([ torch.ones_like(focal)*cam_line/2,
                                  torch.ones_like(focal)*cam_line/2,
                                  -focal], -1)[:,None,:].to(extr_mat.device)
        cam_pts_4 = torch.stack([ torch.ones_like(focal)*cam_line/2,
                                 -torch.ones_like(focal)*cam_line/2,
                                 -focal], -1)[:,None,:].to(extr_mat.device)
        cam_pts_1 = cam_pts_1 @ extr_mat[:, :3, :3].transpose(-2,-1) + extr_mat[:, :3, 3][:,None,:]
        cam_pts_2 = cam_pts_2 @ extr_mat[:, :3, :3].transpose(-2,-1) + extr_mat[:, :3, 3][:,None,:]
        cam_pts_3 = cam_pts_3 @ extr_mat[:, :3, :3].transpose(-2,-1) + extr_mat[:, :3, 3][:,None,:]
        cam_pts_4 = cam_pts_4 @ extr_mat[:, :3, :3].transpose(-2,-1) + extr_mat[:, :3, 3][:,None,:]
        cam_pts = torch.cat([cam_pts_1, cam_pts_2, cam_pts_3, cam_pts_4, cam_pts_1], dim=-2)
        for i in range(4):
            # [84, 2, 3]
            cur_line_pts = torch.stack([cam_pts[:,i,:], cam_pts[:,i+1,:]], dim=-2).to('cpu')
            for each_cam in cur_line_pts:
                self.ax.plot(each_cam[:,0],each_cam[:,1],each_cam[:,2],color=color,linewidth=0.5)
        extr_T = extr_mat[:, :3, 3]
        for i in range(4):
            # [84, 2, 3]
            cur_line_pts = torch.stack([extr_T, cam_pts[:,i,:]], dim=-2).to('cpu')
            for each_cam in cur_line_pts:
                self.ax.plot(each_cam[:,0],each_cam[:,1],each_cam[:,2],color=color,linewidth=0.5)
        extr_T = extr_T.to('cpu')

        self.ax.scatter(extr_T[:,0],extr_T[:,1],extr_T[:,2],color=color,s=5)

class Data_loader():
    def __init__(self, dataset, sys_param):
        self.dataset = dataset
        self.sys_param = sys_param
        self.batch = self.sys_param['batch']
        self.data_type = self.sys_param['data_type']
        self.steps_per_epoch = int(self.sys_param.get("steps_per_epoch", 0) or 0)
        self.num_workers = int(self.sys_param.get("num_workers", 4))
        
        if self.steps_per_epoch > 0:
            self.sampler = torch.utils.data.RandomSampler(
                dataset,
                replacement=True,
                num_samples=self.steps_per_epoch * self.batch)
            self.sampler_no_shuffle = torch.utils.data.SequentialSampler(dataset)
        elif sys_param['distributed']:
            self.sampler = DistributedSampler(dataset, shuffle=True)
            self.sampler_no_shuffle = DistributedSampler(dataset, shuffle=False)
        else:
            self.sampler = torch.utils.data.RandomSampler(dataset)
            self.sampler_no_shuffle = torch.utils.data.SequentialSampler(dataset)
        
        if self.data_type== 'MCnerf2' or self.data_type== 'Distortion360':
            self.dataloader = self.pkg_dataloader()
        else:
            self.dataloader = self.pkg_dataloader(self.batch)

    def pkg_dataloader(self, batch=1):
        self.batch_sampler_train = torch.utils.data.BatchSampler(self.sampler, batch, drop_last=True)      
        self.batch_sampler_val   = torch.utils.data.BatchSampler(self.sampler_no_shuffle, batch, drop_last=False)
        
        loader_train = DataLoader(self.dataset,
                                batch_sampler=self.batch_sampler_train,
                                num_workers=self.num_workers,
                                pin_memory=True)

        loader_val = DataLoader(self.dataset,
                                batch_sampler=self.batch_sampler_val,
                                num_workers=self.num_workers,
                                pin_memory=True)        
        
        return {"Shuffle_loader": loader_train, "Squence_loader": loader_val}
    
