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
from mpl_toolkits.mplot3d import Axes3D
from B_utils import Patch_Func

from .mlp import Dens_MLP, RGB_MLP
from .hash import Dens_Grids, RGB_Grids, GridEncoder2D, Dens_Mask
from .render import Dense2Alpha_Custom_Flow
from .render import Alpha2Weight_Custom_Flow
from .external.pohsun_ssim import pytorch_ssim

# ZipNeRF经典方法，没有位姿校准等功能
class ZipNeRF(nn.Module):
    def __init__(self, sys_param, log=True):
        super(ZipNeRF, self).__init__()
        if log:
            logging.info('Creating Zip-NeRF Model...')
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
        # 数据集的类型，不同类型数据集影响光线映射的方法
        self.data_type = self.sys_param['data_type']
        # 训练时候的像素数量(光线数量)
        self.batch = self.sys_param['batch']
        # 当前数据集定义的near和far
        self.data_near = self.sys_param["data_near"]
        self.data_far  = self.sys_param["data_far"]
        # 是否使用透明背景
        self.opaque_bg = self.sys_param["opaque_bg"]
        # rgb背景填充数据
        self.bg_rgbs = 1.0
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
        # 采样点step间距
        self.d_step_siz = 2.0 / self.sample_numbs
        # 记录时间
        self.nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        
        if log:
            logging.info('Sample Step Size: {}'.format(self.d_step_siz))
            
        #################### 功能初始化 ###################### 
        # 例化zipnerf中的网格编码
        self.density_hash = Dens_Grids(self.sys_param)
        self.density_mlp  = Dens_MLP(self.sys_param)
        self.color_hash   = RGB_Grids(self.sys_param)
        self.color_mlp    = RGB_MLP(self.sys_param)
        # 计算函数
        self.dense2alpha  = Dense2Alpha_Custom_Flow().apply
        self.alpha2weight = Alpha2Weight_Custom_Flow().apply
        # 占用网格蒙版
        self.mask_cache = Dens_Mask(self.sys_param)
        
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
        outputs = {}
        
        ############################ 采样阶段 ############################
        # 生成体密度空间采样信息
        # 采样点 xyz_pts:[X, 3]
        # 每个采样点所在光线的ID ray_id:[X]
        # 采样点在所在光线的局部ID step_id:[X]
        # 每个光线有多少 total_steps:[batch]
        xyz_pts, ray_id, step_id, total_steps, z_vals = self.sample_intervals(rays_o, rays_d, self.d_step_siz)
        
        if (epoch > 0) and (self.mask_cache is not None): 
            mask = self.mask_cache.query(xyz_pts)
            if mask.sum() == 0:
                mask = mask | (step_id < 8)
            xyz_pts = xyz_pts[mask]
            ray_id = ray_id[mask]
            step_id = step_id[mask]
            z_vals  = z_vals[mask]

        # 获取体密度
        # [X, dime_lv * numb_lv]
        # self.nvtx_push("density_hash")
        dense_enc = self.density_hash(xyz_pts)
        # self.nvtx_pop()
        
        # color_enc = self.color_hash(xyz_pts)
        # [X, 1]
        # self.nvtx_push("density_mlp")
        final_density = self.density_mlp(dense_enc)
        # self.nvtx_pop()
        
        # self.nvtx_push("color_mlp")
        final_colors = self.color_mlp(rays_d[ray_id], dense_enc)
        # self.nvtx_pop()
        
        # 体密度转alpha
        # self.nvtx_push("dense2alpha")
        alpha = self.dense2alpha(final_density, self.d_step_siz)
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
        if cur_step % 100 == 0:
            self.mask_cache.update(xyz_pts.detach(), alpha.detach())
               
        outputs["dist_weights"] = weight
        outputs["dist_ray_id"]  = ray_id
        outputs["dist_z_vals"]  = z_vals
        outputs["dist_dt"]      = self.d_step_siz
        outputs["dist_nrays"]   = cur_batch
                     
        outputs["gt_rgbs"] = batch[..., 9:12]
        outputs["pd_rgbs"] = rgb_final
        
        return outputs

    # rays_o 和 rays_d 必须要PCA之后获得，并且rays_d需要是单位向量
    def sample_intervals(self, rays_o, rays_d, step_siz):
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
        near_t = torch.as_tensor(0., device=self.device)
        far_t  = torch.as_tensor(2.,  device=self.device)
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
            return xyz_samples, ray_id, step_id, total_steps, z_vals

        step_id = torch.arange(ray_id.numel(), device=self.device, dtype=torch.int64) - torch.repeat_interleave(
            torch.cat([torch.zeros(1, device=self.device, dtype=torch.int64),
                    total_steps.cumsum(0)[:-1]]),
            total_steps
        )
        
        # 5. 生成 z_vals：z = t_start[ray] + step_id * step
        z_vals = t_start[ray_id] + step_id.to(step.dtype) * step  # [X]
        # 添加 jitter
        if self.training:
            z_vals = z_vals + torch.rand_like(z_vals) * self.d_step_siz  # 只加 [0, dt)
        else:
            z_vals = z_vals + 0.5 * self.d_step_siz 
    
        xyz_samples = rays_o[ray_id] + rays_d[ray_id] * z_vals[:, None]
        
        return xyz_samples, ray_id, step_id, total_steps, z_vals
    
    @torch.no_grad()
    # inputs_data是个存了图片数据的列表
    def render_image(self, inputs_data, step_r, epoch, mode, idx=None):
        logging.info("渲染图片中...")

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
            outputs = self.forward(batch_data, epoch, is_show, set_batch=cur_batch)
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
            img_path = os.path.join(Path(self.val_img_pth), Path(self.data_name + "_" + self.nowtime))
            pd_img_path = os.path.join(Path(img_path), Path("Epoch_"+ str(epoch) + "_" + str(cur_idx) + "_pd.png"))
        elif mode == 1:
            img_path = os.path.join(Path(self.render_img_pth), Path(self.data_name + "_" + self.nowtime))
            pd_img_path = os.path.join(Path(img_path), Path("PD_imagess"+ str(epoch) + "_" + str(cur_idx) + "_pd.png"))

        os.makedirs(img_path, exist_ok=True)
        transforms.ToPILImage()(rgb_img).convert("RGB").save(pd_img_path)
        logging.info("保存渲染图片:{}".format("epoch_"+ str(epoch) + "_pd.png"))
        
        psnr_score, lpips_score, ssim_score = 0.0, 0.0, 0.0

        if "gt_rgbs" in outputs:
            gt_list = torch.cat(gt_list, dim=0)
            gt_rgb_img = gt_list.reshape(self.image_h, self.image_w, 3).cpu()
            gt_rgb_img = gt_rgb_img.permute(2, 0, 1) # (3, H, W)
            
            if mode == 0:
                gt_img_path = os.path.join(Path(img_path), Path("Epoch_"+ str(epoch) + "_" + str(cur_idx) + "_gt.png"))
            else:
                gt_img_path = os.path.join(Path(img_path), Path("GT_images_"+ str(epoch) + "_" + str(cur_idx) + "_gt.png"))
            
            os.makedirs(img_path, exist_ok=True)
            transforms.ToPILImage()(gt_rgb_img).convert("RGB").save(gt_img_path)
            psnr_score = self.psnr_score(rgb_img, gt_rgb_img)
            lpips_score = self.lpips_score(rgb_img, gt_rgb_img)
            ssim_score = self.ssim_score(rgb_img, gt_rgb_img)

            logging.info("评估结果_PSNR:{}".format(psnr_score))
            logging.info("评估结果_LPIPS:{}".format(lpips_score))
            logging.info("评估结果_SSIM:{}".format(ssim_score))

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
        save_path = os.path.join(Path(self.weight_ckpt_pth), Path(self.data_name), Path(nowtime))
        net  = "{}-EPOCH-{}-".format(self.data_name, epoch)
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
    
# ZipNeRF修改的基于iNGP的2D对齐版本，仅包含单应变换
class ZipNeRF_2D(nn.Module):
    def __init__(self, sys_param, dataset):
        logging.info('Creating ZipNeRF-2D Alignment Model...')
        super(ZipNeRF_2D, self).__init__()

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
        # 表格性能记录
        self.table = pt.PrettyTable(['STEP','LOSS_H1','LOSS_H2','LOSS_H3','LOSS_H4','LOSS_H5',\
                                     'LOSS_H6','LOSS_H7','LOSS_H8','PSNR','SSIM','LPIPS'])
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
        self.register_parameter(name="param_tns", param=nn.Parameter(torch.zeros([self.patch_numb, 2], device=self.device), requires_grad=True))
        self.register_parameter(name="param_rot", param=nn.Parameter(torch.zeros([self.patch_numb, 1], device=self.device), requires_grad=True))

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
    def show_estimate_param(self, step, pd_img, blank=None):        
        h1, h2, h3, h4, h5, h6, h7, h8 = torch.abs(self.dataset.gt_warp_param2.to(self.device) - self.warp_param.detach()).mean(dim=0).chunk(8, dim=-1)

        psnr_score = self.psnr_score(pd_img, self.dataset.img_rect.to(self.device))
        ssim_score = self.ssim_score(pd_img, self.dataset.img_rect.to(self.device))
        lpips_score = self.lpips_score(pd_img, self.dataset.img_rect.to(self.device))

        self.table.add_row([int(step), round(float(h1), 4),\
                                       round(float(h2), 4),\
                                       round(float(h3), 4),\
                                       round(float(h4), 4),\
                                       round(float(h5), 4),\
                                       round(float(h6), 4),\
                                       round(float(h7), 4),\
                                       round(float(h8), 4),\
                                       round(float(psnr_score), 4),\
                                       round(float(ssim_score), 4),\
                                       round(float(lpips_score), 4)])

        print("\n", self.table)

    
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


    

