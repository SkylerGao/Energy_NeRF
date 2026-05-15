import torch
import logging
import math
import PIL

import numpy as np
import torch.nn.functional as F

from pathlib import Path
from torchvision import transforms as T
from torchvision.transforms import functional as torchvision_F
from B_utils import Patch_Func
from PIL import Image
from prettytable import PrettyTable


class Patch_Rigid(object):
    def __init__(self, system_info):
        # 读取系统参数
        self.system_info = system_info
        # patch数量
        self.patch_numb = self.system_info["patch_numb"]
        # patch的大小(像素)
        self.p_h = self.system_info["patch_h"]
        self.p_w = self.system_info["patch_w"]
        # 旋转系数,模拟RT变换中的R, 范围[-180, +180], 单位是(度°)
        self.r_min = self.system_info["theta_min"] 
        self.r_max = self.system_info["theta_max"]
        # 平移系数,模拟RT变换中的T, 范围[-1.0, +1.0], 单位是尺度系数
        self.t_min = self.system_info["trans_min"]
        self.t_max = self.system_info["trans_max"]
        # 是否添加平移和旋转噪声
        self.add_rot = self.system_info['add_rot']
        self.add_trans = self.system_info['add_trans']
        # 是否每次生成batch，第一个batch的都固定
        self.fix_first = self.system_info["fix_first"] 
        # 定义颜色
        self.box_colors = self.system_info["box_colors"]
        # 图像的读取路径
        self.img_pth = self.system_info["data_root"]      
        # 载入图片
        self.img, self.img_h, self.img_w = self.load_img(self.img_pth)
        # 生成添加噪声的位姿
        # self.corn_warp_norm: 两者是归一化后的坐标
        # self.init_grids: 添加变换后的角点坐标，辅助绘图
        # self.gt_patches: 根据变换，剪裁后获得的真值patch区域
        # self.noise: 添加噪声在se2空间中的数值
        self.warp_corners_norm, self.init_corners_norm, self.init_grids_norm, self.gt_patches, self.noise = self.get_noise_patches()
        # 生成标准的归一化图像坐标 [-1, 1], 尺寸[1, H*W, 2]
        self.full_std_grids_norm = Patch_Func.image_pix_norm_grids(self.img_h, self.img_w)

    # 读取图片的相关信息
    def load_img(self, path):
        # 载入图片    
        image_raw = Image.open(path)
        # 转为tensor
        image_raw = torchvision_F.to_tensor(image_raw)
        # 读取图像的数据
        img_h = image_raw.shape[1]
        img_w = image_raw.shape[2]

        return image_raw, img_h, img_w

    # 生成噪声 patch 坐标
    def get_noise_patches(self):
        # 初始化标准 patch 的坐标, corners:[1, 4, 2], std_grids:[B,P_H*P_W,2]
        init_std_grids = Patch_Func.patch_pix_norm_grids(self.img_h, self.img_w, self.p_h, self.p_w, self.patch_numb)
        # 初始化标准 corner 的坐标
        init_corners = Patch_Func.patch_corners_norm_grids(self.img_h, self.img_w, self.p_h, self.p_w, self.patch_numb)
        # 生成加入干扰后的顶点和 patch 坐标, 坐标在图像坐标系下
        # self.corn_warp_norm: [N, 4, 2]
        # self.grid_warp_norm: [N, P_H*P_W, 2]
        # self.noise_param: [N, 3]
        corn_warp_norm, grid_warp_norm, noise_param = Patch_Func.generate_random_rigid_perturbation(init_corners, 
                                                                                                    init_std_grids, 
                                                                                                    self.r_min, self.r_max, 
                                                                                                    self.t_min, self.t_max, 
                                                                                                    self.img_h, self.img_w,
                                                                                                    self.add_rot, self.add_trans,
                                                                                                    self.patch_numb, 
                                                                                                    self.fix_first)
        # 打印数据
        self.table_show(noise_param)
        # 从原始图像中剪裁出来目标区域
        gt_patches = Patch_Func.cut_regions_from_images(self.img, 
                                                        grid_warp_norm,
                                                        self.p_h, self.p_w,
                                                        self.img_h, self.img_w,
                                                        self.patch_numb)

        return corn_warp_norm, init_corners, init_std_grids, gt_patches, noise_param

    # 在图片上绘制真值框
    # corners_norm: [B, 4, 2] 归一化空间的四个顶点坐标
    def visualize_patches(self, corners_norm):
        image_pil = torchvision_F.to_pil_image(self.img).convert("RGBA")
        draw_pil = PIL.Image.new("RGBA",image_pil.size,(0,0,0,0))
        draw = PIL.ImageDraw.Draw(draw_pil)
        corners_pix_x = (corners_norm[..., 0] / self.img_w * max(self.img_h, self.img_w) + 1) / 2 * self.img_w - 0.5
        corners_pix_y = (corners_norm[..., 1] / self.img_h * max(self.img_h, self.img_w) + 1) / 2 * self.img_h - 0.5
        corners_pix = torch.stack([corners_pix_x, corners_pix_y], dim=-1)
        for i, corners in enumerate(corners_pix):
            P = [tuple(float(n) for n in corners[j]) for j in range(4)]
            draw.line([P[0],P[1],P[3],P[2],P[0]],fill=tuple(self.box_colors[i]),width=3)
        image_pil.alpha_composite(draw_pil)
        image_tensor = torchvision_F.to_tensor(image_pil.convert("RGB"))
        return image_tensor   

    # 在patch上添加颜色边缘
    def add_border_to_patch(self, patch_tensor, border_width=4, border_color=(255, 0, 0)):
        # 克隆输入避免修改原张量
        patch = patch_tensor.clone()
        C, H, W = patch.shape
        # 转换为0-255范围（如果输入是0-1）
        if patch.max() <= 1.0:
            patch = patch * 255
        # 添加边框（RGB顺序）
        border_color = torch.tensor(border_color, device=patch.device).view(3, 1, 1)
        patch[:, :border_width, :] = border_color          # 上边框
        patch[:, -border_width:, :] = border_color         # 下边框
        patch[:, :, :border_width] = border_color          # 左边框
        patch[:, :, -border_width:] = border_color         # 右边框
        
        return patch / 255.0  # 统一返回0-1范围

    # 打印噪声数据
    def table_show(self, se2_noise):
        table = PrettyTable()
        table.field_names = ["Index", "Tx", "Ty", "||T||", "Theta (rad)", "Theta (deg)"]
        # 填充表格
        for i, row in enumerate(se2_noise):
            tx = row[0].item()
            ty = row[1].item()
            theta_rad = row[2].item()
            theta_deg = math.degrees(theta_rad)      # 弧度 -> 角度
            t_norm = math.sqrt(tx**2 + ty**2)        # 平移范数

            table.add_row([
                i,
                f"{tx:.4f}",
                f"{ty:.4f}",
                f"{t_norm:.4f}",
                f"{theta_rad:.4f}",
                f"{theta_deg:.2f}"
            ])
                    
        # 打印表格
        print(table)
        
        
if __name__ == "__main__":
    corners_image = Patch_Func.image_corners_norm_grids(360, 480)
    print(corners_image)
    







