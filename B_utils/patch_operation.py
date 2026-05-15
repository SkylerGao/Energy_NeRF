import torch
import math
import logging

import torch.nn.functional as F

from tqdm import tqdm

# 定义一个对patch操作的类方法, 所有模式下的通用计算操作
class Patch_Func:
    
    @classmethod
    # 对整幅图中的像素进行[-1,1]的归一化
    def image_pix_norm_grids(cls, img_h, img_w):
        y_range = torch.arange(0., img_h) + 0.5
        x_range = torch.arange(0., img_w) + 0.5
        # 生成标准图像下的坐标阵列
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2)    # [HW,2]
        # 比例系数
        radio = 1. / max(img_h, img_w)
        # 线性投影, 生成投影矩阵
        proj_mat = torch.tensor([[2.*radio, 0., -img_w * radio],
                                 [0., 2.*radio, -img_h * radio]])
        # 对原始图像进行投影，投影到 [-1, 1]
        hom_xy = cls.mat2hom(xy_grid)
        # ([2, 3] @ [3, N].T).T
        norm_xy = (proj_mat @ hom_xy.T).T
        norm_xy = norm_xy[None]

        return norm_xy

    @classmethod
    # 对整幅图中的像素进行[-1,1]的归一化
    def image_corners_norm_grids(cls, img_h, img_w):
        y_range = torch.tensor([0., img_h]) + 0.5
        x_range = torch.tensor([0., img_w]) + 0.5
        # 生成标准图像下的坐标阵列
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2)    # [HW,2]
        # 比例系数
        radio = 1. / max(img_h, img_w)
        # 线性投影, 生成投影矩阵
        proj_mat = torch.tensor([[2.*radio, 0., -img_w * radio],
                                 [0., 2.*radio, -img_h * radio]])
        # 对原始图像进行投影，投影到 [-1, 1]
        hom_xy = cls.mat2hom(xy_grid)
        # ([2, 3] @ [3, N].T).T
        norm_xy = (proj_mat @ hom_xy.T).T
        norm_xy = norm_xy[None]

        return norm_xy
    
    @classmethod
    # # 生成标准截取区域的索引坐标 [B,HW,2], 对剪裁区域中的像素进行[-1,1]的归一化
    def patch_pix_norm_grids(cls, img_h, img_w, p_h, p_w, p_n):
        y_range = torch.arange(0., p_h) + 0.5
        x_range = torch.arange(0., p_w) + 0.5
        # 生成标准图像下的坐标阵列
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2)    # [HW,2]
        # 比例系数
        radio = 1. / max(img_h, img_w)
        # 线性投影, 生成投影矩阵
        proj_mat = torch.tensor([[1.*radio, 0., -p_w * radio / 2.],
                                 [0., 1.*radio, -p_h * radio / 2.]])

        # 对原始图像进行投影，投影到 [-1, 1]
        hom_xy = cls.mat2hom(xy_grid)
        # ([2, 3] @ [3, N].T).T
        norm_xy = (proj_mat @ hom_xy.T).T
        norm_xy = norm_xy[None].repeat(p_n, 1, 1)

        return norm_xy 

    @classmethod
    # 生成截取patch的四个顶点坐标 [B,4,2], 对剪裁区域中的像素进行[-1,1]的归一化
    def patch_corners_norm_grids(cls, img_h, img_w, p_h, p_w, p_n):
        y_range = torch.tensor([0., p_h]) + 0.5
        x_range = torch.tensor([0., p_w]) + 0.5
        # 生成标准图像下的坐标阵列
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2)    # [HW,2]
        # 比例系数
        radio = 1. / max(img_h, img_w)
        # 线性投影, 生成投影矩阵
        proj_mat = torch.tensor([[1.*radio, 0., -p_w * radio / 2.],
                                 [0., 1.*radio, -p_h * radio / 2.]])

        # 对原始图像进行投影，投影到 [-1, 1]
        hom_xy = cls.mat2hom(xy_grid)
        # ([2, 3] @ [3, N].T).T
        norm_xy = (proj_mat @ hom_xy.T).T
        norm_xy = norm_xy[None].repeat(p_n, 1, 1)

        return norm_xy 
      
    @classmethod
    # 在sl空间生成随机扰动的坐标数据
    def generate_random_rigid_perturbation(cls, xy_corners, xy_grid, r_min, r_max, t_min, t_max, img_h, img_w, add_rr, add_tt, p_n, fix_first):
        rigid_pert_all = []
        if (r_min < -180.) or (r_max > 180):
            logging.info("Theta Param Out of Range [-180.0, +180.0] !!!")
            exit()
        if (t_min < -1.0) or (t_max > 1.0):
            logging.info("Trans Param Out of Range [-1.0, +1.0] !!!")
        # 将r从角度转换为弧度
        r_min = cls.degree2rad(r_min)
        r_max = cls.degree2rad(r_max)
        # 循环生成扰动坐标
        # 初始化进度条
        progress_bar = tqdm(total = p_n, desc='Generating Rigid Noise:', 
                            bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', ncols=80)
        for i in range(p_n):
            # 添加旋转
            if add_rr:
                # 二维旋转R的构造数据
                warp_pert_theta = torch.zeros([1]).uniform_(r_min, r_max)
            else:
                warp_pert_theta = torch.zeros([1])
            
            # 添加平移
            if add_tt:
                # 二维旋转T的构造数据   
                warp_pert_tt = torch.zeros([2]).uniform_(t_min, t_max)
            else:
                warp_pert_tt = torch.zeros([2])

            # 合并所有数据, 先平移后旋转
            warp_pert_cur = torch.cat([warp_pert_tt, warp_pert_theta], dim=0)
            
            # 如果生成的数据不在图像内，就重新生成，直到满足条件为止
            while not cls.check_corners_in_range(xy_corners, warp_pert_cur, img_h, img_w):
                warp_pert_theta = torch.zeros([1]).uniform_(r_min, r_max)
                warp_pert_tt = torch.zeros([2]).uniform_(t_min, t_max)
                warp_pert_cur = torch.cat([warp_pert_tt, warp_pert_theta], dim=0)
                
            # 满足条件的参数存入容器
            rigid_pert_all += [torch.cat([warp_pert_tt, warp_pert_theta])]
            # 更新进度条
            progress_bar.update()
        # 合并生成数据
        rigid_pert_all = torch.stack(rigid_pert_all, dim=0)
        # 固定第一项，不进行单应变换，和剪裁区域相同
        if fix_first:
            rigid_pert_all[0] = torch.zeros([3])
        # 对剪裁区域坐标进行变换
        xy_grid_warp_norm = cls.warp_grid_rigid(xy_grid, rigid_pert_all)
        xy_corn_warp_norm = cls.warp_grid_rigid(xy_corners, rigid_pert_all)

        return xy_corn_warp_norm, xy_grid_warp_norm, rigid_pert_all

    @classmethod
    # 从图像中按照指定区域截取像素
    def cut_regions_from_images(cls, img_tensor, xy_grid_norm, p_h, p_w, img_h, img_w, p_n):
        # 原图复制5份,[5, 3, 360, 480]
        batch_imgs = img_tensor.repeat(p_n, 1, 1, 1)
        # 调整格式, [5, p_h, p_w, 2]
        ind_norm = xy_grid_norm.reshape(p_n, p_h, p_w, -1)
        ind_norm = torch.stack([ind_norm[..., 0] * max(img_h, img_w) / img_w,
                                ind_norm[..., 1] * max(img_h, img_w) / img_h], dim=-1)
        
        # 按照指定坐标在原图像里截取区域 # [N, 3, 1, X]
        regions_cutted = F.grid_sample(batch_imgs, ind_norm, mode='bilinear', align_corners=False)

        return regions_cutted

    @classmethod
    # 将归一化图像像素投影回patch的标准像素
    # img_xy: [B, X, 2]
    # se3: [B, 3]
    def proj_pix_norm_img2patch(cls, img_xy, se3, p_h, p_w, img_h, img_w):
        assert len(img_xy.shape) == 3
        assert len(se3.shape) == 2
        # 如果RT不是空
        if se3 is not None:
            tx, ty, rr = se3.split([1, 1, 1], dim=-1)
            RT_mat = Patch_Func.se2_to_SE2(tx, ty, rr)
            # RT: [B, 2, 3]
            hom_xy = cls.mat2hom(img_xy)
            RT_inv = cls.inv_SE2(RT_mat)
            # [B, 2, 3] @ [1, N, 3]
            xy = (RT_inv @ hom_xy.permute(0, 2, 1)).permute(0, 2, 1)
        # 映射回patch
        max_length = max(img_h, img_w)
        # [B, N, 2]
        xy = xy * max_length
        # 加回中心
        xy = xy + torch.tensor([[[p_w/2, p_h/2]]], device=img_xy.device)
        # 恢复原始 patch 局部坐标
        xy = xy - 0.5

        return xy

    @classmethod
    def check_corners_in_range(cls, corners, warp_pert, img_h, img_w): 
        # 根据生成的数据随机对四个顶点进行单应变换
        corners_all = Patch_Func.warp_grid_rigid(corners, warp_pert)
        corners_image = Patch_Func.image_corners_norm_grids(img_h, img_w)
        px_min, px_max, py_min, py_max = corners_all[..., 0].min(), corners_all[..., 0].max(), corners_all[..., 1].min(), corners_all[..., 1].max()
        ix_min, ix_max, iy_min, iy_max = corners_image[..., 0].min(), corners_image[..., 0].max(), corners_image[..., 1].min(), corners_image[..., 1].max()
        
        return (ix_min <= px_min) and (px_max < ix_max) and (iy_min <= py_min) and (py_max < iy_max)
    
    # 旋转平移矩阵
    # theta: [N, 1]
    # tx: [N, 1]
    # ty: [N, 1]
    @classmethod
    def se2_to_SE2(cls, tx, ty, theta):
        # [N, 2, 2]
        R_mat = cls.so2_to_SO2(theta)
        # [N, 2, 1]
        t = torch.cat([tx, ty], dim=-1)[..., None]
        # [N, 2, 3]
        RT_mat = torch.cat([R_mat, t], dim=-1)
        return RT_mat

    @classmethod
    # inv_RT: [B, 2, 3]
    def inv_SE2(cls, RT):
        R = RT[:, :, :2]
        t = RT[:, :, 2:]
        # [B, 2, 2]
        R_inv = R.permute(0, 2, 1)
        # [B, 2, 1]
        t_inv = -R_inv @ t   # -R^T t
        RT_inv = torch.cat([R_inv, t_inv], dim=-1)  # 拼回 [2x3]
        return RT_inv
    
    @staticmethod
    def degree2rad(in_degree):
        return in_degree * math.pi / 180.

    @staticmethod
    def warp_grid_rigid(xy_grid, rigid_pert):
        tx, ty, rr = rigid_pert.split([1, 1, 1], dim=-1)
        RT_mat = Patch_Func.se2_to_SE2(tx, ty, rr)
        xy_grid_hom = Patch_Func.mat2hom(xy_grid)
        grid_final = (RT_mat @ xy_grid_hom.permute(0, 2, 1)).permute(0, 2, 1)

        return grid_final
    
    @staticmethod
    def so2_to_SO2(theta): # [..., 1]
        thetax = torch.stack([torch.cat([theta.cos(), -theta.sin()], dim=-1),
                              torch.cat([theta.sin(),  theta.cos()], dim=-1)], dim=-2)
        R = thetax
        # [N, 2, 2]
        return R
    
    # 将矩阵变为增广矩阵
    @staticmethod
    # xy: [N, 2] 或者 [B, N, 2]
    def mat2hom(xy):
        in_shape = xy.shape
        dev = xy.device
        if (len(in_shape) == 2):
            hom_mat = torch.cat([xy, torch.ones([xy.shape[0], 1], device=dev)], axis=-1)
        elif (len(in_shape) == 3):
            hom_mat = torch.cat([xy, torch.ones([xy.shape[0], xy.shape[1], 1], device=dev)], axis=-1)
        else:
            print("Size Error in hom mat !!!")
            exit()

        return hom_mat
        

if __name__ == "__main__":
    corners_image = Patch_Func.image_corners_norm_grids(360, 480)
    print(corners_image)
    