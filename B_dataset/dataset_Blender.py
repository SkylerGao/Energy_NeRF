import torch
import logging
import os
import json
import math

import numpy as np

from PIL import Image
from pathlib import Path
from torchvision import transforms as T

# 面向数据集是NeRF最原始的Synthetic Datasets
# object 是类定义继承的默认类，这里写不写都一样
class Blender(object):
    # 需要一个是路径的根目录，一个是数据集的名称
    def __init__(self, 
                 data_root,
                 data_name,
                 data_near,
                 data_far,
                 mode=0):
        # 继承变量为类内变量
        self.data_root = data_root
        self.data_name = data_name
        self.near = data_near
        self.far = data_far
        self.mode = mode
        self.transform = T.ToTensor()
        
        # 读取数据，dict中包含：
        # rgbs:[100(train, val)/200(test), 800X800, 3]
        # c2w:[100/200, 4, 4]
        # intr:[100/200, 3, 3]
        # train_numb:100/200
        # train_h:800
        # train_w:800
        self.dict_train, self.dict_val, self.dict_test, self.img_h, self.img_w = self.load_blender_data_info()
        
        # 生成训练数据，生成格式
        # rays_d:[100(train, val)/200(test), 640000, 3]
        # rays_o:[100/200, 640000, 3]
        # radii: [100/200, 640000, 1]
        # img_plane:[100/200, 640000, 2]
        self.rays_d_train, self.rays_o_train, self.radii_train, self.img_plane_train, self.cam_pts_train = self.get_rays_from_dict(self.dict_train)
        self.rays_d_val,   self.rays_o_val,   self.radii_val,   self.img_plane_val,   self.cam_pts_val   = self.get_rays_from_dict(self.dict_val)
        if self.mode == 1:
            self.rays_d_test, self.rays_o_test, self.radii_test, self.img_plane_test, self.cam_pts_test = self.get_rays_from_dict(self.dict_test)
        else:
            self.rays_d_test, self.rays_o_test, self.radii_test, self.img_plane_test, self.cam_pts_test = None, None, None, None, None
        # rgbs:[100(train, val)/200(test), 640000, 3]
        self.rgbs_train, self.rgbs_val, self.rgbs_test = self.dict_train["rgbs"], self.dict_val["rgbs"], self.dict_test["rgbs"]

    # 读取blender类型的数据
    def load_blender_data_info(self):
        logging.info("Loading Blender datasets...")
        logging.info("Current object:{}".format(self.data_name))
        # json文件路径
        self.train_json = os.path.join(Path(self.data_root), Path("transforms_train.json"))
        test_json  = os.path.join(Path(self.data_root), Path("transforms_test.json"))
        val_json   = os.path.join(Path(self.data_root), Path("transforms_val.json"))
        # json文件中读取的相应信息
        fov_train, img_pth_train, pose_train, train_numb = self.load_blender_json(self.train_json, self.data_root)
        fov_test,  img_pth_test,  pose_test, test_numb  = self.load_blender_json(test_json, self.data_root)
        fov_val,   img_pth_val,   pose_val, val_numb   = self.load_blender_json(val_json, self.data_root)
        # PCA
        cat_all_pose = torch.cat([pose_train, pose_val, pose_test], dim=0)
        pca_all_pose, _, pose_scale = self.transform_poses_pca(cat_all_pose)
        self.near = self.near * pose_scale
        self.far = self.far * pose_scale
        train_end = train_numb
        val_end = train_end + val_numb
        pose_train = pca_all_pose[:train_end]
        pose_val   = pca_all_pose[train_end:val_end]
        pose_test  = pca_all_pose[val_end:]
        # 处理图片, RGBA转为白底RGB信息；不返回alpha真值
        rgbs_train, train_h, train_w = self.preprocess_blender_images(img_pth_train)
        rgbs_val, val_h, val_w   = self.preprocess_blender_images(img_pth_val)
        if self.mode == 1:
            rgbs_test, test_h, test_w  = self.preprocess_blender_images(img_pth_test)
        else:
            rgbs_test, test_h, test_w = None, train_h, train_w
        # 视场角转内参矩阵
        intr_train, intr_train_inv = self.blender_fov_to_intrinsic(fov_train, train_h, train_w)
        intr_val, intr_val_inv   = self.blender_fov_to_intrinsic(fov_val, val_h, val_w)
        if self.mode == 1:
            intr_test, intr_test_inv = self.blender_fov_to_intrinsic(fov_test, test_h, test_w)
        else:
            intr_test, intr_test_inv = None, None

        # 所有数据进行保存
        # rgbs:[100, 800X800, 3]
        # c2w:[100, 4, 4]
        # intr:[100, 3, 3]
        # train_numb:100
        # train_h:800
        # train_w:800
        train_names = [Path(path).name for path in img_pth_train]
        dict_train = dict(rgbs=rgbs_train, c2w=pose_train, intr=intr_train, intr_inv=intr_train_inv, numb=train_numb, img_h=train_h, img_w=train_w, names=train_names)
        # rgbs:[100, 800X800, 3]
        # c2w:[100, 4, 4]
        # intr:[100, 3, 3]
        # val_numb:100
        # val_h:800
        # val_w:800
        val_names = [Path(path).name for path in img_pth_val]
        dict_val   = dict(rgbs=rgbs_val, c2w=pose_val, intr=intr_val, intr_inv=intr_val_inv, numb=val_numb, img_h=val_h, img_w=val_w, names=val_names)
        # rgbs:[200, 800X800, 3]
        # c2w:[200, 4, 4]
        # intr:[200, 3, 3]
        # test_numb:200
        # test_h:800
        # test_w:800
        test_names = [Path(path).name for path in img_pth_test]
        dict_test  = dict(rgbs=rgbs_test, c2w=pose_test, intr=intr_test, intr_inv=intr_test_inv, numb=test_numb, img_h=test_h, img_w=test_w, names=test_names)

        return dict_train, dict_val, dict_test, train_h, train_w
        
    # 功能：读取Blender数据中的json文件
    def load_blender_json(self, json_path, root_path):
        with open(json_path,'r') as f:
            json_file = json.load(f)
        pose_list = []
        path_list = []
        fov_list = []
        cam_angle_x = json_file["camera_angle_x"]
        for i, data in enumerate(json_file['frames']):
            img_path = os.path.join(Path(root_path), Path(data["file_path"] + ".png"))
            pose = np.array(data['transform_matrix'])
            pose = torch.tensor(pose)
            c2w_opencv = self.blender_pose_transform(pose) # [4, 4]
            pose_list += [c2w_opencv]
            path_list += [img_path]
            fov_list += [cam_angle_x]
        pose_list = torch.stack(pose_list, 0)
        fov_tensor = torch.tensor(fov_list)
        data_numb = len(path_list)

        return fov_tensor, path_list, pose_list, data_numb

    # 功能：Blender中的RT转为OpenCV下的RT
    # Blender中提取的RT矩阵是OpenGL相机坐标系下的c2w矩阵；
    # 这段代码将基于OpenGL的c2w矩阵转为了基于OpenCV的c2w矩阵；
    def blender_pose_transform(self, pose):
        pose = pose.to(torch.float32)
        pose_flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        pose_new = pose @ pose_flip 

        return pose_new

    # 处理Blender格式的数据图片
    # RGBA变为白底RGB；alpha只用于合成白色背景，不作为训练监督返回
    def preprocess_blender_images(self, img_path):
        rgbs_list = []
        for pth in img_path:
            img = Image.open(pth).convert("RGBA")
            img = self.transform(img)
            img_h, img_w = img.shape[1], img.shape[2]
            img = img.reshape(4, -1).permute(1, 0) # (h*w, 4) RGBA
            alpha = img[:, -1:]
            rgb = img[:, :3] * alpha + (1 - alpha)
            rgbs_list += [rgb]
        rgbs_tensor = torch.stack(rgbs_list, 0)

        return rgbs_tensor, img_h, img_w

    # 将视场角转换为内参矩阵
    def blender_fov_to_intrinsic(self, fov, img_h, img_w):
        intr_mat_list = []
        intr_mat_inv_list = []
        for f in fov:
            focal = (img_w/2)/(math.tan(f/2))
            intr_mat = torch.tensor([[focal, 0, img_w/2],
                                     [0, focal, img_h/2],
                                     [0,     0,       1]])
            intr_mat_inv = intr_mat.inverse()
            intr_mat_list += [intr_mat]
            intr_mat_inv_list += [intr_mat_inv]
        intr_mat = torch.stack(intr_mat_list, 0)
        intr_mat_inv = torch.stack(intr_mat_inv_list, 0)

        return intr_mat, intr_mat_inv
    
    # 将Blender格式的图片数据包变成采样光线
    def get_rays_from_dict(self, blender_dict):
        # 图片的尺寸
        img_h, img_w = blender_dict["img_h"], blender_dict["img_w"]
        img_numb = blender_dict["numb"]
        intr_inv = blender_dict["intr_inv"]
        c2w_pose = blender_dict["c2w"]

        x_range = torch.arange(img_w, dtype=torch.float32).add_(0.5)
        y_range = torch.arange(img_h, dtype=torch.float32).add_(0.5)
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        
        # 网格坐标
        # [100, 800X800, 2]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2).repeat(img_numb, 1, 1)
        # mipnerf中为了计算 radii 生成的 dx,dy
        # [100, 800X800, 2]
        xy_grid_dx = xy_grid.clone()
        xy_grid_dy = xy_grid.clone()
        xy_grid_dx[..., 0] = xy_grid[..., 0] + 1
        xy_grid_dy[..., 1] = xy_grid[..., 1] + 1
        
        # 增广矩阵
        # [100, 800X800, 2]
        pix_cord_hom = self.pix2hom(xy_grid)
        # [100, 800X800, 2]
        pix_cord_dx_hom = self.pix2hom(xy_grid_dx)
        pix_cord_dy_hom = self.pix2hom(xy_grid_dy)

        # 像素到相机，内参矩阵参与计算
        # [100, 800X800, 3]
        cam_cord = self.pix2cam(pix_cord_hom, intr_inv)
        cam_orig = torch.zeros_like(cam_cord)
        # [100, 800X800, 3]
        cam_cord_dx = self.pix2cam(pix_cord_dx_hom, intr_inv)
        cam_cord_dy = self.pix2cam(pix_cord_dy_hom, intr_inv)
        
        # 增广矩阵
        # [100, 800X800, 4]
        cam_cord_hom = self.cam2hom(cam_cord)
        cam_orig_hom = self.cam2hom(cam_orig)
        cam_cord_dx_hom = self.cam2hom(cam_cord_dx)
        cam_cord_dy_hom = self.cam2hom(cam_cord_dy)

        # 相机到世界
        world_cord = self.cam2world(cam_cord_hom, c2w_pose)
        world_orig = self.cam2world(cam_orig_hom, c2w_pose)
        world_cord_dx = self.cam2world(cam_cord_dx_hom, c2w_pose)
        world_cord_dy = self.cam2world(cam_cord_dy_hom, c2w_pose)

        # 世界坐标系中的方向向量
        rays_d = world_cord - world_orig
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        rays_o = world_orig
        # 世界坐标系中相邻光线的直线距离，等价于像素的方形x和y边
        dx_norm = torch.norm(world_cord_dx - world_cord, dim=-1, keepdim=True)
        dy_norm = torch.norm(world_cord_dy - world_cord, dim=-1, keepdim=True)

        # 计算mipnerf中的圆形像素半径，圆形半径是由方形半径等价获得的
        # 2/sqrt(12)是一个系数，模拟圆锥被像平面截取的面积与像素面积近似所用的一个参数
        # 因为这里需要用方形像素的面积近似等于圆锥界面圆形的面积，这里我觉得解释的不错
        # https://zhuanlan.zhihu.com/p/624575900（看mipnerf的部分）
        radii = (0.5 * (dx_norm + dy_norm)) * 2 / math.sqrt(12)
        
        # 图像坐标系中,像素的坐标,对应的Z轴等于1
        img_plane = cam_cord[..., :2]        

        return rays_d, rays_o, radii, img_plane, cam_cord

    # [Batch, HW, 2]->[Batch, HW, 3]
    def pix2hom(self, pixel_cord):
        X_hom = torch.cat([pixel_cord, torch.ones_like(pixel_cord[...,:1])], dim=-1)
        return X_hom

    # [Batch, HW, 3]->[Batch, HW, 4]
    def cam2hom(self, cam_cord):
        X_hom = torch.cat([cam_cord, torch.ones_like(cam_cord[...,:1])], dim=-1)
        return X_hom
    
    # pix_cord: [batch, ..., 3]
    # intr_mat: [batch, ..., 3, 3]
    def pix2cam(self, pix_cord, intr_inv_mat):
        # 注意顺序，正常的格式应该是cam = intr_inv @ pixel，左乘格式
        # 但是这里pixel是行向量，不是列向量，所以需要对inv_mat做一下变换，变成右乘
        intr_inv_mat = intr_inv_mat.transpose(-2, -1)
        cam_cord = pix_cord @ intr_inv_mat
        return cam_cord

    # cam_cord: [batch, ..., 4]
    # pose: [batch, ..., 4]
    def cam2world(self, cam_cord, c2w):
        # 注意顺序,正常的格式应该是world = c2w @ cam,左乘格式
        # 但是这里cam是行向量,不是列向量,所以需要对c2w做一下变换，变成右乘
        # [batch, HW, 3]
        # c2w.transpose(-2, -1)[...,:3] 扔掉最后一列[0, 0, 0, 1]
        world_cord = cam_cord @ c2w.transpose(-2, -1)[...,:3]

        return world_cord

    # COLMAP产生的相机位姿的世界坐标系不一定是啥样
    # 这个操作将COLMAP生成的坐标系进行转换，变成以环绕中心为世界坐标系原点的全新分布坐标
    # pca是指主成分分析，Principal Component Analysis，一种数据降维方法
    # 主成分分析可以看这个：https://zhuanlan.zhihu.com/p/37777074
    # 这段代码实现PAC用的是上面这个链接中3.5的(1)方法
    # 输入poses为[N, 4, 4], 必须为c2w矩阵，不能为w2c
    def transform_poses_pca(self, poses):
        # 获取所有相机的中心点
        trans = poses[:, :3, 3]
        # 取平均值
        trans_mean = torch.mean(trans, dim=0)
        # 中心化，相当于取所有点的平均中心为新坐标原点
        # 生成新的相机中心位置 [194, 3]
        trans = trans - trans_mean
        # 计算特征值eigval，和特征向量eigvec
        # 注意，这两个算出来是复数格式，有实部和虚部，即使虚部为0，也会保留
        # 所以这里要除去虚部(虚部全部算出来都是0)
        # trans.T @ trans: [3,3], 注意，这个过程在计算平移向量集合的协方差（正常有个除以n的系数，但是不影响特征向量）
        # eigval:[3], eigvec:[3,3]
        # eigval, eigvec = torch.linalg.eig(trans.T @ trans)
        # 转成Numpy做，pytorch版本的特征向量符号与Numpy不一致
        eigval, eigvec = np.linalg.eig(np.array(trans).T @ np.array(trans))
        eigval = torch.from_numpy(eigval)
        eigvec = torch.from_numpy(eigvec)
        # print(eigval, eigvec)
        # exit()
        # 对所有特征值进行从大到小的排序，获取排序的索引
        inds = torch.argsort(eigval.real, descending=True)
        # 同时排序特征向量
        # eigvec = eigvec[:, inds].real
        eigvec = eigvec[:, inds]
        # print(eigvec, "2222")
        # 将特征向量转置，构造投影矩阵，将所有坐标点投影到新的坐标系下
        # 这个新的坐标系的轴就是数据的主成分轴。
        # 这里eigvec为[3,3]，因为数据一共有三个主成分，分别为x,y,z，都需要保留，所以上面链接中的k值取3，就等同于不用筛选
        # eigvec中，每一列是特征向量，转置之后变成行，在进行投影的时候就是rot@trans，x,y,z维度能对应
        rot = eigvec.T
        # 保持坐标系变换后与原来规则相同
        # 在三维空间中，一个合法的旋转矩阵应该是正交的且行列式为1，这保证了坐标系变换保持了空间的右手规则。
        # 如果行列式小于0，表明旋转矩阵将导致坐标系翻转，违反了右手规则。
        # 一个矩阵的行列式（np.linalg.det(rot)）告诉我们这个矩阵是保持空间的定向（右手或左手）不变还是改变了空间的定向。具体来说：
        # 如果行列式大于0，说明变换后的坐标系保持原有的定向（即如果原坐标系是右手的，变换后仍然是右手的）。
        # 如果行列式小于0，说明变换后的坐标系改变了原有的定向（即从右手变为了左手，或从左手变为了右手）。
        if torch.linalg.det(rot) < 0:
            rot = torch.diag(torch.tensor([1.0, 1.0, -1.0])) @ rot

        # 构建完整的[R|T]变换矩阵，直接针对原始的pose信息，不再单纯考虑trans
        # 尺寸是[3, 4]
        transform_mat = torch.cat([rot, rot @ -trans_mean[:, None]], dim=-1)
        # 转为[4, 4]
        transform_mat = torch.cat([transform_mat, torch.tensor([[0, 0, 0, 1.]])], dim=0)
        # 整体RT矩阵转换[N, 4, 4]
        poses_recentered = transform_mat @ poses

        # 检查坐标轴方向
        # 检查在新坐标系中，相机指向的平均方向的y分量是否向下。如果是的话，这意味着变换后的位姿与常规的几何或物理约定（例如，通常期望的y轴向上）不符。
        if poses_recentered.mean(axis=0)[2, 1] < 0:
            poses_recentered = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0])) @ poses_recentered
            transform_mat = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0])) @ transform_mat
        # print(poses_recentered, "lll")
        # print(transform_mat, "eeee")

        # 对数据进行归一化，收敛到[-1, 1]之间
        scale_factor = 1. / torch.max(torch.abs(poses_recentered[:, :3, 3]))
        poses_recentered[:, :3, 3] *= scale_factor
        poses_recentered[:, 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(poses_recentered.shape[0], 1)
        transform_mat = torch.diag(torch.tensor([scale_factor] * 3 + [1])) @ transform_mat
        
        return poses_recentered, transform_mat, float(scale_factor)

