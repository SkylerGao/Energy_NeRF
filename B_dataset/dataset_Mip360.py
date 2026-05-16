import torch
import logging
import os
import struct
import math
import array
import re

import numpy as np

from PIL import Image
from pathlib import Path
from torchvision import transforms as T

# 面向MipNeRF360的相机数据集
class Mipnerf360(object):
    # 需要一个是路径的根目录，一个是数据集的名称
    def __init__(self, 
                 data_root,
                 data_name,
                 data_near,
                 data_far,
                 numb_test_frames,
                 scale_factor=None,
                 holdout_every=8):
        # 继承变量为类内变量
        self.data_root = data_root
        self.data_name = data_name
        self.near = data_near
        self.far = data_far
        self.numb_test_frames = numb_test_frames
        self.scale_factor = scale_factor
        self.holdout_every = int(holdout_every or 0)
        self.transform = T.ToTensor()
        # 读取数据
        self.dict_train, self.dict_val, self.dict_test, self.img_h, self.img_w = self.load_Mipnerf360_data_info()
        
        self.rays_d_train, self.rays_o_train, self.radii_train, self.img_plane_train, self.cam_pts_train = self.get_rays_from_dict(self.dict_train)
        self.rays_d_val,   self.rays_o_val,   self.radii_val,   self.img_plane_val,   self.cam_pts_val   = self.get_rays_from_dict(self.dict_val)
        self.rays_d_test,  self.rays_o_test,  self.radii_test,  self.img_plane_test,  self.cam_pts_test  = self.get_rays_from_dict(self.dict_test)
        if hasattr(self, "dict_test_path"):
            self.rays_d_test_path, self.rays_o_test_path, self.radii_test_path, self.img_plane_test_path, self.cam_pts_test_path = self.get_rays_from_dict(self.dict_test_path)
        # rgbs:[100(train, val)/200(test), 640000, 3]
        self.rgbs_train, self.rgbs_val, self.rgbs_test = self.dict_train["rgbs"], self.dict_val["rgbs"], self.dict_test["rgbs"]        
        
        # print("\n")
        # print(self.rays_d_train[0, 1, :])
        # print(self.rays_o_train[0, 1, :])
        # print(self.radii_train[0, 1, :])
        # exit()

    def load_Mipnerf360_data_info(self):
        logging.info("Loading Mip-NeRF-360 datasets...")
        logging.info("Current object:{}".format(self.data_name))
        # 获取colmap生成的各种信息根目录
        self.colmap_bin_file_dir = os.path.join(Path(self.data_root), Path("sparse/0/"))
        # 图片的根目录
        if self.scale_factor is not None:
            image_folder = "images_{}".format(self.scale_factor)
        else:
            image_folder = "images"
        # 图片存储路径
        self.images_root = os.path.join(Path(self.data_root), Path(image_folder))
        # 读取bin文件中存储的信息
        # poses:[N,4,4]
        poses, names, numb_images = self.load_poses()
        # 将colmap中的位姿中心化
        center_poses, colmap2world_transform = self.transform_poses_pca(poses)
        # 读取bin文件中存储的信息
        cam_intr, cam_intr_inv = self.load_intrinsic()
        # print(cam_intr, cam_intr_inv)
        # exit()
        # 读取RGB信息[N,h*w,3]
        gt_rgbs, img_h, img_w = self.load_rgbs(names)
        all_indices = torch.arange(numb_images)
        if self.holdout_every > 0:
            val_mask = (all_indices % self.holdout_every) == 0
        else:
            val_mask = torch.zeros_like(all_indices, dtype=torch.bool)
        if val_mask.sum() == 0:
            val_mask[0] = True
        train_mask = ~val_mask
        if train_mask.sum() == 0:
            train_mask = torch.ones_like(val_mask, dtype=torch.bool)

        train_idx = all_indices[train_mask]
        val_idx = all_indices[val_mask]
        logging.info("Mip-NeRF-360 split: train={}, holdout={} (every {} frames)".format(
            train_idx.numel(), val_idx.numel(), self.holdout_every))

        # 获取渲染测试视角的位姿
        render_poses = self.generate_ellipse_path(center_poses, n_frames=self.numb_test_frames)
        render_poses = torch.from_numpy(render_poses).to(torch.float32)
        
        # print(cam_intr_inv)
        # print(render_poses)
        # exit()

        def make_dict(indices=None, poses_in=None, rgbs_in=None):
            if indices is not None:
                c2w = center_poses[indices]
                rgbs = gt_rgbs[indices]
                numb = int(indices.numel())
            else:
                c2w = poses_in
                rgbs = rgbs_in
                numb = int(poses_in.shape[0])
            return dict(rgbs=rgbs,
                        c2w=c2w,
                        intr=cam_intr.expand(numb, 3, 3),
                        intr_inv=cam_intr_inv.expand(numb, 3, 3),
                        numb=numb,
                        img_h=img_h,
                        img_w=img_w)

        # 训练的数据需求
        dict_train = make_dict(indices=train_idx)
        # 验证和基础测试都使用 mip-NeRF 360 常规 holdout 视角
        dict_val = make_dict(indices=val_idx)
        dict_test = make_dict(indices=val_idx)
        # 额外生成绕场景中心的渲染路径，没有GT，只保存预测图
        self.dict_test_path = make_dict(poses_in=render_poses, rgbs_in=None)

        return dict_train, dict_val, dict_test, img_h, img_w

    # 获取相机的内参
    def load_intrinsic(self):
        camera_info = os.path.join(Path(self.colmap_bin_file_dir), Path("cameras.bin"))
        # 打开文件
        # 注意，凡是读取过程的函数(f.read())不能够省略
        # 因为这个读取过程会移动文件中的指针，影响数据读取的位置
        with open(camera_info, 'rb') as f:
            # 获取相机和图像的信息
            # 相机数量
            num_cameras = struct.unpack('L', f.read(8))[0]
            # struct.unpack用于从2进制文件中解析成Python数据格式
            camera_id, camera_type, w, h = struct.unpack('IiLL', f.read(24))
            # 360_v2中的模型是针孔,focal,u0,v0
            # 支持的参数数量
            num_params = self.get_numb_params(camera_type)
            # Mip360数据是PinHole
            if num_params != 4:
                logging.info("MipNeRF Camera Type Error !")
            # 转换为矩阵
            fx, fy, ux, uy = struct.unpack('d' * num_params, f.read(8 * num_params))
            intr_mat = torch.tensor([[fx,  0,  ux],
                                     [0,  fy,  uy],
                                     [0,   0,   1]])
            # 生成内参，如果没有缩放因子
            if self.scale_factor is not None:
                intr_mat[:2] = intr_mat[:2]/self.scale_factor

            intr_mat_inv = intr_mat.inverse()

        return intr_mat, intr_mat_inv

    # 根据colmap中的相机参数类型，获取相机参数信息
    def get_numb_params(self, cam_type):
        if cam_type == 0 or cam_type == 'SIMPLE_PINHOLE':
            return 3
        if cam_type == 1 or cam_type == 'PINHOLE':
            return 4
        if cam_type == 2 or cam_type == 'SIMPLE_RADIAL':
            return 4
        # if cam_type == 3 or cam_type == 'RADIAL':
        #     return 5
        # if cam_type == 4 or cam_type == 'OPENCV':
        #     return 8
        #if type_ == 5 or type_ == 'OPENCV_FISHEYE':
        #    return 8
        #if type_ == 6 or type_ == 'FULL_OPENCV':
        #    return 12
        #if type_ == 7 or type_ == 'FOV':
        #    return 5
        #if type_ == 8 or type_ == 'SIMPLE_RADIAL_FISHEYE':
        #    return 4
        #if type_ == 9 or type_ == 'RADIAL_FISHEYE':
        #    return 5
        #if type_ == 10 or type_ == 'THIN_PRISM_FISHEYE':
        #    return 12

        # TODO: not supporting other camera types, currently
        raise Exception('Camera type not supported')

    # 获取相机的图片
    def load_poses(self):
        image_info = os.path.join(Path(self.colmap_bin_file_dir), Path("images.bin"))
        # 打开文件
        with open(image_info, 'rb') as f:
            # 获取图像的数量
            # struct.unpack用于从2进制文件中解析成Python数据格式
            # 'L'表示无符号长整型数据
            num_images = struct.unpack('L', f.read(8))[0]
            image_struct = struct.Struct('<I 4d 3d I')
            # 位姿缓存
            pose = []
            names = []
            # 对每一张图像进行处理
            for _ in range(num_images):
                # 读取指定大小的数据，并且移动数据读取指针
                data = image_struct.unpack(f.read(image_struct.size))
                # 获取当前图片的名称
                name = b''.join(c for c in iter(lambda: f.read(1), b'\x00')).decode()
                quaternion = (torch.tensor(data[1:5]))
                rot = self.quaternion2rot(quaternion)
                trans = torch.tensor(data[5:8]).reshape(3, 1)
                w2c = torch.cat([torch.cat([rot, trans], dim=1), torch.tensor([0,0,0,1]).reshape(1,4)], axis=0)
                pose += [w2c]
                names += [name]
                # 跳过一部分不需要的数据
                num_points2D = struct.unpack('Q', f.read(8))[0]
                f.read(num_points2D*24)

            order = sorted(range(len(names)), key=lambda idx: self.natural_sort_key(names[idx]))
            pose = [pose[idx] for idx in order]
            names = [names[idx] for idx in order]
            # 合并，取逆矩阵，变成c2w
            pose_cat = torch.stack(pose, dim=0)
            c2w_mats = torch.linalg.inv(pose_cat)
            # 将矩阵从colmap转到nerf
            poses = self.colmap_2_NeRF(c2w_mats)
        
        return poses, names, num_images

    def natural_sort_key(self, text):
        return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', text)]

    # 转换为矩阵
    # quaternion: [4]                    
    def quaternion2rot(self, quaternion):
        return torch.eye(3) + 2 * torch.tensor((
          (-quaternion[2] * quaternion[2] - quaternion[3] * quaternion[3],
            quaternion[1] * quaternion[2] - quaternion[3] * quaternion[0],
            quaternion[1] * quaternion[3] + quaternion[2] * quaternion[0]),
          ( quaternion[1] * quaternion[2] + quaternion[3] * quaternion[0],
           -quaternion[1] * quaternion[1] - quaternion[3] * quaternion[3],
            quaternion[2] * quaternion[3] - quaternion[1] * quaternion[0]),
          ( quaternion[1] * quaternion[3] - quaternion[2] * quaternion[0],
            quaternion[2] * quaternion[3] + quaternion[1] * quaternion[0],
           -quaternion[1] * quaternion[1] - quaternion[2] * quaternion[2])))

    # colmap转到nerf坐标系
    def colmap_2_NeRF(self, pose):
        pose = pose.to(torch.float32)
        pose_flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        pose_new = pose @ pose_flip

        return pose_new
    
        # 处理Blender格式的数据图片
    
    # RGBA变为RGB
    def load_rgbs(self, names):
        rgbs_list = []
        for cur_name in names:
            pth = os.path.join(Path(self.images_root), Path(cur_name))
            img = Image.open(pth)
            img = self.transform(img)
            img_h, img_w = img.shape[1], img.shape[2]
            img = img.reshape(3, -1).permute(1, 0) # (h*w, 3)
            rgbs_list += [img]
        rgbs_tensor = torch.stack(rgbs_list, 0)

        return rgbs_tensor, img_h, img_w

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

        # 对数据进行归一化，确保所有训练相机中心落在单位球内。
        # 只限制每个坐标轴到[-1, 1]会让少量相机的半径超过1，
        # 这些光线起点会被远场 contraction 处理，近场细节分辨率会被压低。
        scale_factor = 1. / torch.max(torch.linalg.norm(poses_recentered[:, :3, 3], dim=-1))
        poses_recentered[:, :3, 3] *= scale_factor
        poses_recentered[:, 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(poses_recentered.shape[0], 1)
        transform_mat = torch.diag(torch.tensor([scale_factor] * 3 + [1])) @ transform_mat
        
        return poses_recentered, transform_mat
    
    # 生成椭圆的轨迹路线，用来做前向测试和渲染
    def generate_ellipse_path(self, poses, n_frames=120, const_speed=True, z_variation=0., z_phase=0.):
        # 转为numpy,有个别函数pytorch中没有办法实现
        poses = np.array(poses)
        # 找到生成视角的中心点
        center = self.focus_point_fn(poses)
        # 计算路径中心的偏移量，将Z轴坐标设为0，这使得路径高度位于Z=0平面。
        offset = np.array([center[0], center[1], 0])
        # 计算相机位置相对于路径中心的偏移后的绝对值，并找到90%分位数的值，用于确定椭圆轴的缩放因子
        sc = np.percentile(np.abs(poses[:, :3, 3] - offset), 90, axis=0)
        # 根据缩放因子sc和中心偏移offset，确定椭圆在X和Y方向的边界值。
        low = -sc + offset
        high = sc + offset
        # 确定Z轴方向上的边界值，根据相机位置的10%和90%分位数来获取。
        z_low = np.percentile((poses[:, :3, 3]), 10, axis=0)
        z_high = np.percentile((poses[:, :3, 3]), 90, axis=0)

        # 定义一个内部函数，根据角度theta计算在椭圆路径上的位置。位置计算包括X和Y轴上的椭圆插值，以及可选的Z轴上的高度变化。
        def get_positions(theta):
            return np.stack([
                low[0] + (high - low)[0] * (np.cos(theta) * .5 + .5),
                low[1] + (high - low)[1] * (np.sin(theta) * .5 + .5),
                z_variation * (z_low[2] + (z_high - z_low)[2] *
                            (np.cos(theta + 2 * np.pi * z_phase) * .5 + .5)),
            ], -1)
        # 生成一个从0到2*pi的线性分布的角度数组，用于椭圆路径的生成。
        theta = np.linspace(0, 2. * np.pi, n_frames + 1, endpoint=True)
        # 调用get_positions函数，根据theta值计算椭圆路径上的位置。
        positions = get_positions(theta)
        # 如果要求相机运动的速度为常数，这涉及到计算相邻位置间的距离，
        # 并基于这些距离重新计算theta值，使得相机在路径上移动的速度尽可能保持一致。
        if const_speed:
            lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
            theta = self.sample_np(None, theta, np.log(lengths), n_frames + 1)
            positions = get_positions(theta)

        # 去掉重复的最后一个位置，因为起点和终点是相同的。
        positions = positions[:-1]

        # Set path's up vector to axis closest to average of input pose up vectors.
        avg_up = poses[:, :3, 1].mean(0)
        avg_up = avg_up / np.linalg.norm(avg_up)
        ind_up = np.argmax(np.abs(avg_up))
        up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])

        def normalize(x):
            """Normalization helper function."""
            return x / np.linalg.norm(x)

        def viewmatrix(lookdir, up, position):
            """Construct lookat view matrix."""
            vec2 = normalize(lookdir)
            vec0 = normalize(np.cross(up, vec2))
            vec1 = normalize(np.cross(vec2, vec0))
            m = np.stack([vec0, vec1, vec2, position], axis=1)
            return m
        
        # print(np.stack([viewmatrix(p - center, up, p) for p in positions]))
        # exit()

        return np.stack([viewmatrix(p - center, up, p) for p in positions])

    # 计算所有相机位姿中，所有焦点轴（即每个相机位姿的朝向）最接近相交的点。
    def focus_point_fn(self, poses):
        # R和T矩阵
        directions, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
        m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
        mt_m = np.transpose(m, [0, 2, 1]) @ m
        focus_pt = np.linalg.inv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]
        return focus_pt

    def sample_np(self, rand,
                t,
                w_logits,
                num_samples,
                single_jitter=False,
                deterministic_center=False):
        """
        numpy version of sample()
    """
        eps = np.finfo(np.float32).eps

        # Draw uniform samples.
        if not rand:
            if deterministic_center:
                pad = 1 / (2 * num_samples)
                u = np.linspace(pad, 1. - pad - eps, num_samples)
            else:
                u = np.linspace(0, 1. - eps, num_samples)
            u = np.broadcast_to(u, t.shape[:-1] + (num_samples,))
        else:
            # `u` is in [0, 1) --- it can be zero, but it can never be 1.
            u_max = eps + (1 - eps) / num_samples
            max_jitter = (1 - u_max) / (num_samples - 1) - eps
            d = 1 if single_jitter else num_samples
            u = np.linspace(0, 1 - u_max, num_samples) + \
                np.random.rand(*t.shape[:-1], d) * max_jitter

        return self.invert_cdf_np(u, t, w_logits)

    def invert_cdf_np(self, u, t, w_logits):
        """Invert the CDF defined by (t, w) at the points specified by u in [0, 1)."""
        # Compute the PDF and CDF for each weight vector.
        w = np.exp(w_logits) / np.exp(w_logits).sum(axis=-1, keepdims=True)
        cw = np.minimum(1, np.cumsum(w[..., :-1], axis=-1))
        shape = cw.shape[:-1] + (1,)
        # Ensure that the CDF starts with exactly 0 and ends with exactly 1.
        cw0 = np.concatenate([np.zeros(shape), cw,
                            np.ones(shape)], axis=-1)
        # Interpolate into the inverse CDF.
        interp_fn = np.interp
        t_new = interp_fn(u, cw0, t)
        return t_new

    # 将格式的图片数据包变成采样光线
    def get_rays_from_dict(self, colmap_dict):
        # 图片的尺寸
        img_h, img_w = colmap_dict["img_h"], colmap_dict["img_w"]
        img_numb = colmap_dict["numb"]
        intr_inv = colmap_dict["intr_inv"]
        c2w_pose = colmap_dict["c2w"]
        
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
        
        # 从Opencv转换到OpenGL
        filp_cam_cord = self.opencv2opengl(cam_cord)
        filp_cam_cord_dx = self.opencv2opengl(cam_cord_dx)
        filp_cam_cord_dy = self.opencv2opengl(cam_cord_dy)

        # 增广矩阵
        # [100, 800X800, 4]
        cam_cord_hom = self.cam2hom(filp_cam_cord)
        cam_orig_hom = self.cam2hom(cam_orig)
        cam_cord_dx_hom = self.cam2hom(filp_cam_cord_dx)
        cam_cord_dy_hom = self.cam2hom(filp_cam_cord_dy)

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

        # torch.save(rays_d, 'mip_rays_d.pt')
        # print(rays_d.shape)
        # exit()

        # 图像坐标系中,像素的坐标,对应的Z轴等于1
        img_plane = cam_cord[..., :2]        

        return rays_d, rays_o, radii, img_plane, filp_cam_cord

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

    # 将opencv转opengl
    def opencv2opengl(self, cam_cord):
        filp_mat = torch.diag(torch.tensor([1., -1., -1.]))
        filp_cam_cord = cam_cord @ filp_mat
        return filp_cam_cord


if __name__ == "__main__":
    data_root = "/home/A_DataSets/360_v2"
    data_name = "bicycle"
    dataset = Mipnerf360(data_root, data_name, data_near=0.2, data_far=100000, scale_factor=4)
