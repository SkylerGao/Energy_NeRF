import torch
import math
import logging
import torch.nn as nn
import torch.nn.functional as F
import prettytable as pt
from torch_scatter import segment_coo


class Loss_function():
    def __init__(self, sys_param):
        self.sys_param = sys_param
        self.data_type = self.sys_param['data_type']
        self.rgb_mult  = self.sys_param["rgb_mult"]
        self.intr_mult = self.sys_param["intr_mult"]
        self.dist_mult = self.sys_param["dist_mult"]
        self.hash_mult = self.sys_param["hash_mult"]
        self.coarse_rgb_mult = float(self.sys_param.get("coarse_rgb_mult", 0.0))
        self.opacity_mult = float(self.sys_param.get("opacity_mult", 0.0))
        self.weight_entropy_mult = float(self.sys_param.get("weight_entropy_mult", 0.0))
        self.dist_start_step = int(self.sys_param.get("dist_start_step", 0))
        self.opacity_start_step = int(self.sys_param.get("opacity_start_step", 0))
        self.weight_entropy_start_step = int(self.sys_param.get("weight_entropy_start_step", 0))
    
    # 计算损失
    def forward(self, results, cur_step, tblogger):
        # rgb损失
        self.loss_rgb = self.get_rgbs_loss(results)
        if self.coarse_rgb_mult > 0.0 and "coarse_pd_rgbs" in results and "gt_rgbs" in results:
            self.loss_coarse_rgb = F.mse_loss(results["coarse_pd_rgbs"], results["gt_rgbs"])
        else:
            self.loss_coarse_rgb = self.loss_rgb * 0.0

        # Distortion loss（抑制 floater / 厚雾）
        if ("dist_weights" in results) and ("dist_ray_id" in results) and ("dist_z_vals" in results):
            self.loss_dist = self.get_distortion_loss_sparse(results)
        else:
            self.loss_dist = self.loss_rgb * 0.0

        if self.opacity_mult > 0.0 and "opacity" in results:
            self.loss_opacity = ((1.0 - results["opacity"]) ** 2).mean()
        else:
            self.loss_opacity = self.loss_rgb * 0.0

        if self.weight_entropy_mult > 0.0 and ("dist_weights" in results) and ("dist_ray_id" in results):
            self.loss_weight_entropy = self.get_weight_entropy_loss(results)
        else:
            self.loss_weight_entropy = self.loss_rgb * 0.0

        # 总损失：RGB + Distortion + 可选不透明度约束。
        dist_mult = self.dist_mult if cur_step >= self.dist_start_step else 0.0
        opacity_mult = self.opacity_mult if cur_step >= self.opacity_start_step else 0.0
        weight_entropy_mult = self.weight_entropy_mult if cur_step >= self.weight_entropy_start_step else 0.0
        self.loss_final = (self.rgb_mult * self.loss_rgb +
                           self.coarse_rgb_mult * self.loss_coarse_rgb +
                           dist_mult * self.loss_dist +
                           opacity_mult * self.loss_opacity +
                           weight_entropy_mult * self.loss_weight_entropy)
             
        # # 正则项损失，约束floater
        # self.loss_dist = self.get_distortion_loss(results)
        # # 这个不知道啥损失
        # self.loss_hash = self.get_hash_decay_loss(results)
        # # 总损失
        # self.loss_final = self.rgb_mult*self.loss_rgb + self.intr_mult*self.loss_inter +\
        #              self.dist_mult*self.loss_dist + self.hash_mult*self.loss_hash
        
        if tblogger is not None:
            tblogger.add_scalar("Loss/RGB", self.loss_rgb, cur_step)
            tblogger.add_scalar("Loss/CoarseRGB", self.loss_coarse_rgb, cur_step)
            tblogger.add_scalar("Loss/Distortion", self.loss_dist, cur_step)
            tblogger.add_scalar("Loss/Opacity", self.loss_opacity, cur_step)
            tblogger.add_scalar("Loss/WeightEntropy", self.loss_weight_entropy, cur_step)
            tblogger.add_scalar("Loss/Total", self.loss_final, cur_step)
                
        return self.loss_final

    # MC-NeRF2-360的计算损失
    def forward_mc2_360(self, results, cur_step, tblogger, use_reproj=True):           
        self.loss_rgb = self.get_rgbs_loss_mc360(results)
        # 正则项损失，约束floater
        self.loss_dist = self.get_distortion_loss(results)
        # 这个不知道啥损失
        self.loss_hash = self.get_hash_decay_loss(results)
        # 重投影损失
        self.loss_reproj = self.get_reprojection_loss(results)

        if torch.isnan(self.loss_rgb).any():
            print("RGB_loss Nan !")
            exit()

        if torch.isnan(self.loss_inter).any():
            print("INTR_loss Nan !")
            exit()

        if torch.isnan(self.loss_dist).any():
            print("DICT_loss Nan !")
            exit()

        if torch.isnan(self.loss_hash).any():
            print("HASH_loss Nan !")
            exit()

        # 总损失
        self.loss_final = self.rgb_mult*self.loss_rgb + self.intr_mult*self.loss_inter +\
                     self.dist_mult*self.loss_dist + self.hash_mult*self.loss_hash
        
        if use_reproj:
            self.loss_final += self.loss_reproj

        if tblogger is not None:
            # tblogger.add_scalar("CAMERA/Dist_Reproject", loss_reproj, cur_step)
            tblogger.add_scalar("RENDER/RGB_Loss", self.loss_rgb, cur_step)
            tblogger.add_scalar("RENDER/RGB_Sigma", self.loss_inter, cur_step)
            tblogger.add_scalar("RENDER/RGB_Dist", self.loss_dist, cur_step)
            tblogger.add_scalar("RENDER/RGB_Hash", self.loss_hash, cur_step)

        return self.loss_final

    # 获取RGB像素训练损失
    def get_rgbs_loss_mc360(self, inputs_results):
        # 获取需要的输出
        mask = inputs_results["rgbs_mask"]
        gt_rgbs = inputs_results["gt_rgbs"][mask]
        pd_rgbs = inputs_results["pd_rgbs"][mask]
        
        return F.mse_loss(pd_rgbs, gt_rgbs)

    # 获取RGB像素训练损失
    def get_rgbs_loss(self, inputs_results):
        # 获取需要的输出
        gt_rgbs = inputs_results["gt_rgbs"]
        pd_rgbs = inputs_results["pd_rgbs"]
        
        return F.mse_loss(pd_rgbs, gt_rgbs)

    def get_reprojection_loss(self, inputs_results):
        gt_pts = inputs_results["gt_pts"]
        pd_pts = inputs_results["pd_pts"]     

        return F.mse_loss(pd_pts, gt_pts)


    # mipnerf中，解决漂浮物时候的损失函数，对应mipnerf中的公式14和公式15
    # 公式14是积分形式，代码中用的是15，离散形式
    # 具体为啥这么算，见：
    # https://www.bilibili.com/video/BV1fw411v7Ey/?spm_id_from=333.337.search-card.all.click&vd_source=9c55392a9dd741a38b6c6329cbe3b1eb
    # 视频中42分钟开始的视频
    def get_distortion_loss(self, inputs_results):
        # 获取nerf阶段的采样点和权重
        nerf_weights = inputs_results["nerf_weights"]
        # [6000, 1, 1, 33]
        nerf_sdist = inputs_results["nerf_sdist"]
        # 获取采样点的中点坐标
        nerf_sdist_intervals = (nerf_sdist[..., 1:] + nerf_sdist[..., :-1]) / 2
        # 计算每个采样点与其他所有采样点见的距离
        sdist_all = torch.abs(nerf_sdist_intervals[..., :, None] - nerf_sdist_intervals[..., None, :])
        # 损失函数15的第一个部分
        loss_part1 = torch.sum(nerf_weights * torch.sum(nerf_weights[..., None, :] * sdist_all, dim=-1), dim=-1)
        # 损失函数15的第二个部分
        loss_part2 = torch.sum(nerf_weights ** 2 * (nerf_sdist[..., 1:] - nerf_sdist[..., :-1]), dim=-1) / 3
        # 两项相加
        loss_value = loss_part1.abs() + loss_part2.abs()
        
        return loss_value.mean()

    def get_distortion_loss_sparse(self, inputs_results):
        """Distortion loss for sparse samples (ray_id, z_vals, weights).
        O(N) implementation assuming samples are ordered by ray_id then increasing depth.
        """
        w = inputs_results["dist_weights"].view(-1)
        ray_id = inputs_results["dist_ray_id"].view(-1).long()
        t = inputs_results["dist_z_vals"].view(-1).to(dtype=w.dtype)
        nrays = int(inputs_results["dist_nrays"])
        if w.numel() == 0 or nrays == 0:
            return w.sum() * 0.0

        dt = inputs_results["dist_dt"]
        if torch.is_tensor(dt):
            dt = dt.view(-1).to(device=w.device, dtype=w.dtype)
        else:
            dt = torch.full_like(w, float(dt))

        # Per-ray totals
        tot_w = segment_coo(w, ray_id, out=torch.zeros([nrays], device=w.device, dtype=w.dtype), reduce='sum')
        tot_wt = segment_coo(w * t, ray_id, out=torch.zeros([nrays], device=w.device, dtype=w.dtype), reduce='sum')

        N = w.shape[0]
        starts = torch.ones((N,), device=w.device, dtype=torch.bool)
        if N > 1:
            starts[1:] = ray_id[1:] != ray_id[:-1]
        seg = torch.cumsum(starts.to(torch.int64), dim=0) - 1
        start_pos = torch.nonzero(starts, as_tuple=False).view(-1)

        # Global prefix sums
        cW = torch.cumsum(w, dim=0)
        cWt = torch.cumsum(w * t, dim=0)

        preW = torch.zeros((start_pos.numel(),), device=w.device, dtype=w.dtype)
        preWt = torch.zeros((start_pos.numel(),), device=w.device, dtype=w.dtype)
        if start_pos.numel() > 1:
            preW[1:] = cW[start_pos[1:] - 1]
            preWt[1:] = cWt[start_pos[1:] - 1]
        baseW = preW[seg]
        baseWt = preWt[seg]

        prefW = cW - baseW
        prefWt = cWt - baseWt

        tw = tot_w[ray_id]
        twt = tot_wt[ray_id]
        sufW = tw - prefW
        sufWt = twt - prefWt

        first = (w * w) * (dt / 3.0)
        second = 2.0 * w * (sufWt - t * sufW)

        return (first + second).sum() / float(nrays)

    def get_weight_entropy_loss(self, inputs_results):
        w = inputs_results["dist_weights"].view(-1)
        ray_id = inputs_results["dist_ray_id"].view(-1).long()
        nrays = int(inputs_results["dist_nrays"])
        if w.numel() == 0 or nrays == 0:
            return w.sum() * 0.0

        tot_w = segment_coo(w, ray_id, out=torch.zeros([nrays], device=w.device, dtype=w.dtype), reduce='sum')
        valid = tot_w[ray_id] > 1e-6
        if valid.sum() == 0:
            return w.sum() * 0.0

        p = w[valid] / tot_w[ray_id[valid]].clamp_min(1e-6)
        entropy = -p * torch.log(p.clamp_min(1e-8))
        per_ray = segment_coo(entropy, ray_id[valid],
                              out=torch.zeros([nrays], device=w.device, dtype=w.dtype),
                              reduce='sum')
        return per_ray.mean()
    
    # 暂时不知道啥损失，先算
    def get_hash_decay_loss(self, inputs_results):
        encoder_param = inputs_results["enc_embds"]
        encoder_idx = inputs_results["enc_idx"]
        loss_value = 0
        for i in range(len(encoder_param)):
            cur_idx = encoder_idx[i]
            cur_param = encoder_param[i]
            loss_hash_decay = segment_coo(cur_param**2, cur_idx,
                                torch.zeros(cur_idx.max() + 1, cur_param.shape[-1], device=cur_param.device),
                                reduce='mean').mean()
            loss_value += loss_hash_decay
        return loss_value

    def blur_step_function(self, nerf_sdist, nerf_w_norm, pulse_width):
        # 按照宽度向两边扩张采样边界, 采样点数量扩大为2倍
        nerf_sdist_bound_expand, sort_idx = torch.sort(torch.cat([nerf_sdist - pulse_width, nerf_sdist + pulse_width], dim=-1))
        # 计算每一个相邻采样点权重的差分增量(变化量)
        nerf_weights_expd1 = torch.cat([nerf_w_norm, torch.zeros_like(nerf_w_norm[..., :1])], dim=-1)
        nerf_weights_expd2 = torch.cat([torch.zeros_like(nerf_w_norm[..., :1]), nerf_w_norm], dim=-1)
        nerf_weights_diff = nerf_weights_expd1 - nerf_weights_expd2
        # 计算归一化的变化量(变化率)，保证在不同的模糊半径下(pulse_width)，都能够统一的表示变化率
        nerf_weights_radio = nerf_weights_diff / (2*pulse_width)
        # 合并正负变化率
        nerf_weights_radio_double = torch.cat([nerf_weights_radio, -nerf_weights_radio], dim=-1)
        # 按照之前扩张排序对变化率排序进行调整，保证一一对应
        nerf_weights_radio_double_sort = nerf_weights_radio_double.take_along_dim(sort_idx[..., :-1], dim=-1)
        # 计算所有采样点相对于前一个采样点的距离
        expd_sdist_to_start = nerf_sdist_bound_expand[..., 1:] - nerf_sdist_bound_expand[..., :-1]
        # 计算所有采样点相对于第一个采样点的权重变化率
        expd_radio_to_start = torch.cumsum(nerf_weights_radio_double_sort, dim=-1)
        # 将上面两者相乘，摆脱归一化
        # 说明：在第33行代码里除以了2r，得到的是归一化数据，这里再乘回去，变成非归一化
        # 也是通过这个步骤，将原来的变化率扩展到了整条光线上，实现平滑过程
        recover_weights_diff = expd_sdist_to_start * expd_radio_to_start
        # 再累加，从权重差分变成权重
        recover_weights = torch.cumsum(recover_weights_diff, dim=-1).clamp_min(0)
        blur_weights = torch.cat([torch.zeros_like(recover_weights[..., :1]), recover_weights], dim=-1)

        return nerf_sdist_bound_expand, blur_weights

    def sorted_interp_quad(self, x, xp, fpdf, fcdf):
        """interp in quadratic"""

        # Identify the location in `xp` that corresponds to each `x`.
        # The final `True` index in `mask` is the start of the matching interval.
        mask = x[..., None, :] >= xp[..., :, None]

        def find_interval(x, return_idx=False):
            # Grab the value where `mask` switches from True to False, and vice versa.
            # This approach takes advantage of the fact that `x` is sorted.
            x0, x0_idx = torch.max(torch.where(mask, x[..., None], x[..., :1, None]), -2)
            x1, x1_idx = torch.min(torch.where(~mask, x[..., None], x[..., -1:, None]), -2)
            if return_idx:
                return x0, x1, x0_idx, x1_idx
            return x0, x1

        fcdf0, fcdf1, fcdf0_idx, fcdf1_idx = find_interval(fcdf, return_idx=True)
        fpdf0 = fpdf.take_along_dim(fcdf0_idx, dim=-1)
        fpdf1 = fpdf.take_along_dim(fcdf1_idx, dim=-1)
        xp0, xp1 = find_interval(xp)

        offset = torch.clip(torch.nan_to_num((x - xp0) / (xp1 - xp0), 0), 0, 1)
        ret = fcdf0 + (x - xp0) * (fpdf0 + fpdf1 * offset + fpdf0 * (1 - offset)) / 2
        return ret
    
    # 展示训练的参数和损失
    def show_estimate_param(self, epoch, use_reproj):
        if (self.data_type == 'MCnerf2') or (self.data_type == 'Distortion360'):
            # 训练阶段损失表格
            self.table = pt.PrettyTable(['EPOCH', 'LOSS_FINAL', 'LOSS_RGB', 'LOSS_HASH','LOSS_DIST',\
                                        'LOSS_INTR', 'LOSS_REPROJ', 'USE_REPROJ'])
            self.table.add_row([int(epoch), round(float(self.loss_final), 4),\
                                            round(float(self.loss_rgb), 4),\
                                            round(float(self.loss_hash), 4),\
                                            round(float(self.loss_dist), 4),\
                                            round(float(self.loss_inter), 4),\
                                            round(float(self.loss_reproj), 4),\
                                            use_reproj,])
        else:
            # 训练阶段损失表格
            self.table = pt.PrettyTable(['EPOCH', 'LOSS_FINAL', 'LOSS_RGB', 'LOSS_HASH','LOSS_DIST',\
                                        'LOSS_INTR'])            
            self.table.add_row([int(epoch), round(float(self.loss_final), 4),\
                                            round(float(self.loss_rgb), 4),\
                                            round(float(self.loss_hash), 4),\
                                            round(float(self.loss_dist), 4),\
                                            round(float(self.loss_inter), 4),])        
        print("\n", self.table)

# 能量分解
class Energy_SVD(object):
    def __init__(self, system_info, gt_images):
        # 读取系统参数
        self.system_info = system_info
        # 设备
        self.device = self.system_info["device_type"]
        # svd开始和终止的百分比
        self.svd_st = self.system_info['svd_st']
        self.svd_ed = self.system_info['svd_ed']
        self.svd_fh = self.system_info['svd_fh']
        # 真值图片数据 [B, 3, H, W]
        self.gt_images = gt_images.to(self.device)
        self.img_h, self.img_w = self.gt_images.shape[2], self.gt_images.shape[3]
        # 需要保持的前N个等级
        self.keep_lv = 1
        # 需要渐进学习的top_k能量等级sdddddd
        # self.top_lv = 300
        self.top_lv = 15
        # log模式下的一些超参数，控制Log曲线的陡峭和增长程度
        self.log_x_s = 0.5
        self.log_x_e = 255.0
        # log数值
        self.log_min = math.log10(self.log_x_s)
        self.log_max = math.log10(self.log_x_e)
        #  进行图像的SVD分解，拆分成三个部分
        self.bU_all, self.bS_all, self.bVt_all = self.svd_decompose()
        # print(self.bS_all, self.bS_all.shape, "Dsdsd")
        # exit()
        
        # bs_cat = self.bS_all.mean(dim=1)
        # print((bs_cat[1,:-1] - bs_cat[1,1:])[:10])
        # print((bs_cat[2,:-1] - bs_cat[2,1:])[:10])
        # print((bs_cat[3,:-1] - bs_cat[3,1:])[:10])
        # print((bs_cat[4,:-1] - bs_cat[4,1:])[:10])
        # exit()
        
    # 计算SVD分解
    # gt_images: [B, 3, h, w]
    def svd_decompose(self):
        # bU: [B, 3, H, W]
        # bS: [B, 3, H]
        # bVt: [B, 3, H, W]
        bU, bS, bVt = torch.linalg.svd(self.gt_images, full_matrices=False)
        
        return bU, bS, bVt

    # 根据step_r生成权重, mode有两种，cos和log
    # keep_lv, range_lv int整数
    def generate_radio_weights(self, step_r, keep_lv, range_lv, mode="cos"):
        # svd其实和终止的百分比
        alpha = torch.tensor((step_r-self.svd_st)/(self.svd_ed-self.svd_st), device=self.device) * range_lv
        # 等级
        rank_main = torch.arange(range_lv, dtype=torch.float32, device=self.device)
        # [range_k]
        main_w = ((1-(alpha-rank_main).clamp_(min=0,max=1).mul_(math.pi).cos_())/2)
        # 奇异值的总数量最多和短边一直
        cat_w = torch.zeros([min(self.img_h, self.img_w)], device=self.device)
        # 保留指定等级的lv
        cat_w[:keep_lv] = 1.0

        # lv1-lvn
        cat_w[keep_lv:(range_lv + keep_lv)] = main_w

        noise_w = (step_r - self.svd_ed) / (self.svd_fh - self.svd_ed)
        log_noise_inx = noise_w * (self.log_x_e - self.log_x_s) + self.log_x_s
        log_noise_w = torch.log10(torch.tensor([log_noise_inx], device=self.device))
        noise_w = (log_noise_w - self.log_min) / (self.log_max - self.log_min)
        
        # 如果增量阶段已过
        if cat_w.sum() >= (range_lv + keep_lv):
            mask_noise = torch.ones([self.img_h - range_lv - keep_lv], device=self.device)
            mask_noise = mask_noise * noise_w
            cat_w[(range_lv + keep_lv):] = mask_noise.clamp(min=0,max=1)
        
        # [min(img_h, img_w)]
        return cat_w
    
    # 生成控制图像
    def energy_control_images(self, step_r):
        # 计算当前的能量等级权重
        # [min(img_h, img_w)]
        energy_weights = self.generate_radio_weights(step_r, self.keep_lv, self.top_lv, mode="cos")
        # 恢复成分 [H]
        w_bU  = self.bU_all  * energy_weights[None, None, None, :]
        w_bS  = self.bS_all  * energy_weights[None, None]
        w_bVt = self.bVt_all * energy_weights[None, None, :, None]
        # 真值图像
        # [N, 3, H, W]
        control_images = w_bU @ torch.diag_embed(w_bS) @ w_bVt
        control_images = control_images.clamp(min=0.0, max=1.0)
        # # [N, 3, H, W]
        # control_images = control_images.reshape(2, 3, -1).permute(0, 2, 1ff)

        return control_images

    # 计算拐点能量等级
    def estimate_Energy_level(delta_rot_deg, delta_trans, img_scale=1.0):
        """
        delta_rot_deg: 最大旋转误差（degree）
        delta_trans: 最大平移误差（单位长度）
        img_scale: 图像尺度（比如 1 或 255）
        """
        # 旋转转弧度
        delta_rot = delta_rot_deg * math.pi / 180.0
        
        # 经验组合（可以调权重）
        E = img_scale * (delta_rot + delta_trans)
        
        return E


class Synthetic_Energy_SVD(object):
    def __init__(self, system_info, gt_rgbs):
        self.system_info = system_info
        self.train_device = self.system_info["device_type"]
        self.svd_device = torch.device(str(self.system_info.get("svd_device", "cpu")))
        if self.svd_device.type == "cuda" and not torch.cuda.is_available():
            logging.info("SVD device cuda is unavailable, fallback to cpu.")
            self.svd_device = torch.device("cpu")

        self.svd_st = float(self.system_info.get("svd_st", 0.0))
        self.svd_ed = float(self.system_info.get("svd_ed", 0.5))
        self.svd_fh = float(self.system_info.get("svd_fh", 0.8))
        self.keep_lv = max(0, int(self.system_info.get("svd_keep_lv", 1)))
        self.top_lv = max(0, int(self.system_info.get("svd_top_lv", 15)))
        self.log_x_s = float(self.system_info.get("svd_log_x_s", 0.5))
        self.log_x_e = float(self.system_info.get("svd_log_x_e", 255.0))
        self.log_min = math.log10(max(self.log_x_s, 1e-6))
        self.log_max = math.log10(max(self.log_x_e, self.log_x_s + 1e-6))

        self.img_h = int(self.system_info["image_h"])
        self.img_w = int(self.system_info["image_w"])
        gt_images = gt_rgbs.reshape(-1, self.img_h, self.img_w, 3).permute(0, 3, 1, 2).contiguous()
        self.rank_numb = min(self.img_h, self.img_w)
        self.keep_lv = min(self.keep_lv, self.rank_numb)
        self.top_lv = min(self.top_lv, max(0, self.rank_numb - self.keep_lv))
        logging.info("Building Synthetic SVD supervision: images={}, size={}x{}, device={}, keep_lv={}, top_lv={}".format(
            gt_images.shape[0], self.img_h, self.img_w, self.svd_device, self.keep_lv, self.top_lv))
        self.bU_all, self.bS_all, self.bVt_all = self.svd_decompose(gt_images)

    def svd_decompose(self, gt_images):
        u_list, s_list, vt_list = [], [], []
        gt_images = gt_images.to("cpu")
        for img_idx in range(gt_images.shape[0]):
            cur_u, cur_s, cur_vt = [], [], []
            for channel_idx in range(gt_images.shape[1]):
                cur_image = gt_images[img_idx, channel_idx].to(self.svd_device)
                u, s, vt = torch.linalg.svd(cur_image, full_matrices=False)
                cur_u.append(u.to("cpu"))
                cur_s.append(s.to("cpu"))
                cur_vt.append(vt.to("cpu"))
            u_list.append(torch.stack(cur_u, dim=0))
            s_list.append(torch.stack(cur_s, dim=0))
            vt_list.append(torch.stack(cur_vt, dim=0))
        return torch.stack(u_list, dim=0), torch.stack(s_list, dim=0), torch.stack(vt_list, dim=0)

    def generate_radio_weights(self, step_r):
        step_r = float(max(0.0, min(1.0, step_r)))
        weights = torch.zeros(self.rank_numb, dtype=torch.float32)
        if self.keep_lv > 0:
            weights[:self.keep_lv] = 1.0

        if self.top_lv > 0:
            denom = max(self.svd_ed - self.svd_st, 1e-6)
            alpha = ((step_r - self.svd_st) / denom) * self.top_lv
            rank_main = torch.arange(self.top_lv, dtype=torch.float32)
            main_w = (1.0 - (alpha - rank_main).clamp(min=0, max=1).mul(math.pi).cos()) / 2.0
            weights[self.keep_lv:self.keep_lv + self.top_lv] = main_w

        rest_start = self.keep_lv + self.top_lv
        if rest_start < self.rank_numb and weights[:rest_start].sum() >= rest_start:
            denom = max(self.svd_fh - self.svd_ed, 1e-6)
            noise_w = (step_r - self.svd_ed) / denom
            log_noise_inx = noise_w * (self.log_x_e - self.log_x_s) + self.log_x_s
            log_noise_inx = max(log_noise_inx, 1e-6)
            log_noise_w = math.log10(log_noise_inx)
            noise_w = (log_noise_w - self.log_min) / max(self.log_max - self.log_min, 1e-6)
            weights[rest_start:] = float(max(0.0, min(1.0, noise_w)))
        return weights.clamp(0.0, 1.0)

    def sample_rgbs(self, image_ids, pixel_ids, step_r, out_device):
        image_ids = image_ids.detach().long().cpu()
        pixel_ids = pixel_ids.detach().long().cpu()
        valid = (image_ids >= 0) & (image_ids < self.bS_all.shape[0])
        pixel_ids = pixel_ids.clamp(0, self.img_h * self.img_w - 1)
        rows = torch.div(pixel_ids, self.img_w, rounding_mode="floor")
        cols = pixel_ids.remainder(self.img_w)

        out = torch.zeros((image_ids.shape[0], 3), dtype=torch.float32)
        if valid.any():
            weights = self.generate_radio_weights(step_r)
            ids = image_ids[valid]
            valid_rows = rows[valid]
            valid_cols = cols[valid]
            for channel_idx in range(3):
                u = self.bU_all[ids, channel_idx, valid_rows, :]
                s = self.bS_all[ids, channel_idx, :]
                vt = self.bVt_all[ids, channel_idx, :, valid_cols]
                out[valid, channel_idx] = (u * s * vt * weights[None, :]).sum(dim=-1)
        return out.clamp(0.0, 1.0).to(out_device)

    def control_image(self, gt_image, step_r):
        gt_image = gt_image.detach().to("cpu").float()
        if gt_image.dim() != 3:
            raise ValueError("gt_image must be [3, H, W] or [H, W, 3].")
        if gt_image.shape[0] != 3 and gt_image.shape[-1] == 3:
            gt_image = gt_image.permute(2, 0, 1).contiguous()

        rank_numb = min(gt_image.shape[-2], gt_image.shape[-1])
        base_weights = self.generate_radio_weights(step_r)
        if base_weights.shape[0] != rank_numb:
            weights = torch.zeros(rank_numb, dtype=torch.float32)
            copy_numb = min(rank_numb, base_weights.shape[0])
            weights[:copy_numb] = base_weights[:copy_numb]
            if rank_numb > base_weights.shape[0] and base_weights.numel() > 0:
                weights[base_weights.shape[0]:] = base_weights[-1]
        else:
            weights = base_weights

        control_channels = []
        for channel_idx in range(3):
            cur_image = gt_image[channel_idx].to(self.svd_device)
            u, s, vt = torch.linalg.svd(cur_image, full_matrices=False)
            cur_weights = weights.to(self.svd_device)
            channel = (u * (s * cur_weights)[None, :]) @ vt
            control_channels.append(channel.to("cpu"))
        return torch.stack(control_channels, dim=0).clamp(0.0, 1.0)
