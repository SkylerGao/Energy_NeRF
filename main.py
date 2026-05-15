import argparse
import logging
import torch
import random
import setproctitle
import torch.distributed as dist

import numpy as np 
import torch.nn as nn

from pathlib import Path
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel
from B_utils import Tensorboard_config
from A_config_files import Load_config
from B_dataset import Data_set, Data_loader
from B_utils import get_rank
from B_model import ENRF, ENRF_2D
from B_model import Loss_function
from B_model import Create_optimizer, RAdam
from B_model import Energy_SVD
from torch.utils.tensorboard import SummaryWriter


class Model_Engine(object):
    def __init__(self, sys_param):
        self.sys_param = sys_param
        self.mode_numb = sys_param["mode"]
        self.device = self.sys_param["device_type"]
        self.data_type = self.sys_param['data_type']
        self.data_root = self.sys_param["data_root"]
        # dataset initialize 
        self.dataset = Data_set(self.sys_param)
        # 损失函数的各项参数, 2D对齐模式是另外一套数据体系
        if self.mode_numb != 2:
            self.total_epoch = self.sys_param["epoch"]
            self.sys_param = self.dataset.update_system_param
            self.val_every = max(1, int(self.sys_param.get("val_every", 1)))
            self.save_every = int(self.sys_param.get("save_every", 1))
            self.save_last = bool(self.sys_param.get("save_last", True))
            self.save_best = bool(self.sys_param.get("save_best", False))
            self.best_psnr = -float("inf")
            self.loader = Data_loader(self.dataset, self.sys_param)
            # 损失函数
            self.loss_func = Loss_function(self.sys_param)
            # loading model
            self.cur_model = ENRF(self.sys_param).to(self.device)
            self.train_model_ref = self.cur_model
            if self.sys_param.get("distributed", False):
                self.train_model_ref = DistributedDataParallel(
                    self.cur_model,
                    device_ids=[self.sys_param["gpu"]],
                    output_device=self.sys_param["gpu"],
                    find_unused_parameters=False)
            # tensorboard initialize
            self.tblogger = Tensorboard_config(self.sys_param).tblogger           
            # 优化器定义
            self.opti_engine = Create_optimizer(self.sys_param)
            self.optimizer, self.lr_fn = self.opti_engine.get_optimizer(self.train_model_ref)
            # self.optimizer = RAdam(self.cur_model.parameters(), lr=0.001)
        else:
            self.align_type = self.sys_param['align_type']
            self.total_step = self.sys_param['align_total_step']
            self.align_lr   = self.sys_param['align_lr']
            self.save_step  = self.sys_param['save_step_2D']
            self.calib_pts  = self.sys_param['calib_pts']
            # 单应对齐
            if self.align_type == "R":
                self.mode_alignment = ENRF_2D(self.sys_param, self.dataset).to(self.device)
            else:
                logging.info("Unsupport Alignment Type !!")

    def forward(self):
        if self.mode_numb == 0:
            self.train_model()
        elif self.mode_numb == 1:
            self.test_model()
        else:
            self.alignment_model()

    def train_model(self):
        train_loader = self.loader.dataloader["Shuffle_loader"]
        # 训练进度计数器
        cur_step = 0
        each_epoch_step = len(train_loader)
        total_step = self.total_epoch*each_epoch_step
        # 开始训练
        for epoch in range(self.total_epoch):
            with tqdm(total = each_epoch_step, 
                      desc='EPOCH:{}'.format(epoch),
                      bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', 
                      ncols=100,
                      disable=bool(self.sys_param.get("quiet", False))) as bar:

                running_loss = 0 
                should_show = False

                for step, data in enumerate(train_loader):
                    cur_ratio = cur_step/total_step
                    self.optimizer.zero_grad()
                    # 计算输出
                    outputs = self.train_model_ref(data, epoch, cur_step, should_show)
                    # 计算损失函数
                    loss_final = self.loss_func.forward(outputs, cur_step, self.tblogger)
                    loss_final.backward()

                    # 处理一下梯度，有可能为nan
                    for param in self.cur_model.parameters():
                        param.grad.nan_to_num_()
                        
                    # 更新优化器相关参数
                    self.optimizer.step()         
                    self.opti_engine.update_params(cur_step)

                    running_loss += loss_final.item()
                    ave_loss = running_loss/(step + 1)
                    cur_step += 1
                    
                    bar.set_postfix_str('Loss:{:^7.9f}, LR:{:^7.9f}'.format(ave_loss, self.optimizer.param_groups[0]['lr']))
                    bar.update()
                    
                    should_show = False

                psnr_scores = None
                should_validate = ((epoch + 1) % self.val_every == 0) or (epoch == self.total_epoch - 1)
                if self.sys_param.get("distributed", False):
                    dist.barrier()
                if should_validate and get_rank() == 0:
                    psnr_scores, _, _ = self.cur_model.render_image(self.dataset.iter_val, cur_ratio, epoch, self.mode_numb, idx=0)
                    psnr_scores = float(psnr_scores)
                    if self.tblogger is not None:
                        self.tblogger.add_scalar("Metric/PSNR", psnr_scores, epoch)

                is_last_epoch = epoch == self.total_epoch - 1
                should_save = (self.save_every > 0 and ((epoch + 1) % self.save_every == 0)) or (self.save_last and is_last_epoch)
                should_save_best = self.save_best and psnr_scores is not None and psnr_scores > self.best_psnr
                if should_save_best:
                    self.best_psnr = psnr_scores

                if get_rank() == 0 and (should_save or should_save_best):
                    self.cur_model.save_model(self.cur_model, epoch)
                if self.sys_param.get("distributed", False):
                    dist.barrier()

    # 前向测试
    @torch.no_grad()            
    def test_model(self):
        ckpt_pth = self.sys_param['demo_ckpt']
        ckpt_file = torch.load(Path(ckpt_pth), map_location = self.device)
        self.cur_model.to(self.device)
        # ckpt_file = self.rewrite_ckpt(ckpt_file)
        self.cur_model.load_state_dict(ckpt_file, strict=False)
        self.cur_model.eval()
        test_sets = self.dataset.iter_test
        if not isinstance(test_sets, dict):
            test_sets = {"test": test_sets}

        # 开始前向计算；Mip-NeRF 360会依次渲染holdout GT视角和额外orbit路径。
        for split_name, split_data in test_sets.items():
            all_date_numb = len(split_data)
            with tqdm(total = all_date_numb, desc='Rendering-{}'.format(split_name),
                        bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', 
                        ncols=100,
                        disable=bool(self.sys_param.get("quiet", False))) as bar:
                for cur_idx in range(all_date_numb):
                    self.cur_model.render_image(split_data, 1.0, self.total_epoch, self.mode_numb, idx=cur_idx, split_name=split_name)
                    bar.update()

    # 2D图像对齐
    def alignment_model(self):
        # optimizer
        self.optimizer = RAdam(self.mode_alignment.parameters(), lr=self.align_lr)
        # self.loss_func = nn.MSELoss(reduction='mean')
        self.loss_func = nn.MSELoss(reduction='none')
        self.energy_tool = Energy_SVD(self.sys_param, self.dataset.gt_patches.to(self.device))
        self.use_Energy = self.sys_param["use_Energy"]
        self.use_BARF = self.sys_param["use_BARF"]
        # 保存数据的列表
        self.rot_grad_list = []
        self.tns_grad_list = []
        self.loss_list = []
        # 打印模式参数
        logging.info("Use BARF: {} \n".format(self.use_BARF))
        logging.info("Use Energy: {} \n".format(self.use_Energy))
        # 开始训练
        with tqdm(total = self.total_step, desc='Train_Epoch:', 
                bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', 
                ncols=100) as bar:
            
            for step in range(self.total_step):
                step_r = step / self.total_step
                # 训练过程
                self.optimizer.zero_grad()
                pd_patches = self.mode_alignment(step)
                # 如果需要使用能量对齐策略
                if self.use_Energy:
                    gt_patches = self.energy_tool.energy_control_images(step_r)
                else:
                    gt_patches = self.dataset.gt_patches.to(self.device)
                # 计算损失
                loss_value = self.loss_func(pd_patches, gt_patches)
                loss_value_patch = loss_value.mean(dim=[1,2,3])
                # 保存损失值
                loss_save = loss_value_patch.detach().clone()
                self.loss_list.append(loss_save.cpu())
                # 取平均值
                loss_value = loss_value_patch.mean()
                # 误差反传
                loss_value.backward()
                # 可学习参数的梯度保存
                # 如果未指定相应参数可学习，这里就继承初始化参数0
                if self.mode_alignment.param_rot.grad is not None:
                    rot_grad = self.mode_alignment.param_rot.grad.detach().clone()
                else:
                    rot_grad = self.mode_alignment.param_rot
                
                if self.mode_alignment.param_tns.grad is not None:
                    tns_grad = self.mode_alignment.param_tns.grad.detach().clone()
                else:
                    tns_grad = self.mode_alignment.param_tns
                
                self.rot_grad_list.append(rot_grad.cpu())
                self.tns_grad_list.append(tns_grad.cpu())
                
                # 可学习参数的数值收敛保存
                rot_grad = self.mode_alignment.param_rot.detach().clone()
                tns_grad = self.mode_alignment.param_tns.detach().clone()
                            
                self.optimizer.step()
                bar.set_postfix_str('AveLoss:{:^7.9f}'.format(loss_value.item()))
                bar.update()
                # 保存图片
                if step % self.save_step == 0:
                    self.mode_alignment.generate_results_for_save(step, gt_patches, pd_patches)
                    # self.mode_alignment.show_estimate_param(step, pred_img)

        # 测试打印性能参数
        self.mode_alignment.show_estimate_param(step, pd_patches)
            
        # 保存梯度
        self.rot_grad_tensor = torch.stack(self.rot_grad_list)
        self.tns_grad_tensor = torch.stack(self.tns_grad_list)
        self.loss_tensor = torch.stack(self.loss_list)
        torch.save(self.rot_grad_tensor, Path("/home/gaoyu/Energy_NeRF/results/cat") / "rot_grad.pt")
        torch.save(self.tns_grad_tensor, Path("/home/gaoyu/Energy_NeRF/results/cat") / "tns_grad.pt")
        torch.save(self.loss_tensor, Path("/home/gaoyu/Energy_NeRF/results/cat") / "loss.pt")
        
if __name__ == "__main__":
    setproctitle.setproctitle("GaoYu's Works")
    # torch.autograd.set_detect_anomaly(True)

    parser = argparse.ArgumentParser()
    # config file path
    parser.add_argument('--config', type=str, default="./A_config_files",
                        help='root path of config file')
    # work mode: train for train and valid, demo for test
    parser.add_argument('--demo', action='store_true',
                        help='nerf rendering forward with test mode')
    parser.add_argument('--train', action='store_true',
                        help='train mode')
    parser.add_argument('--align', action='store_true',
                        help='2D pose alignment experiment')
    # save log file or not
    parser.add_argument('--log', action='store_true',
                        help='save log information to log.txt file')
    # GPU number, which start, available in muti-GPU training
    parser.add_argument('--start_device', type=int, default=0,
                        help='start training device for distributed mode')
    # active Tensorboard or not
    parser.add_argument('--tensorboard', action='store_true',
                        help='use tensorboard tools to show training results')
    args = parser.parse_args()

    config_info = Load_config(args)
    sys_param = config_info.system_info
    logging.info("System Parameters:\n {} \n".format(sys_param))
    # fix seed for reproduction
    seed = sys_param["seed"] + get_rank()
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # model engine
    model = Model_Engine(sys_param)
    model.forward()
