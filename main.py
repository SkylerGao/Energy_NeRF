import argparse
import logging
import torch
import random
import setproctitle

import numpy as np 
import torch.nn as nn

from pathlib import Path
from tqdm import tqdm
from B_utils import Tensorboard_config
from A_config_files import Load_config
from B_dataset import Data_set, Data_loader
from B_utils import get_rank
from B_model import ZipNeRF, ZipNeRF_2D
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
            self.loader = Data_loader(self.dataset, self.sys_param)
            # 损失函数
            self.loss_func = Loss_function(self.sys_param)
            # loading model
            self.cur_model = ZipNeRF(self.sys_param).to(self.device)
            # tensorboard initialize
            self.tblogger = Tensorboard_config(self.sys_param).tblogger           
            # 优化器定义
            self.opti_engine = Create_optimizer(self.sys_param)
            self.optimizer, self.lr_fn = self.opti_engine.get_optimizer(self.cur_model)
            # self.optimizer = RAdam(self.cur_model.parameters(), lr=0.001)
        else:
            self.align_type = self.sys_param['align_type']
            self.total_step = self.sys_param['align_total_step']
            self.align_lr   = self.sys_param['align_lr']
            self.save_step  = self.sys_param['save_step_2D']
            self.calib_pts  = self.sys_param['calib_pts']
            # 单应对齐
            if self.align_type == "R":
                self.mode_alignment = ZipNeRF_2D(self.sys_param, self.dataset).to(self.device)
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
                      ncols=140) as bar:

                running_loss = 0 
                should_show = False
                
                for step, data in enumerate(train_loader):
                    cur_ratio = cur_step/total_step
                    self.optimizer.zero_grad()
                    # 计算输出
                    outputs = self.cur_model(data, epoch, cur_step, should_show)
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

                psnr_scores, _, _ = self.cur_model.render_image(self.dataset.iter_val, cur_ratio, epoch, self.mode_numb, idx=None)
                
                # 可以选择大于一定阈值后，存储模型，因为权重占用的硬盘文件比较大
                # if psnr_scores > 22:
                self.cur_model.save_model(self.cur_model, epoch)
                
    # 前向测试
    @torch.no_grad()            
    def test_model(self):
        ckpt_pth = self.sys_param['demo_ckpt']
        ckpt_file = torch.load(Path(ckpt_pth), map_location = self.device)
        self.cur_model.to(self.device)
        # ckpt_file = self.rewrite_ckpt(ckpt_file)
        self.cur_model.load_state_dict(ckpt_file, strict=False)
        all_date_numb = len(self.dataset.iter_test)
        self.cur_model.eval()
        # 开始前向计算
        with tqdm(total = all_date_numb, desc='Rendering',
                    bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', 
                    ncols=150) as bar:
            # 前向渲染
            for cur_idx in range(all_date_numb):
                self.cur_model.render_image(self.dataset.iter_test, 1.0, self.total_epoch, self.mode_numb, idx=cur_idx)
                bar.update()

    # 2D图像对齐
    def alignment_model(self):
        # optimizer
        self.optimizer = RAdam(self.mode_alignment.parameters(), lr=self.align_lr)
        self.loss_func = nn.MSELoss(reduction='mean')
        self.energy_tool = Energy_SVD(self.sys_param, self.dataset.gt_patches.to(self.device))
        self.use_Energy = self.sys_param["use_Energy"]
        # 开始训练
        with tqdm(total = self.total_step, desc='Train_Epoch:', 
                bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', ncols=150) as bar: 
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
                # 误差反传
                loss_value.backward()
                self.optimizer.step()
                bar.set_postfix_str('AveLoss:{:^7.9f}'.format(loss_value.item()))
                bar.update()
                # 保存图片
                if step % self.save_step == 0:
                    self.mode_alignment.generate_results_for_save(step, gt_patches, pd_patches)
                    # self.mode_alignment.show_estimate_param(step, pred_img)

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