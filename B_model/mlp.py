import torch
import logging
import torch.nn as nn
import torch.nn.functional as F

from .encode import SinCosEmbedding

# Dens_MLP 阶段的MLP网络
class Dens_MLP(nn.Module):
    def __init__(self, sys_param):
        logging.info('Creating Density-MLP Model...')
        super(Dens_MLP, self).__init__()
        self.sys_param = sys_param
        # 哈希表层数，INGP论文中的L
        self.d_numb_lv = self.sys_param["d_numb_lv"]
        # 哈希表每一层特征宽度，INGP论文中的F
        self.d_dime_lv = self.sys_param["d_dime_lv"]
        # 体密度估计阶段mlp的宽度
        self.d_widt_mlp = self.sys_param['d_widt_mlp']
        # 体密度估计阶段mlp的宽度
        self.d_dept_mlp = self.sys_param['d_dept_mlp']
        # INGP的输出信号维度
        self.hash_out_dim = self.d_numb_lv * self.d_dime_lv
        self.density_bias = float(self.sys_param.get("density_bias", -1.0))
        self.density_layer = nn.Sequential()
        # 密度预测层
        for i in range(self.d_dept_mlp):
            if i == (self.d_dept_mlp - 1):
                if i == 0:
                    cur_linear = nn.Linear(self.hash_out_dim, 1)
                else:
                    cur_linear = nn.Linear(self.d_widt_mlp, 1)
                torch.nn.init.kaiming_uniform_(cur_linear.weight)
                # torch.nn.init.ones_(cur_linear.weight)
                self.density_layer.add_module(f"linear_{i}", cur_linear)
            elif i == 0:
                cur_linear = nn.Linear(self.hash_out_dim, self.d_widt_mlp)
                # 初始化并且例化网络
                torch.nn.init.kaiming_uniform_(cur_linear.weight)
                # torch.nn.init.ones_(cur_linear.weight)
                self.density_layer.add_module(f"linear_{i}", cur_linear)
                self.density_layer.add_module(f"leakyrelu_{i}", nn.LeakyReLU(inplace=True))
            else:
                cur_linear = nn.Linear(self.d_widt_mlp, self.d_widt_mlp)
                # 初始化并且例化网络
                torch.nn.init.kaiming_uniform_(cur_linear.weight)
                # torch.nn.init.ones_(cur_linear.weight)
                self.density_layer.add_module(f"linear_{i}", cur_linear)
                self.density_layer.add_module(f"leakyrelu_{i}", nn.LeakyReLU(inplace=True))
        
        
    def forward(self, features):
        raw_density = self.density_layer(features)
        # 添加偏移项和激活函数
        out_density = F.softplus(raw_density + self.density_bias)
        
        return out_density
    
# RGB_MLP 阶段的MLP网络
class RGB_MLP(nn.Module):
    def __init__(self, sys_param):
        logging.info('Creating RGB-MLP Model...')
        super(RGB_MLP, self).__init__()
        self.sys_param = sys_param
        # 哈希表层数，INGP论文中的L
        self.c_numb_lv = self.sys_param["c_numb_lv"]
        # 哈希表每一层特征宽度，INGP论文中的F
        self.c_dime_lv = self.sys_param["c_dime_lv"]
        # 体密度估计阶段mlp的宽度
        self.c_widt_mlp = self.sys_param['c_widt_mlp']
        # 体密度估计阶段mlp的宽度
        self.c_dept_mlp = self.sys_param['c_dept_mlp']
        # INGP的输出信号维度
        self.hash_out_dim = self.c_numb_lv * self.c_dime_lv
        if (self.sys_param.get("data_type") == "Mipnerf360" and
                self.sys_param.get("use_rgb_hash", False) and
                str(self.sys_param.get("rgb_hash_mode", "add")) == "cat"):
            self.hash_out_dim += self.sys_param["d_numb_lv"] * self.sys_param["d_dime_lv"]
        self.rgb_layer = nn.Sequential()
        # 方向编码
        self.enc_dir = SinCosEmbedding(self.sys_param)
        # 密度预测层
        for i in range(self.c_dept_mlp):
            if i == 0:
                cur_linear = nn.Linear(self.hash_out_dim + self.enc_dir.out_channels, self.c_widt_mlp)
                # 初始化并且例化网络
                torch.nn.init.kaiming_uniform_(cur_linear.weight)
                self.rgb_layer.add_module(f"linear_{i}", cur_linear)
                self.rgb_layer.add_module(f"leakyrelu_{i}", nn.LeakyReLU(inplace=True))
            elif i == (self.c_dept_mlp - 1):
                cur_linear = nn.Linear(self.c_widt_mlp, 3)
                torch.nn.init.kaiming_uniform_(cur_linear.weight)
                self.rgb_layer.add_module(f"linear_{i}", cur_linear)
            else:
                cur_linear = nn.Linear(self.c_widt_mlp, self.c_widt_mlp)
                # 初始化并且例化网络
                torch.nn.init.kaiming_uniform_(cur_linear.weight)
                self.rgb_layer.add_module(f"linear_{i}", cur_linear)
                self.rgb_layer.add_module(f"leakyrelu_{i}", nn.LeakyReLU(inplace=True))
            
    def forward(self, directions, features):
        enc_dirs = self.enc_dir(directions)
        cat_feats = torch.cat([enc_dirs, features], dim=-1)
        out_color = self.rgb_layer(cat_feats)
        rgbs = torch.sigmoid(out_color)
        
        return rgbs
