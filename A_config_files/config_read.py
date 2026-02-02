import yaml
import os

from pathlib import Path
from B_utils import Log_config
from B_utils import Distributed_config

class Load_config():
    def __init__(self, args):
        # config file root
        self.root_config = args.config
        # terminal load
        self.system_info = self.load_terminal(args)
        # yaml load    
        self.load_yaml()
        # log config
        Log_config(self.system_info)   
        # muti GPU config
        Distributed_config(self.system_info)

    def load_yaml(self):
        path_yaml = os.path.join(Path(self.root_config), Path('config.yaml'))
        with open(path_yaml, 'r', encoding='utf-8') as f:
            cfg_info = yaml.load(f, Loader = yaml.FullLoader)
            
            ################# System #####################
            self.data_root = cfg_info['system']['data']['root_data']
            self.data_name = cfg_info['system']['data']['data_name']
            self.system_info['data_name'] = self.data_name
            self.system_info['data_root'] = os.path.join(Path(self.data_root), Path(self.data_name))
            self.system_info['data_type'] = cfg_info['system']['data']['data_type']
            self.system_info['out_path'] = cfg_info['system']['out_params']['root_out']
            self.system_info['val_path'] = cfg_info['system']['out_params']['val_path']
            self.system_info['test_path'] = cfg_info['system']['out_params']['test_pth']
            self.system_info['weights_pth'] = cfg_info['system']['out_params']['weight_pth']
            self.system_info['val_root'] = os.path.join(Path(self.system_info['out_path']), Path(self.system_info['val_path']))
            self.system_info['test_root'] = os.path.join(Path(self.system_info['out_path']), Path(self.system_info['test_path']))
            self.system_info['weight_root'] = os.path.join(Path(self.system_info['out_path']), Path(self.system_info['weights_pth']))       
            self.system_info['log_pth'] = cfg_info['system']['log_params']['logpath']
            self.system_info['device_type'] = cfg_info['system']['device']['dev']
            self.system_info['seed'] = cfg_info['system']['data']['seed']
            self.system_info['tb_pth'] = cfg_info['system']['tensorboard_params']['tb_pth'] 
            self.system_info['tb_del'] = cfg_info['system']['tensorboard_params']['del_mode'] 
            
            ################# Data Param #####################
            if self.system_info['data_type'] == 'Blender':
                self.system_info['blender_near'] = cfg_info['system']['Blender_params']['near']
                self.system_info['blender_far'] = cfg_info['system']['Blender_params']['far']
                self.system_info['rgb_mult'] = cfg_info['system']['Blender_params']['rgb_mult']
                self.system_info['intr_mult'] = cfg_info['system']['Blender_params']['intr_mult']
                self.system_info['dist_mult'] = cfg_info['system']['Blender_params']['dist_mult']
                self.system_info['hash_mult'] = cfg_info['system']['Blender_params']['hash_mult'] 

            elif self.system_info['data_type'] == 'Mipnerf360':
                self.system_info['mipnerf360_near'] = cfg_info['system']['Mipnerf360_params']['near']
                self.system_info['mipnerf360_far'] = cfg_info['system']['Mipnerf360_params']['far'] 
                self.system_info['scale_factor'] = cfg_info['system']['Mipnerf360_params']['scale_factor']
                self.system_info['test_frames'] = cfg_info['system']['Mipnerf360_params']['test_frames']
                self.system_info['bijection_lamda'] = cfg_info['system']['Mipnerf360_params']['bijection_lamda']
                self.system_info['rgb_mult'] = cfg_info['system']['Mipnerf360_params']['rgb_mult']
                self.system_info['intr_mult'] = cfg_info['system']['Mipnerf360_params']['intr_mult']
                self.system_info['dist_mult'] = cfg_info['system']['Mipnerf360_params']['dist_mult']
                self.system_info['hash_mult'] = cfg_info['system']['Mipnerf360_params']['hash_mult']
            
            elif self.system_info['data_type'] == 'Alignment':
                self.system_info['align_type'] = cfg_info['system']['Alignment_params']['align_type']
                self.system_info['fix_first'] = cfg_info['system']['Alignment_params']['fix_first']
                self.system_info['calib_pts'] = cfg_info['system']['Alignment_params']['calib_pts']
                self.system_info['box_colors'] = cfg_info['system']['Alignment_params']['box_colors']
                self.system_info['patch_numb'] = cfg_info['system']['Alignment_params']['patch_numb']
                self.system_info['calib_pts_numb'] = cfg_info['system']['Alignment_params']['calib_pts_numb']
                self.system_info['save_step_2D'] = cfg_info['system']['Alignment_params']['save_step_2D']
                self.system_info['patch_h'] = cfg_info['system']['Alignment_params']['patch_h']
                self.system_info['patch_w'] = cfg_info['system']['Alignment_params']['patch_w']
                self.system_info['align_total_step'] = cfg_info['system']['Alignment_params']['align_total_step']
                self.system_info['add_rot'] = cfg_info['system']['Alignment_params']['add_rot']
                self.system_info['add_trans'] = cfg_info['system']['Alignment_params']['add_trans']
                self.system_info['theta_min'] = cfg_info['system']['Alignment_params']['theta_min']
                self.system_info['theta_max'] = cfg_info['system']['Alignment_params']['theta_max']
                self.system_info['trans_min'] = cfg_info['system']['Alignment_params']['trans_min']
                self.system_info['trans_max'] = cfg_info['system']['Alignment_params']['trans_max']
                self.system_info['align_lr'] = cfg_info['system']['Alignment_params']['align_lr']
                self.system_info['use_BARF'] = cfg_info['system']['Alignment_params']['use_BARF']
                self.system_info['use_Energy'] = cfg_info['system']['Alignment_params']['use_Energy']
                self.system_info['barf_start'] = cfg_info['system']['Alignment_params']['start']
                self.system_info['barf_end'] = cfg_info['system']['Alignment_params']['end']
                self.system_info['svd_st'] = cfg_info['system']['Alignment_params']['svd_st']
                self.system_info['svd_ed'] = cfg_info['system']['Alignment_params']['svd_ed']
                self.system_info['svd_fh'] = cfg_info['system']['Alignment_params']['svd_fh']
                
                # 模型哈希表格数据
                self.system_info['align_L_2D'] = cfg_info['model']['Alignment_hash']['num_level']
                self.system_info['align_F_2D'] = cfg_info['model']['Alignment_hash']['level_dim']
                self.system_info['align_per_level_scale'] = cfg_info['model']['Alignment_hash']['level_scale']
                self.system_info['align_base_resolution'] = cfg_info['model']['Alignment_hash']['base_resolution']
                self.system_info['align_log2_hashmap_size'] = cfg_info['model']['Alignment_hash']['log2_hashmap_size']     

            else:
                pass

            ################# Train Param #####################
            self.system_info["batch"] = cfg_info['system']['train_params']['batch']
            self.system_info["epoch"] = cfg_info['system']['train_params']['epoch']
            self.system_info["opt_type"] = cfg_info['system']['train_params']['opt_type']
            self.system_info["opt_lr_max"] = cfg_info['system']['train_params']['lr_max']
            self.system_info["opt_lr_min"] = cfg_info['system']['train_params']['lr_min']
            self.system_info["opt_decay"] = cfg_info['system']['train_params']['weight_decay']
            self.system_info["sample_numb"] = cfg_info['system']['train_params']['sample_numb']
            
            ################# Test Param #####################
            self.system_info["test_batch"] = cfg_info['system']['test_params']['batch']
            self.system_info['demo_ckpt'] = cfg_info['system']['test_params']['nerf_model_name']

            ################## Density Pipline #####################
            self.system_info['d_numb_lv']  = cfg_info['model']['density']['numb_lv']
            self.system_info['d_dime_lv']  = cfg_info['model']['density']['dime_lv']
            self.system_info['d_scal_lv']  = cfg_info['model']['density']['scal_lv']
            self.system_info['d_base_rs']  = cfg_info['model']['density']['base_rs']
            self.system_info['d_log2_sz']  = cfg_info['model']['density']['log2_sz']
            self.system_info['d_widt_mlp'] = cfg_info['model']['density']['widt_mlp']
            self.system_info['d_dept_mlp'] = cfg_info['model']['density']['dept_mlp']

            ################## Colors Pipline #####################
            self.system_info['c_numb_lv']  = cfg_info['model']['colors']['numb_lv']
            self.system_info['c_dime_lv']  = cfg_info['model']['colors']['dime_lv']
            self.system_info['c_scal_lv']  = cfg_info['model']['colors']['scal_lv']
            self.system_info['c_base_rs']  = cfg_info['model']['colors']['base_rs']
            self.system_info['c_log2_sz']  = cfg_info['model']['colors']['log2_sz']
            self.system_info['c_widt_mlp'] = cfg_info['model']['colors']['widt_mlp']
            self.system_info['c_dept_mlp'] = cfg_info['model']['colors']['dept_mlp']
            self.system_info["emb_freqs_dir"] = cfg_info['model']['colors']['emb_freqs_dir']


    # 将终端输入的信息进行合并存储
    def load_terminal(self, args):
        # 定义系统字典
        system_info = {}
        # 处理当前的运行模式, 按照顺序只读取第一个有效的
        for mode, flag in enumerate([args.train, args.demo, args.align]):
            if flag is True:
                system_info['mode'] = mode
                break
        # 存储log信息
        system_info['log'] = args.log
        # 分布式训练过程开始设备
        system_info['start_device'] = args.start_device    
        # 是否使用tensorboard
        system_info['tb_available'] = args.tensorboard

        return system_info 