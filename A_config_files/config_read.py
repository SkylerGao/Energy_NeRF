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
            mip_scene_override = {}
            mip_model_override = {}
            if self.system_info['data_type'] == 'Mipnerf360':
                mip_scene_override = cfg_info['system'].get('Mipnerf360_scene_overrides', {}).get(self.data_name, {})
                if 'seed' in mip_scene_override:
                    self.system_info['seed'] = mip_scene_override['seed']
                mip_model_override = dict(cfg_info['system'].get('Mipnerf360_model_overrides', {}))
                scene_model_override = mip_scene_override.get('model', {})
                for key, value in scene_model_override.items():
                    mip_model_override.setdefault(key, {}).update(value)
            
            ################# Data Param #####################
            if self.system_info['data_type'] == 'Blender':
                blender_params = dict(cfg_info['system']['Blender_params'])
                scene_overrides = cfg_info['system'].get('Blender_scene_overrides', {})
                blender_params.update(scene_overrides.get(self.data_name, {}))
                self.system_info['blender_near'] = blender_params['near']
                self.system_info['blender_far'] = blender_params['far']
                self.system_info['rgb_mult'] = blender_params['rgb_mult']
                self.system_info['intr_mult'] = blender_params['intr_mult']
                self.system_info['dist_mult'] = blender_params['dist_mult']
                self.system_info['hash_mult'] = blender_params['hash_mult']

            elif self.system_info['data_type'] == 'Mipnerf360':
                mip_params = dict(cfg_info['system']['Mipnerf360_params'])
                mip_params.update(mip_scene_override.get('params', {}))
                self.system_info['mipnerf360_near'] = mip_params['near']
                self.system_info['mipnerf360_far'] = mip_params['far'] 
                self.system_info['scale_factor'] = mip_params['scale_factor']
                self.system_info['test_frames'] = mip_params['test_frames']
                self.system_info['holdout_every'] = mip_params.get('holdout_every', 8)
                self.system_info['bijection_lamda'] = mip_params['bijection_lamda']
                self.system_info['contract_mip360'] = mip_params.get('contract_mip360', False)
                self.system_info['contract_far'] = mip_params.get('contract_far', 4.0)
                self.system_info['contract_inner_ratio'] = mip_params.get('contract_inner_ratio', 0.5)
                self.system_info['mip360_field_mode'] = mip_params.get('mip360_field_mode', 'single')
                self.system_info['mip360_sampling'] = mip_params.get('mip360_sampling', 'linear')
                self.system_info['bg_color'] = mip_params.get('bg_color', 1.0)
                self.system_info['opacity_mult'] = mip_params.get('opacity_mult', 0.0)
                self.system_info['use_rgb_hash'] = mip_params.get('use_rgb_hash', False)
                self.system_info['rgb_hash_mode'] = mip_params.get('rgb_hash_mode', 'add')
                self.system_info['run_tag'] = mip_params.get('run_tag', '')
                self.system_info['rgb_mult'] = mip_params['rgb_mult']
                self.system_info['intr_mult'] = mip_params['intr_mult']
                self.system_info['dist_mult'] = mip_params['dist_mult']
                self.system_info['hash_mult'] = mip_params['hash_mult']
            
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
            train_params = dict(cfg_info['system']['train_params'])
            train_params.update(mip_scene_override.get('train_params', {}))
            self.system_info["batch"] = train_params['batch']
            self.system_info["epoch"] = train_params['epoch']
            self.system_info["opt_type"] = train_params['opt_type']
            self.system_info["opt_lr_max"] = train_params['lr_max']
            self.system_info["opt_lr_min"] = train_params['lr_min']
            self.system_info["opt_decay"] = train_params['weight_decay']
            self.system_info["sample_numb"] = train_params['sample_numb']
            self.system_info["use_mask"] = train_params.get('use_mask', True)
            self.system_info["steps_per_epoch"] = train_params.get('steps_per_epoch', 0)
            self.system_info["num_workers"] = train_params.get('num_workers', 4)
            self.system_info["val_every"] = train_params.get('val_every', 1)
            self.system_info["save_every"] = train_params.get('save_every', 1)
            self.system_info["save_last"] = train_params.get('save_last', True)
            self.system_info["save_best"] = train_params.get('save_best', False)
            self.system_info["full_eval_metrics"] = train_params.get('full_eval_metrics', False)
            self.system_info["quiet"] = train_params.get('quiet', False)
            self.system_info["lr_delay_steps"] = train_params.get('lr_delay_steps', 1500)
            self.system_info["lr_delay_mult"] = train_params.get('lr_delay_mult', 1e-08)
            
            ################# Test Param #####################
            test_params = dict(cfg_info['system']['test_params'])
            test_params.update(mip_scene_override.get('test_params', {}))
            self.system_info["test_batch"] = test_params['batch']
            self.system_info['demo_ckpt'] = test_params['nerf_model_name']

            ################## Density Pipline #####################
            density_params = dict(cfg_info['model']['density'])
            colors_params = dict(cfg_info['model']['colors'])
            if self.system_info['data_type'] == 'Mipnerf360':
                density_params.update(mip_model_override.get('density', {}))
                colors_params.update(mip_model_override.get('colors', {}))

            self.system_info['d_numb_lv']  = density_params['numb_lv']
            self.system_info['d_dime_lv']  = density_params['dime_lv']
            self.system_info['d_scal_lv']  = density_params['scal_lv']
            self.system_info['d_base_rs']  = density_params['base_rs']
            self.system_info['d_log2_sz']  = density_params['log2_sz']
            self.system_info['d_widt_mlp'] = density_params['widt_mlp']
            self.system_info['d_dept_mlp'] = density_params['dept_mlp']

            ################## Colors Pipline #####################
            self.system_info['c_numb_lv']  = colors_params['numb_lv']
            self.system_info['c_dime_lv']  = colors_params['dime_lv']
            self.system_info['c_scal_lv']  = colors_params['scal_lv']
            self.system_info['c_base_rs']  = colors_params['base_rs']
            self.system_info['c_log2_sz']  = colors_params['log2_sz']
            self.system_info['c_widt_mlp'] = colors_params['widt_mlp']
            self.system_info['c_dept_mlp'] = colors_params['dept_mlp']
            self.system_info["emb_freqs_dir"] = colors_params['emb_freqs_dir']

            if self.system_info['data_type'] == 'Mipnerf360':
                self.apply_mip360_env_overrides()

    def env_override(self, key, env_name, cast):
        raw_value = os.environ.get(env_name)
        if raw_value is None or raw_value == "":
            return
        if cast is bool:
            value = raw_value.lower() in ("1", "true", "yes", "on")
        else:
            value = cast(raw_value)
        self.system_info[key] = value

    def apply_mip360_env_overrides(self):
        overrides = [
            ("run_tag", "ENERF_RUN_TAG", str),
            ("mip360_field_mode", "ENERF_MIP360_FIELD_MODE", str),
            ("mip360_sampling", "ENERF_MIP360_SAMPLING", str),
            ("mip360_proposal_samples", "ENERF_MIP360_PROPOSAL_SAMPLES", int),
            ("contract_far", "ENERF_CONTRACT_FAR", float),
            ("contract_inner_ratio", "ENERF_CONTRACT_INNER_RATIO", float),
            ("bg_color", "ENERF_BG_COLOR", float),
            ("coarse_rgb_mult", "ENERF_COARSE_RGB_MULT", float),
            ("opacity_mult", "ENERF_OPACITY_MULT", float),
            ("weight_entropy_mult", "ENERF_WEIGHT_ENTROPY_MULT", float),
            ("dist_mult", "ENERF_DIST_MULT", float),
            ("dist_start_step", "ENERF_DIST_START_STEP", int),
            ("opacity_start_step", "ENERF_OPACITY_START_STEP", int),
            ("weight_entropy_start_step", "ENERF_WEIGHT_ENTROPY_START_STEP", int),
            ("use_rgb_hash", "ENERF_USE_RGB_HASH", bool),
            ("rgb_hash_mode", "ENERF_RGB_HASH_MODE", str),
            ("scale_factor", "ENERF_SCALE_FACTOR", int),
            ("batch", "ENERF_BATCH", int),
            ("sample_numb", "ENERF_SAMPLE_NUMB", int),
            ("use_mask", "ENERF_USE_MASK", bool),
            ("steps_per_epoch", "ENERF_STEPS_PER_EPOCH", int),
            ("epoch", "ENERF_EPOCH", int),
            ("opt_lr_max", "ENERF_LR_MAX", float),
            ("opt_lr_min", "ENERF_LR_MIN", float),
            ("lr_delay_steps", "ENERF_LR_DELAY_STEPS", int),
            ("lr_delay_mult", "ENERF_LR_DELAY_MULT", float),
            ("test_batch", "ENERF_TEST_BATCH", int),
            ("d_log2_sz", "ENERF_D_LOG2_SZ", int),
            ("d_dime_lv", "ENERF_D_DIM", int),
            ("d_numb_lv", "ENERF_D_LEVELS", int),
            ("d_scal_lv", "ENERF_D_SCALE", float),
            ("d_base_rs", "ENERF_D_BASE_RES", int),
            ("d_widt_mlp", "ENERF_D_WIDTH", int),
            ("d_dept_mlp", "ENERF_D_DEPTH", int),
            ("c_log2_sz", "ENERF_C_LOG2_SZ", int),
            ("c_dime_lv", "ENERF_C_DIM", int),
            ("c_numb_lv", "ENERF_C_LEVELS", int),
            ("c_scal_lv", "ENERF_C_SCALE", float),
            ("c_base_rs", "ENERF_C_BASE_RES", int),
            ("c_widt_mlp", "ENERF_C_WIDTH", int),
            ("c_dept_mlp", "ENERF_C_DEPTH", int),
            ("density_bias", "ENERF_DENSITY_BIAS", float),
            ("val_every", "ENERF_VAL_EVERY", int),
            ("save_every", "ENERF_SAVE_EVERY", int),
            ("save_best", "ENERF_SAVE_BEST", bool),
            ("save_last", "ENERF_SAVE_LAST", bool),
            ("quiet", "ENERF_QUIET", bool),
        ]
        for key, env_name, cast in overrides:
            self.env_override(key, env_name, cast)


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
