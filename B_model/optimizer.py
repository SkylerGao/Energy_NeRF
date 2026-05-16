import torch
import math
import logging
import numpy as np

import torch.distributed as dist

from torch.optim.optimizer import Optimizer

class RAdam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, degenerated_to_sgd=True):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
         
        self.degenerated_to_sgd = degenerated_to_sgd
        if isinstance(params, (list, tuple)) and len(params) > 0 and isinstance(params[0], dict):
            for param in params:
                if 'betas' in param and (param['betas'][0] != betas[0] or param['betas'][1] != betas[1]):
                    param['buffer'] = [[None, None, None] for _ in range(10)]
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, buffer=[[None, None, None] for _ in range(10)])
        super(RAdam, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(RAdam, self).__setstate__(state)

    def step(self, closure=None):
        loss = None
        
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data.float()
                if grad.is_sparse:
                    raise RuntimeError('RAdam does not support sparse gradients')

                p_data_fp32 = p.data.float()

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p_data_fp32)
                    state['exp_avg_sq'] = torch.zeros_like(p_data_fp32)
                else:
                    state['exp_avg'] = state['exp_avg'].type_as(p_data_fp32)
                    state['exp_avg_sq'] = state['exp_avg_sq'].type_as(p_data_fp32)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)

                # exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)
                # exp_avg.mul_(beta1).add_(1 - beta1, grad)

                state['step'] += 1
                buffered = group['buffer'][int(state['step'] % 10)]
                if state['step'] == buffered[0]:
                    N_sma, step_size = buffered[1], buffered[2]
                else:
                    buffered[0] = state['step']
                    beta2_t = beta2 ** state['step']
                    N_sma_max = 2 / (1 - beta2) - 1
                    N_sma = N_sma_max - 2 * state['step'] * beta2_t / (1 - beta2_t)
                    buffered[1] = N_sma

                    # more conservative since it's an approximated value
                    if N_sma >= 5:
                        step_size = math.sqrt((1 - beta2_t) * (N_sma - 4) / (N_sma_max - 4) * (N_sma - 2) / N_sma * N_sma_max / (N_sma_max - 2)) / (1 - beta1 ** state['step'])
                    elif self.degenerated_to_sgd:
                        step_size = 1.0 / (1 - beta1 ** state['step'])
                    else:
                        step_size = -1
                    buffered[2] = step_size

                # more conservative since it's an approximated value
                if N_sma >= 5:
                    if group['weight_decay'] != 0:
                        p_data_fp32.add_(p_data_fp32, alpha=-group['weight_decay'] * group['lr'])
                    denom = exp_avg_sq.sqrt().add_(group['eps'])
                    p_data_fp32.addcdiv_(exp_avg, denom, value=-step_size * group['lr'])
                    p.data.copy_(p_data_fp32)
                elif step_size > 0:
                    if group['weight_decay'] != 0:
                        p_data_fp32.add_(p_data_fp32, alpha=-group['weight_decay'] * group['lr'])
                    p_data_fp32.add_(exp_avg, alpha=-step_size * group['lr'])
                    p.data.copy_(p_data_fp32)

        return loss

class Create_optimizer():
    def __init__(self, system_param):
        self.opt_type = system_param["opt_type"]
        self.max_lr = system_param["opt_lr_max"]
        self.min_lr = system_param["opt_lr_min"]
        self.decay = system_param["opt_decay"]
        self.each_epoch_step = system_param["each_epoch_step"]
        self.total_epoch = system_param["epoch"]
        self.lr_delay_steps = int(system_param.get("lr_delay_steps", 1500))
        self.lr_delay_mult = float(system_param.get("lr_delay_mult", 1e-08))
        
        logging.info('Current Optimizer Type: {}'.format(self.opt_type))

    def get_optimizer(self, model):
        model_ref = getattr(model, "module", model)
        if hasattr(model_ref, "get_optimizer_param_groups"):
            params = model_ref.get_optimizer_param_groups(self.max_lr)
        else:
            params = model.parameters()
        # cycle表示按照三角函数方式循环变换学习率
        # decay表示学习率逐步下降
        if self.opt_type == 'decay':
            # optimizer = torch.optim.RAdam(model.parameters(), lr=max_lr, weight_decay=decay)
            self.optimizer = torch.optim.RAdam(params, lr=self.max_lr)
            gamma_cam = (self.min_lr/self.max_lr)**(1./(self.each_epoch_step*self.total_epoch))
            self.lr_fn_main = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma_cam)
        
        elif self.opt_type == 'cycle':
            lr_kwargs = {
                'max_steps': self.each_epoch_step*self.total_epoch,
                'lr_delay_steps': self.lr_delay_steps,
                'lr_delay_mult': self.lr_delay_mult,
            }
            self.lr_fn_main = lambda step: self.learning_rate_decay(step, lr_init=self.max_lr, lr_final=self.min_lr, **lr_kwargs)
            self.optimizer = torch.optim.RAdam(params, lr=self.max_lr, eps=1e-15)
        else:
            print("Unsupport Optimizer!")
            exit()

        return self.optimizer, self.lr_fn_main

    def update_params(self, cur_step):
        if self.opt_type == 'decay':
            self.lr_fn_main.step() 
        elif self.opt_type == 'cycle':
            # 更新学习速率
            learning_rate = self.lr_fn_main(cur_step)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = learning_rate * float(param_group.get('lr_scale', 1.0))
        else:
            exit()

    def learning_rate_decay(self, step, lr_init, lr_final, max_steps, lr_delay_steps=0, lr_delay_mult=1):
        """Continuous learning rate decay function.

        The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
        is log-linearly interpolated elsewhere (equivalent to exponential decay).
        If lr_delay_steps>0 then the learning rate will be scaled by some smooth
        function of lr_delay_mult, such that the initial learning rate is
        lr_init*lr_delay_mult at the beginning of optimization but will be eased back
        to the normal learning rate when steps>lr_delay_steps.

        Args:
            step: int, the current optimization step.
            lr_init: float, the initial learning rate.
            lr_final: float, the final learning rate.
            max_steps: int, the number of steps during optimization.
            lr_delay_steps: int, the number of steps to delay the full learning rate.
            lr_delay_mult: float, the multiplier on the rate when delaying it.

        Returns:
            lr: the learning for current step 'step'.
        """
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1))
        else:
            delay_rate = 1.

        return delay_rate * self.log_lerp(step / max_steps, lr_init, lr_final)

    def log_lerp(self, t, v0, v1):
        """Interpolate log-linearly from `v0` (t=0) to `v1` (t=1)."""
        if v0 <= 0 or v1 <= 0:
            raise ValueError(f'Interpolants {v0} and {v1} must be positive.')
        lv0 = np.log(v0)
        lv1 = np.log(v1)
        return np.exp(np.clip(t, 0, 1) * (lv1 - lv0) + lv0)
