import torch

from .cuda.B_cuda_setup import Cuda_tools

# 体密度转为alpha的自定义反传函数
class Dense2Alpha_Custom_Flow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, in_dense, in_inter):
        alpha = Cuda_tools.dense2alpha_forward(in_dense, in_inter)
        if in_dense.requires_grad:
            ctx.save_for_backward(alpha)
            ctx.in_inter = in_inter
        return alpha

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, in_grads):
        alpha = ctx.saved_tensors[0]
        in_inter = ctx.in_inter
        return Cuda_tools.dense2alpha_backward(in_grads.contiguous(), alpha, in_inter), None


# alpha转为Weights的自定义反传函数
class Alpha2Weight_Custom_Flow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, in_alpha, in_rayid, in_nrays):
        # alpha转weight的核心计算
        ot_raysw, ot_raysT, ot_lasta, ii_st, ii_ed = Cuda_tools.alpha2weight_forward(
                                                        in_alpha, 
                                                        in_rayid, 
                                                        in_nrays)
        
        if in_alpha.requires_grad:
            ctx.save_for_backward(in_alpha, ot_raysw, ot_raysT, ot_lasta, ii_st, ii_ed)
            ctx.in_nrays = in_nrays
            
        return ot_raysw, ot_lasta

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_weights, grad_last):
        in_alpha, ot_raysw, ot_raysT, ot_lasta, ii_st, ii_ed = ctx.saved_tensors
        in_nrays = ctx.in_nrays
        alpha_grad = Cuda_tools.alpha2weight_backward(
                        in_alpha, 
                        ot_raysw, 
                        ot_raysT, 
                        ot_lasta,
                        ii_st, 
                        ii_ed, 
                        in_nrays, 
                        grad_weights, 
                        grad_last)
              
        return alpha_grad, None, None