#include <stdio.h>
#include <iostream>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>
#include <algorithm>
#include <stdexcept>
#include <stdint.h>
#include <cstdio>
#include "render_bd.h"

// 将体密度转换为alpha值的CUDA内核函数
__global__ void dense2alpha_cuda_bd(
    float* __restrict__ in_grads,   // 反向传播提供的梯度值
    float* __restrict__ in_alpha,   // 前向传播计算得到的exp(-density * interval)
    const float         in_inter,   // 采样区间长度
    const uint32_t      in_numbs,   // 采样点数量
    float* __restrict__ ot_grads    // 输出的梯度值
)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= in_numbs) return;
    // 梯度反传计算公式
    float temp = in_inter * (1.f - in_alpha[idx]);
    ot_grads[idx] = in_grads[idx] * temp;
}

// 将alpha转换为weight的CUDA内核函数
__global__ void alpha2weight_cuda_bd(
    float* __restrict__   in_alpha,          // 输入的alpha值
    const uint32_t        in_nrays,          // 输入光线的条数
    int64_t* __restrict__ in_st,             // 每条光线的起始采样点索引
    int64_t* __restrict__ in_ed,             // 每条光线的结束采样点索引
    float* __restrict__   in_raysw,          // 输入计算的权重值
    float* __restrict__   in_lasta,          // 输入每条光线最终剩余透射率（背景权重）
    float* __restrict__   in_raysT,          // 输入透射率T值
    float* __restrict__   in_gradw,          // 上游对每个样本权重的梯度
    float* __restrict__   in_gradl,          // 上游对每条光线末端透射率的梯度
    float* __restrict__   ot_grads           // 输出的对alpha的梯度
)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= in_nrays) return;
    
    // 获取当前光线的起始和终止索引
    const int64_t cur_ray_st = in_st[idx];
    const int64_t cur_ray_ed = in_ed[idx];

    float back_cum = in_gradl[idx] * in_lasta[idx];
    for (int ii = cur_ray_ed - 1; ii >= cur_ray_st; --ii)
    {
        ot_grads[ii] = in_gradw[ii] * in_raysT[ii] - back_cum / (1 - in_alpha[ii] + 1e-10);
        back_cum += in_gradw[ii] * in_raysw[ii];
    }
}
