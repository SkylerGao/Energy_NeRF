#ifndef _RENDER_BD_H
#define _RENDER_BD_H

#include <stdint.h>
#include <torch/torch.h>

// 将体密度转换为alpha值的CUDA内核函数
__global__ void dense2alpha_cuda_bd(
    float* __restrict__ in_grads,   // 反向传播提供的梯度值
    float* __restrict__ in_alpha,   // 前向传播计算得到的exp(-density * interval)
    const float         in_inter,   // 采样区间长度
    const uint32_t      in_numbs,   // 采样点数量
    float* __restrict__ ot_grads    // 输出的梯度值
);

// 将t度转换为alpha值的CUDA内核函数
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
);

#endif