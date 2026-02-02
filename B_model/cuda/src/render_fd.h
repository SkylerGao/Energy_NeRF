#ifndef _RENDER_FD_H
#define _RENDER_FD_H

#include <stdint.h>
#include <torch/torch.h>

// 将体密度转换为alpha值的CUDA内核函数
__global__ void dense2alpha_cuda_fd(
    float* __restrict__ in_dense,   // 体密度输入
    const float         in_inter,   // 采样区间长度
    const uint32_t      in_numbs,   // 采样点数量
    float* __restrict__ ot_alpha    // 输出的alpha值
);

// 将体密度转换为alpha值的CUDA内核函数
__global__ void alpha2weight_cuda_fd(
    float* __restrict__   in_alpha,          // 输入的alpha值
    const uint32_t        in_nrays,          // 输入光线的条数
    int64_t* __restrict__ in_st,             // 每条光线的起始采样点索引
    int64_t* __restrict__ in_ed,             // 每条光线的结束采样点索引
    float *__restrict__   ot_raysw,          // 输出的权重值
    float *__restrict__   ot_raysT,          // 输出的透射率T值
    float *__restrict__   ot_lasta           // 每条光线最终剩余透射率（背景权重）
);

#endif