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
#include "render_fd.h"

// 将体密度转换为alpha值的CUDA内核函数
__global__ void dense2alpha_cuda_fd(
    float* __restrict__ in_dense,   // 体密度输入
    const float         in_inter,   // 采样区间长度
    const uint32_t      in_numbs,   // 采样点数量
    float* __restrict__ ot_alpha    // 输出的alpha值
)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= in_numbs) return;

    // 计算体alpha的公式
    // alpha = 1 - exp(-in_dense * interval)
    const float alpha = 1.f - expf(-in_dense[idx] * in_inter);
    // ot_alpha[idx] = fminf(fmaxf(alpha, 1e-6f), 1.f - 1e-6f);
    ot_alpha[idx] = fminf(alpha, 1.f - 1e-6f);
}

// 将 alpha 转换为 weight 的 CUDA 内核函数
__global__ void alpha2weight_cuda_fd(
    float* __restrict__   in_alpha,          // 输入的alpha值
    const uint32_t        in_nrays,          // 输入光线的条数
    int64_t* __restrict__ in_st,             // 每条光线的起始采样点索引
    int64_t* __restrict__ in_ed,             // 每条光线的结束采样点索引
    float *__restrict__   ot_raysw,          // 输出的权重值
    float *__restrict__   ot_raysT,          // 输出的透射率T值
    float *__restrict__   ot_lasta           // 每条光线最终剩余透射率（背景权重）
)
{
    // 一个线程处理一条光线
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= in_nrays) return;
    // 获取当前光线的起始和终止索引
    const int64_t cur_ray_st = in_st[idx];
    const int64_t cur_ray_ed = in_ed[idx];
    // 初始化一个累计透射率
    float T_cum = 1.;
    // 循环计算当前光线的每个采样点的权重值
    int ii = cur_ray_st;
    // 如果是空的光线直接 return
    if (cur_ray_st >= cur_ray_ed) 
    {
        in_ed[idx] = cur_ray_st;
        ot_lasta[idx] = 1.f;
        return;
    }
    // 计算权重值和更新累计透射率
    for (; ii < cur_ray_ed; ++ii)
    {
      ot_raysT[ii] = T_cum;
      ot_raysw[ii] = T_cum * in_alpha[ii];
      T_cum *= (1. - in_alpha[ii]);
      if (T_cum < 1e-8)
      {
        ii += 1;
        break;
      }
    }
    in_ed[idx] = ii;
    ot_lasta[idx] = T_cum;    
}