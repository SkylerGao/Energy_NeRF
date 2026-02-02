#pragma once
#include <stdio.h>
#include <iostream>

// 与Python接口对接的前向哈希编码函数
void grid_encode_forward(
    const torch::Tensor& in_means,             // 输入采样点位置
    const torch::Tensor& in_embds,             // 输入哈希表可学习参数
    const torch::Tensor& in_offst,             // 输入每一层在哈希表里的偏移
    const uint32_t in_batch,                   // 输入采样点数量B
    const uint32_t in_dimen,                   // 输入采样点维度D
    const uint32_t ft_dimen,                   // 输入哈希特征维度C
    const uint32_t in_level,                   // 输入哈希表格层数L
    const uint32_t in_baser,                   // 输入哈希表最低层分辨率H
    const float    lg_scale,                   // 输入哈希表层级缩放率S 
    const uint32_t in_intrp,                   // 输入插值方式，0是线性，1是平滑
    const bool     in_align,                   // 输入是否对齐角点 
    torch::Tensor& ot_encod,                   // 输出编码后的新特征
    c10::optional<torch::Tensor>& in_jacob     // 输出哈希特征对位置的梯度（可能没有） 
);

// 与Python接口对接的反向哈希编码函数
void grid_encode_backward(
    const torch::Tensor& in_grads,                  // 从反向端传过来的梯度
    const torch::Tensor& in_means,                  // 输入采样点位置
    const torch::Tensor& in_offst,                  // 输入每一层在哈希表里的偏移
    const uint32_t in_batch,                        // 输入采样点数量B
    const uint32_t in_dimen,                        // 输入采样点维度D
    const uint32_t ft_dimen,                        // 输入哈希特征维度C
    const uint32_t in_level,                        // 输入哈希表格层数L
    const uint32_t in_baser,                        // 输入哈希表最低层分辨率H
    const float    lg_scale,                        // 输入哈希表层级缩放率S 
    const uint32_t in_intrp,                        // 输入插值方式，0是线性，1是平滑
    const bool     in_align,                        // 输入是否对齐角点
    torch::Tensor& gd_embds,                        // 输出到哈希表的梯度
    const c10::optional<torch::Tensor>& in_jacob,   // 哈希特征对位置的梯度（可能没有）
    c10::optional<at::Tensor> gd_means              // 输出到采样点位置的梯度（可能没有） 
);

// 与Python接口对接的前向alpha计算函数
torch::Tensor dense2alpha_forward(
    const torch::Tensor& in_dense,
    const float          in_inter
);

// 与Python接口对接的反向alpha计算函数
torch::Tensor dense2alpha_backward(
    torch::Tensor&  in_grads,
    torch::Tensor&  in_alpha,  
    const float     in_inter
);

// 与Python接口对接的前向weight计算函数
std::vector<torch::Tensor> alpha2weight_forward(
    torch::Tensor& in_alpha,        // 输入的 alpha 值
    torch::Tensor& in_rayid,        // 每个采样点所在光线的 ID
    const uint32_t in_nrays         // 输入光线的条数
);

// 与Python接口对接的反向weight计算函数
torch::Tensor alpha2weight_backward(
    torch::Tensor& in_alpha,        // 输入的alpha值
    torch::Tensor& in_raysw,        // 每个采样点对应的权重
    torch::Tensor& in_raysT,        // 每个采样点对应的透射率T值
    torch::Tensor& in_lasta,        // 输入每条光线最终剩余透射率
    torch::Tensor& ii_st,           // 每条光线的起始采样点索引
    torch::Tensor& ii_ed,           // 每条光线的结束采样点索引
    const uint32_t in_nrays,        // 输入光线的条数
    torch::Tensor& in_gradw,        // 上游对每个样本权重的梯度
    torch::Tensor& in_gradl         // 上游对每条光线末端透射率的梯度
);