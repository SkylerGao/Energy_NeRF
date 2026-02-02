#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "src/hash_enc_fd.h"
#include "src/hash_enc_bd.h"
#include "src/render_fd.h"
#include "src/render_bd.h"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be a contiguous tensor")
#define CHECK_IS_INT32(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Int, #x " must be an int tensor")
#define CHECK_IS_INT64(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Long, #x " must be an int tensor")
#define CHECK_IS_FLOATING32(x) TORCH_CHECK(x.scalar_type() == at::ScalarType::Float, #x " must be a float32 tensor")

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
    c10::optional<torch::Tensor>& in_jacob)    // 输出哈希特征对位置的梯度（可能没有）
{
    // 检查数据是否在CUDA上
    CHECK_CUDA(in_means);
    CHECK_CUDA(in_embds);
    CHECK_CUDA(in_offst);
    CHECK_CUDA(ot_encod);
    if (in_jacob.has_value()) CHECK_CUDA(in_jacob.value());
    
    // 检查数据是否连续存储
    CHECK_CONTIGUOUS(in_means);
    CHECK_CONTIGUOUS(in_embds);
    CHECK_CONTIGUOUS(in_offst);
    CHECK_CONTIGUOUS(ot_encod);
    if (in_jacob.has_value()) CHECK_CONTIGUOUS(in_jacob.value());

    // 检查数据是否满足指定的类型
    CHECK_IS_FLOATING32(in_means);
    CHECK_IS_FLOATING32(in_embds);
    CHECK_IS_FLOATING32(ot_encod);
    CHECK_IS_INT32(in_offst);
    if (in_jacob.has_value()) CHECK_IS_FLOATING32(in_jacob.value());

    // 注意，仅仅支持float32类型的相关计算
    grid_encode_forward_cuda(in_means.data_ptr<float>(), 
                             in_embds.data_ptr<float>(), 
                             in_offst.data_ptr<int>(), 
                             in_batch,
                             in_dimen,
                             ft_dimen,
                             in_level,
                             in_baser,
                             lg_scale,
                             in_intrp,
                             in_align,
                             ot_encod.data_ptr<float>(),
                             in_jacob.has_value() ? in_jacob.value().data_ptr<float>() : nullptr);

}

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
    c10::optional<at::Tensor> gd_means)             // 输出到采样点位置的梯度（可能没有） 
{
    // 检查数据是否在CUDA上
    CHECK_CUDA(in_grads);
    CHECK_CUDA(in_means);
    CHECK_CUDA(in_offst);
    CHECK_CUDA(gd_embds);
    if (in_jacob.has_value()) CHECK_CUDA(in_jacob.value());
    if (gd_means.has_value()) CHECK_CUDA(gd_means.value());
    
    // 检查数据是否连续存储
    CHECK_CONTIGUOUS(in_grads);
    CHECK_CONTIGUOUS(in_means);
    CHECK_CONTIGUOUS(in_offst);
    CHECK_CONTIGUOUS(gd_embds);
    if (in_jacob.has_value()) CHECK_CONTIGUOUS(in_jacob.value());
    if (gd_means.has_value()) CHECK_CONTIGUOUS(gd_means.value());

    // 检查数据是否满足指定的类型
    CHECK_IS_FLOATING32(in_grads);
    CHECK_IS_FLOATING32(in_means);
    CHECK_IS_INT32(in_offst);
    CHECK_IS_FLOATING32(gd_embds);
    if (in_jacob.has_value()) CHECK_IS_FLOATING32(in_jacob.value());
    if (gd_means.has_value()) CHECK_IS_FLOATING32(gd_means.value());

    // 反向传播函数
    // 注意，仅仅支持float32类型的相关计算
    grid_encode_backward_cuda(in_grads.data_ptr<float>(), 
                              in_means.data_ptr<float>(), 
                              in_offst.data_ptr<int>(), 
                              in_batch,
                              in_dimen,
                              ft_dimen,
                              in_level,
                              in_baser,
                              lg_scale,
                              in_intrp,
                              in_align,
                              gd_embds.data_ptr<float>(),
                              in_jacob.has_value() ? in_jacob.value().data_ptr<float>() : nullptr,
                              gd_means.has_value() ? gd_means.value().data_ptr<float>() : nullptr);
    
}

// 与Python接口对接的前向alpha计算函数
torch::Tensor dense2alpha_forward(
    const torch::Tensor& in_dense,
    const float          in_inter
)
{
    // 定义线程和块
    const uint32_t threads = 512;
    const uint32_t in_numbs = in_dense.size(0);
    const int blocks = (in_numbs + threads - 1) / threads;

    // 直接在GPU上初始化tensor
    torch::Tensor ot_alpha = torch::empty_like(in_dense, at::MemoryFormat::Contiguous);
    
    if (in_numbs == 0) return {ot_alpha};
    
    // 检查数据是否在CUDA上
    CHECK_CUDA(in_dense);
    
    // 检查数据是否连续存储
    CHECK_CONTIGUOUS(in_dense);

    // 检查数据是否满足指定的类型
    CHECK_IS_FLOATING32(in_dense);

    // 注意，仅仅支持float32类型的相关计算
    dense2alpha_cuda_fd<<<blocks, threads>>>(in_dense.data_ptr<float>(),
                                             in_inter,
                                             in_numbs,
                                             ot_alpha.data_ptr<float>());

    return ot_alpha;
}

// 与Python接口对接的反向alpha计算函数
torch::Tensor dense2alpha_backward(
    torch::Tensor&  in_grads,
    torch::Tensor&  in_alpha,  
    const float     in_inter
)
{
    const uint32_t in_numbs = in_alpha.size(0);
    torch::Tensor ot_grads = torch::empty_like(in_alpha, at::MemoryFormat::Contiguous);
    const int threads = 512;
    const int blocks = (in_numbs + threads - 1) / threads;

    if (in_numbs == 0) return ot_grads;
    
    // 检查数据是否在CUDA上
    CHECK_CUDA(in_grads);
    CHECK_CUDA(in_alpha);
    
    // 检查数据是否连续存储
    CHECK_CONTIGUOUS(in_grads);
    CHECK_CONTIGUOUS(in_alpha);

    // 检查数据是否满足指定的类型
    CHECK_IS_FLOATING32(in_grads);
    CHECK_IS_FLOATING32(in_alpha);

    // 注意，仅仅支持float32类型的相关计算
    dense2alpha_cuda_bd<<<blocks, threads>>>(in_grads.data_ptr<float>(),
                                             in_alpha.data_ptr<float>(),
                                             in_inter,
                                             in_numbs,
                                             ot_grads.data_ptr<float>());
    
    return ot_grads;
}

// 根据每个采样点的ID为每个光线记录开始和结束的索引
__global__ void set_i_for_segment_start_end(
    int64_t *__restrict__ in_rayid,         // 每个采样点所在光线的ID ray_id:[X]
    const int             in_numbs,         // 采样点的数量
    int64_t *__restrict__ ii_st,            // 记录开始的容器
    int64_t *__restrict__ ii_ed)            // 记录结束的容器
{
    // 每个线程对应一个采样点的位置
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (in_numbs == 0) return;

    // 处理第一个 
    if (idx == 0) ii_st[in_rayid[0]] = 0;

    // 如果当前的线程在采样点数量范围内，并且当前采样点的光线ID与前一个采样点的光线ID不同，则记录开始和结束索引
    if (0 < idx && idx < in_numbs && in_rayid[idx] != in_rayid[idx - 1])
    {
        // 记录当前的线程号
        ii_st[in_rayid[idx]] = idx;
        ii_ed[in_rayid[idx - 1]] = idx;
    }

    // 处理最后一个
    if (idx == in_numbs - 1) ii_ed[in_rayid[in_numbs - 1]] = in_numbs;
}

// 与Python接口对接的前向weight计算函数
std::vector<torch::Tensor> alpha2weight_forward(
    torch::Tensor& in_alpha,        // 输入的 alpha 值
    torch::Tensor& in_rayid,        // 每个采样点所在光线的 ID
    const uint32_t in_nrays         // 输入光线的条数
)
{
    const uint32_t in_numbs = in_alpha.size(0);
    const uint32_t threads = 512;

    // 检查数据是否在CUDA上
    CHECK_CUDA(in_alpha);
    CHECK_CUDA(in_rayid);
    
    // 检查数据是否连续存储
    CHECK_CONTIGUOUS(in_alpha);
    CHECK_CONTIGUOUS(in_rayid);

    // 检查数据是否满足指定的类型
    CHECK_IS_FLOATING32(in_alpha);
    CHECK_IS_INT64(in_rayid);

    torch::Tensor ot_raysw = torch::zeros_like(in_alpha);
    torch::Tensor ot_raysT = torch::ones_like(in_alpha);
    torch::Tensor ot_lasta = torch::ones({in_nrays, 1}, in_alpha.options());
    torch::Tensor ii_st = torch::zeros({in_nrays}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    torch::Tensor ii_ed = torch::zeros({in_nrays}, torch::dtype(torch::kInt64).device(torch::kCUDA));

    if (in_numbs == 0) return {ot_raysw, ot_raysT, ot_lasta, ii_st, ii_ed};

    // 根据每个采样点的ID为每个光线记录开始和结束的索引
    set_i_for_segment_start_end<<<(in_numbs + threads - 1) / threads, threads>>>(in_rayid.data_ptr<int64_t>(), 
                                                                                   in_numbs, 
                                                                                   ii_st.data_ptr<int64_t>(), 
                                                                                   ii_ed.data_ptr<int64_t>());

    // alpha转weight的核心计算
    const int blocks = (in_nrays + threads - 1) / threads;
    alpha2weight_cuda_fd<<<blocks, threads>>>(in_alpha.data_ptr<float>(),       // 输入的alpha值
                                              in_nrays,                         // 输入光线的条数
                                              ii_st.data_ptr<int64_t>(),        // 每条光线的起始采样点索引
                                              ii_ed.data_ptr<int64_t>(),        // 每条光线的结束采样点索引
                                              ot_raysw.data_ptr<float>(),       // 输出的权重值
                                              ot_raysT.data_ptr<float>(),       // 输出的透射率T值
                                              ot_lasta.data_ptr<float>());      // 每条光线最终剩余透射率（背景权重）

    return {ot_raysw, ot_raysT, ot_lasta, ii_st, ii_ed};
}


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
)
{
    torch::Tensor ot_grads = torch::zeros_like(in_alpha);
    if (in_nrays == 0) return ot_grads;

    const uint32_t threads = 512;
    const uint32_t blocks = (in_nrays + threads - 1) / threads;
    // alpha反传weight的核心计算
    alpha2weight_cuda_bd<<<blocks, threads>>>(in_alpha.data_ptr<float>(),
                                            in_nrays,
                                            ii_st.data_ptr<int64_t>(),
                                            ii_ed.data_ptr<int64_t>(),
                                            in_raysw.data_ptr<float>(),
                                            in_lasta.data_ptr<float>(),
                                            in_raysT.data_ptr<float>(),
                                            in_gradw.data_ptr<float>(),
                                            in_gradl.data_ptr<float>(),
                                            ot_grads.data_ptr<float>());
    return ot_grads;
}

