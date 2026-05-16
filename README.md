# 版本说明

## 网盘资源链接
该工程所有阶段性数据：[ENRF](https://pan.baidu.com/s/1ZUQTPPjjhQlotCsGZ4zssA?pwd=ENRF)

## 20260202基础V1.0说明
1. Hash + mlp + ray_marching 的基础原型代码；
2. 当前是 den Hash + color Hash + mlpx2 的组合结构；
3. 定相机渲染质量一般，细节渲染质量差，还在dedbug的原始版本；
4. Hash、体渲染部分使用了cuda，有cuda源码。

## 20260515基础V2.0说明
1. 在源码的基础上稳定支持了Synthetic、MipNeRF360的数据训练；
2. 稳定支持2D图像对齐任务；
3. 该阶段的训练结果和一些数据保存在网盘里面。
4. 添加了多卡训练指令说明：

```
# 用 GPU 0,1,2 三张卡
CUDA_VISIBLE_DEVICES=0,1,2 python -m torch.distributed.run --standalone --nproc_per_node=3 main.py --train
```

## 20260515基础V2.1说明
1. 在2.0基础上添加了位姿优化，能量位姿优化两个部分；
2. 感觉目前的版本不能很好支持联合优化，因为哈希冲入本身可以容错；
3. 先保存版本，后面改成三维网格。