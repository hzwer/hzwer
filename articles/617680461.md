# [CVPR2023 Highlight] 用于视频预测的动态多尺度体素流网络

2023-03-28 · [知乎原文](https://zhuanlan.zhihu.com/p/617680461)

这是我们组在 CVPR23 被录用的论文之一：[A Dynamic Multi-Scale Voxel Flow Network for Video Prediction](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2303.09875)

Github: [https://github.com/megvii-research/CVPR2023-DMVFN](https://link.zhihu.com/?target=https%3A//github.com/megvii-research/CVPR2023-DMVFN)

本文是它的中文版本（参考文献省略），用 chatgpt 辅助翻译（[生成指南](https://zhuanlan.zhihu.com/p/617920524)）

pdf 链接：[Google Drive](https://link.zhihu.com/?target=https%3A//drive.google.com/file/d/1mzJipcWRd1wcpphSIUOszzgxMWMFx40D/view%3Fusp%3Dsharing)

简介：根据现有的视频帧预测未来的视频帧是一个运动理解和表示学习中的重要任务。先进的深层神经网络极大地提高了视频预测的性能，然而大多数现有方法需要大模型和额外的输入（对应的分割图或者深度图）来预测未来帧。为了更高的效率和更广泛的应用，我们提出动态多尺度体素流网络（Dynamic Multi-scale Voxel Flow Network，DMVFN），DMVFN 仅需要图片帧输入，以相当低的计算成本实现了最先进的视频帧预测性能。DMVFN 的核心是一个可微分的路由模块，它可以有效地感知视频帧的运动规模，在推理阶段自适应地选择适当的子网络。DMVFN 的计算量只有经典的深度体素流方法 DVF 的三十分之一，并且在画面质量上超过了最新的基于迭代的 OPT 算法。

![](https://pic1.zhimg.com/v2-5f310c83d9ea5034aad70626772bf0e8_r.jpg)![](https://pic3.zhimg.com/v2-149a9c2f855db4d7d487fd10ea924464_r.jpg)![](https://pic3.zhimg.com/v2-c19c3d6bbb36b00850d50b741535147c_r.jpg)![](https://pic3.zhimg.com/v2-4661f4930f217efa18f565136f5362f0_r.jpg)![](https://pica.zhimg.com/v2-fc838d73f2c2be10b3ade01a07d3c17e_r.jpg)![](https://pic1.zhimg.com/v2-55574d767fc2c46bcd4776c7fb01db92_r.jpg)![](https://picx.zhimg.com/v2-ca4395d9ceb0ab3c43ba07178c9cc683_r.jpg)![](https://pica.zhimg.com/v2-fdf2769986aab90120f598f8d659896e_r.jpg)![](https://pic4.zhimg.com/v2-a0d413156b51672a664d592ff4f83c67_r.jpg)![](https://pic3.zhimg.com/v2-9edd73e1c389f577350d27c212513afc_r.jpg)![](https://pica.zhimg.com/v2-d9fd8233e9edcbe6ebd6c8fc0c8a4320_r.jpg)![](https://pic1.zhimg.com/v2-11c938a6ce336fc973647a4541282aca_r.jpg)![](https://pica.zhimg.com/v2-233de28b6efee110cc7a5a76fcf62a1c_r.jpg)![](https://pic4.zhimg.com/v2-b906f4f4ec20a2c1e666b31281b65031_r.jpg)
