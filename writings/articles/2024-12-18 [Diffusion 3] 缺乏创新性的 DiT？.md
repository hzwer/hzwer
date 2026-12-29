# [Diffusion 3] 缺乏创新性的 DiT？

2024-12-18 · [知乎原文](https://zhuanlan.zhihu.com/p/13328906158)

接上文：[[Diffusion 2] 整流流 Rectified Flow 理论简介](https://zhuanlan.zhihu.com/p/9361591521)

![](https://pic2.zhimg.com/v2-5a21098b5d6dc83340d93abb20441575_r.jpg)

最近在训一个 Diffusion 模型，用 UNet + Attention 效果挺好，但是看起来继续堆算力提升有限，想从社区薅点预训练，一看全是 DiT

好不容易抄好了一个 DiT，开训感觉 loss 就不怎么动的样子

搞深度学习搭积木还是得把积木大概有个了解，因此来读一下 DiT 论文 [Scalable Diffusion Models with Transformers](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2212.09748v2)

一作 William Peebles 2019 年 GAN 时代就在做图像生成了，目前在 OpenAI 做相关方向

CVPR21 就有 [VQGAN + Transformer](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content/CVPR2021/papers/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.pdf) 的论文，但是后来 DDPM 成为生成模型前沿后，可能是 UNet 比较适合去噪任务，Transformer 并没有快速成为主流

这篇论文目标是做一个在 latent 空间上，替代 UNet 的 Transformer 模型，并且通过架构设计和选择，找到可扩展（通过增加Transformer的深度 / 宽度或增加输入token的数量放大模型，取得更好性能）的实现

![](https://pic2.zhimg.com/v2-f2d71206a78c2d977276cc59e6e8e46b_r.jpg)

主图画了一个 latent 空间的 Diffusion 架构，以及结合条件的三种变体，最终用 adaptive layer norm 添加条件的效果是最好的

我是这么理解的，因为论文一般着重需要描述和前人的增量部分，大家就喜欢研究这种即插即用的组件，不然很难描述自己是怎么从一堆架构选择中做了一个自己的模型的

在 latent 空间上做的 Diffusion (LDM)，比在像素空间做的 ADM，有更高的起点，所以 DiT 的实验以此为起点

就不考虑 VAE 的改动，一个固定的 encoder 把图片投到 latent 空间，Diffusion 处理之后由固定 decoder 解码回像素空间

经过 encoder 以后，一张 ![256*256*3](https://www.zhihu.com/equation?tex=256%2A256%2A3) 的图就变成了 ![32*32*4](https://www.zhihu.com/equation?tex=32%2A32%2A4) ，然后大小为 ![p*p](https://www.zhihu.com/equation?tex=p%2Ap) 的一个 patch 转成一个 token，其中 p 是一个不影响模型参数量的超参数 (2, 4, 8 选一个）

然后后面都是标准 transformer 处理

所以本文其实探索的内容非常简单，就是 patch 大小，模型架构选择和模型尺寸的影响

突然非常理解为什么 cvpr 审稿人会拒这个论文了，工作量感觉全在拉资源做实验上

训练细节：在ImageNet 256×256和512×512分辨率的数据集上训练。初始化最后一层线性层为0，其他初始化都与ViT一致。训练模型采用AdamW，学习率1e-4，no weight decay，batch size为256，数据增广仅有水平翻转。无需学习率warmup和正则化。实验结果使用EMA model（decay 0.9999）。

结构上，把条件用 adaLN 的方式注入给网络比较好，-Zero 就是把残差分支的初始化改了一下：

![](https://pica.zhimg.com/v2-39c584f399dde74aaff622f8ed89bf20_r.jpg)

其它部分就是说模型越大越好，作者设计了四种尺寸的模型，XL 是 S 的 20 倍

![](https://pic1.zhimg.com/v2-b5a5bb1fa7de89a4048990213f88d4da_r.jpg)![](https://pic1.zhimg.com/v2-70c5860249d58e30dac81d7b1b01b192_r.jpg)

这十二个模型可视化上也能看出区别：

![](https://pic1.zhimg.com/v2-398f212ca037f75ea9d827627f32b8cc_r.jpg)

我们还能得到一些经验，一是模型的量化指标 FID（附录中说对于其它指标也成立）和模型计算量非常相关，第二是当投入算力很大的时候，选择大计算量模型效果更好，三是小模型在推理的时候把采样步数增加很多，也不能弥补本身和大模型的差距

![](https://pic4.zhimg.com/v2-f204e2c4ed59bc579248559d6b667689_r.jpg)

和其他方法的指标对比

![](https://pic4.zhimg.com/v2-7d9b76ec556151e43cb75325f170f201_r.jpg)

总结：文章提出DiTs结构进行扩散模型图像生成，在Gflops与Stable Diffusion相当的DiTs-XL/2的结构上，把ImageNet 256×256数据集上的FID指标优化到了2.27，达到了SOTA的水平

我感觉这篇选了个不错的题，开源也搞的不错

不足在于做的 benchmark 比较单一，主要成果是报告 DiT 这种结构能 scale up，看起来确实太工程了一些
