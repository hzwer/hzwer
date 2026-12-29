# [大模型 16] 自回归模型做生成和高效视觉 tokenizer：Llamagen 和 TokenPacker

2024-07-04 · [知乎原文](https://zhuanlan.zhihu.com/p/707014298)

接上文：[如何评价UC伯克利提出的LVM，计算机视觉的GPT时刻来了吗？](https://www.zhihu.com/question/633213568/answer/3549890591)下一篇：[[大模型 17] Llama3 / qwen2 自动生成 prompt，拿点 prompt 能算偷吗？MAGPIE](https://zhuanlan.zhihu.com/p/708090531)

最近对 Autoregressive Model 感兴趣，刷到一些好论文，都是非常近期的（24年6-7月）：[Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2406.06525) 和 [TokenPacker: Efficient Visual Projector for Multimodal LLM](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2407.02392)，相关 AI 总结由[跃问](https://link.zhihu.com/?target=https%3A//yuewen.cn/chats/new)生成。

![](https://pica.zhimg.com/v2-092a6ceb8253cf54b2f45fac33555b9a_r.jpg)

原作者解读：[孙培泽：Llamagen: 基于Llama自回归模型的图像生成](https://zhuanlan.zhihu.com/p/702871382)

深度学习时代常常发生这样的事情，拿出一个若干年前算法，搭配上最新的训练流程和数据，或者加一些 trick，又成了 SoTA

如果成不了 SoTA，细究它和 SoTA 的区别也是一个很好的研究

这篇论文还有另一个出发点，搞一个开源工作，在图像生成这边整合先前 AR 项目的资源，看起来还是会很受欢迎的，发布三周现在已经将近 1k star 了。发布的模型从 100M 到 3B 大小

作者提出，一个现代的图像生成模型，三个关键组件是 tokenizer、一个 scalable 的网络结构、高质量的训练数据

tokenizer：要更大的词表，词表的向量维度不要太高，一张图片表示成越多 token 重建越好；做多模态工作时 tokenizer 的选择往往很重要，因为每改一次可能要把所有训练数据重生成一遍

网络结构：直接用 LLaMa

训练数据：LAION-COCO 的 50M 子集，256x 分辨率，经过一定筛选；二阶段微调的时候用私有的 10M 高质量512x数据

## 实验

图片 tokenizer，在 ImageNet 上训练一个 70M 大小的，只训 40epoch，加了 GAN 损失

![](https://pic3.zhimg.com/v2-7c25a79399a9d1b1a84db9c38d1efdce_r.jpg)

这里有几个超参，如果词表的向量维度特别大，应该不太好训练；而词表大小从 8192 到 16384 也好了挺多；一张图表示成更多的 token 会显著地改进重建效果，但太大了可能其他任务就很难用了

在 COCO 上评测这些 tokenizer，看起来至少不差于 SD-VAE 这种连续表征了：

![](https://pica.zhimg.com/v2-9067e0c7e89709174b4b95a5ba93f1f6_r.jpg)

这里有个坑，即是否能学出一种离散表征，兼顾图像重建和理解？因为直觉上重建意味着要记很多细节，而理解却意味着要对信息进行压缩，否则压力就给到下游组件，二者目标不太一样

### 以类别为条件的图像生成

![](https://pic2.zhimg.com/v2-7bbcab2e962ef582ade908f96f66cc25_r.jpg)

imagenet 上的标准实验，LlamaGen 表现出了相当强的竞争力

![](https://pic2.zhimg.com/v2-05acae3b77986e52ec93d9f101eab6c1_r.jpg)

一张图表示为更多的 token 数时，看起来需要更大的生成模型才能学的更好

没有 Classifier-Free Guidance 的 AR 生成模型非常差？

### 文生图

二阶段高质量高分辨率图片训练，让文生图结果有更多的细节：

注意到这一步训练的时候，tokenizer 也会在 LAION-COCO 和私有数据上微调一下

![](https://pic2.zhimg.com/v2-8e694c215c16791fdcdfe1ee78c30f25_r.jpg)

附录里有更多长文本输入的结果：

![](https://pica.zhimg.com/v2-0e44f9f7aa64e789d88f21a05330d7d4_r.jpg)

体验地址：[https://huggingface.co/spaces/FoundationVision/LlamaGen](https://link.zhihu.com/?target=https%3A//huggingface.co/spaces/FoundationVision/LlamaGen)

## 高效视觉 tokenizer：TokenPacker

原作者解读：[sunshine.lwt：多模态大模型中高质量视觉token压缩方法-TokenPacker](https://zhuanlan.zhihu.com/p/707021763?utm_psn=1792325912013967360)

TokenPacker可以实现在压缩为64 （1/9）个token的情况下实现了与原始LLaVA-1.5（576）相近的平均多模态性能表现

tokenpacker 看起来是一个多尺度的把视觉特征变成离散 token 的网络：

![](https://pica.zhimg.com/v2-a19e1374ea989dedcf64a7ad3d8ef8cc_r.jpg)![](https://picx.zhimg.com/v2-d1e07c5df10b95deeb6ae44ce6c077b7_r.jpg)

主要思想是一个将视觉特征（CLIP-ViT-L 多层特征）下采样的分支构建低分辨率的特征，然后将对应的高分辨率子区域的视觉信息交互注射（point-region cross attension）到对应像素，可以看下左图直观理解：

![](https://pic3.zhimg.com/v2-cb5066b3ff8beeab8277bb9866890170_r.jpg)

而且在高分辨率图取子区域的时候，尽可能少 padding 以及保留原始长宽比

### 实验

第一部分实验在 336x 分辨率做，用 LLaVa-1.5 的训练设置，Mini-Gemini 2.7M 训练数据，tokenizer 会先在 CC-595K 数据集上训练

测试基准包括综合理解，视觉问答等，对比 7B 和 13B 的 LLaVa-1.5，仅需要 1/4 的 token 表示即取得相当性能，在 36token 情况下比起同类工作 LLaVA-PruMerge 压得更多，性能更好：

![](https://pic3.zhimg.com/v2-e899111e4c482b03ebe5f3f659ea5bd2_r.jpg)

对于大分辨率的实验，在 1/4，1/9，1/16 的 token 压缩比下实验，分辨实验了 1088x 和 1344x 分辨率

1088x 分辨率时，大约 1/3 的 token 数达到和 LLaVA-NeXT、Mini-Gemini-HD 相当的效果

1344x 分辨率时，Token Packer 的 OCR 相关任务水平比较突出

![](https://picx.zhimg.com/v2-619283f3a70a55a08ec8c5ac7be6ebb5_r.jpg)
