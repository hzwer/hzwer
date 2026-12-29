# [大模型 22] VAR 团队新作：Infinity∞: 高分辨率图像合成的按位自回归建模的扩展

2024-12-06 · [知乎原文](https://zhuanlan.zhihu.com/p/11145240604)

接上文：[[大模型 21] 大模型的词表还不够大](https://zhuanlan.zhihu.com/p/5144234086)，下一篇 [[大模型 23] 两秒视频表示为 32 个 Diffusion-Compressed Deep Token](https://zhuanlan.zhihu.com/p/11586141743)

瓜吃饱饱以后，打算把 VAR 相关的论文找来读读

这篇昨天新出的，论文链接：[Infinity∞: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2412.04431)，代码：[https://github.com/FoundationVision/Infinity](https://link.zhihu.com/?target=https%3A//github.com/FoundationVision/Infinity)

这篇论文目标还是生成高分辨率逼真的图像，核心技术是 “位级别的预测框架，结合无限词汇量的分词器和分类器，以及位级别的自纠正机制”，听起来很创新

论文提出的第一个想法，是从对比传统分词器和“无限词汇分类器”

![](https://pic4.zhimg.com/v2-0063468135bb181dbfa18dcc51ce688f_r.jpg)

我们把连续特征按符号量化成量化特征（二进制），变成 token index 时，如果直接看成十进制，就会把本来两个相近的特征，看得特别远；换句话说，传统分词方法在特征上的微小扰动会导致 token index 的急剧变化

如果我们用 n 个二进制位表示一个 token index，词表空间就会是 2^n

这里感觉是把 Magvit-v2 的 Lookup-Free 找个容易理解的视角说一下，这样得到了一个所谓了无限大词表 (2^64)

### Infinity 架构

在训练阶段，一个样本由一个文本提示t和一个真实图像I组成。视觉分词器首先将图像I编码为一个特征图，然后，将特征图F量化为K个多尺度残差图（分辨率逐渐增大）。预测的时候，要得到所有残差图结果累加在一起，恢复出一个特征图

![](https://pic2.zhimg.com/v2-8b7c4460998198913ffad2b0a3a00d3f_r.jpg)

这部分看起来是一个 VAR + Magvit-v2，原文也说 “与VAR不同，Infinity 使用位标签进行下一尺度的预测”

实现就是把 VAR 中的 VQ 量化换成 Magvit-v2 的 look-up free 量化，或者是 6 月出的另一篇量化方法 [Binary Spherical Quantization](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2406.07548)，总之就是把十进制 index 变成某种二进制 index

**teacher-forcing 的弱点**：在训练自回归语言大模型的时候，对每个 token 来说，是以之前的所有 token 标注为条件生成并计算损失的。这篇论文说，视觉中的下一步尺度预测与语言中的下一词预测有很大的不同。具体来说，我们无法解码完整的图像，直到所有尺度的残差 Rk 都被获取到。论文发现，teacher-forcing 为视觉生成带来了严重的训练-测试差异。特别是使得 Transformer 只能在每个尺度上精炼特征，而没有能力识别和纠正错误。在前几个尺度上犯的错误会在后续尺度上被传播和放大，最终破坏生成的图像。如下图

![](https://pic4.zhimg.com/v2-0f62ad5cebf35f9230cbc45d5b58435d_r.jpg)

**位级自校正（BSC）**：通过随机翻转 ![\bm{R}_k](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_k) 中的位，以均匀采样的概率从 ![[0, p]](https://www.zhihu.com/equation?tex=%5B0%2C+p%5D) 中获得，来生成

![\bm{R}_k^{flip}](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_k%5E%7Bflip%7D)，模拟在第 k个尺度预测中犯下的不同强度的错误。这是位级自校正的关键部分。

![\bm{R}_k^{flip}](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_k%5E%7Bflip%7D) 包含错误，而 ![\bm{R}_k](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_k)不包含。在将 ![\bm{R}_k](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_k)替换为 ![\bm{R}_k^{flip}](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_k%5E%7Bflip%7D)作为第 k 个尺度的预测后，我们重新计算 Transformer 的输入 ![\widetilde{\bm{F}}_k](https://www.zhihu.com/equation?tex=%5Cwidetilde%7B%5Cbm%7BF%7D%7D_k) 。此外，我们执行重新量化以获得新的标签 ![\bm{R}_{k+1}](https://www.zhihu.com/equation?tex=%5Cbm%7BR%7D_%7Bk%2B1%7D) 。

我理解简单来说就是在训练的时候加增广，因为学习的是残差，label 也要跟着变一下。

BSC 通过修改 Transformer 的输入和标签来实现，它既不增加额外的计算成本，也不破坏原始的并行训练特性。每个尺度都经历相同的随机翻转和重新量化过程。Transformer 将部分随机翻转的特征作为输入，考虑了预测错误。重新量化的位标签使 Transformer 能够自动纠正在前几个预测中犯的错误。通过这种方式，使 Infinity 具备了自校正能力。

![](https://picx.zhimg.com/v2-f782add9f8f6ee4789cd9e1f347cd085_r.jpg)

**动态长宽比和位置编码**：Infinity 能够生成具有各种长宽比的照片级真实图像，这与 VAR 只能生成正方形图像有显著不同。生成各种长宽比图像的主要障碍在于两个方面：

1. **定义残差图的高度和宽度**：

- 在补充材料中，预先定义了一个尺度列表，也称为尺度调度，为每个长宽比定义了

![\{(h_1^r, w_1^r), \ldots, (h_K^r, w_K^r)\}](https://www.zhihu.com/equation?tex=%5C%7B%28h_1%5Er%2C+w_1%5Er%29%2C+%5Cldots%2C+%28h_K%5Er%2C+w_K%5Er%29%5C%7D) 。

- 确保每个元组 ![(h_k^r, w_k^r)](https://www.zhihu.com/equation?tex=%28h_k%5Er%2C+w_k%5Er%29) 的长宽比大约等于 r，特别是在后几个预测尺度上。

- 对于同一尺度 k 的不同长宽比，保持 ![h_k^r \times w_k^r](https://www.zhihu.com/equation?tex=h_k%5Er+%5Ctimes+w_k%5Er) 的面积大致相等，以确保训练序列长度大致相同。

2. **设计一种能够处理不同尺度和长宽比特征的分辨率感知位置编码方法**：

- 在每个尺度上应用 RoPE2d 来保留图像的固有 2D 结构。

- 此外，利用可学习的尺度嵌入来避免不同尺度特征之间的混淆。

- 与应用于特征的可学习绝对位置编码（APE）相比，应用于尺度的可学习嵌入具有更少的参数，能够适应不同的序列长度，并且更容易优化。

总之就是在数据构建上考虑不同尺度，并且在结构上选择能适应不同分辨率的位置编码

### 实验

**数据：**预训练数据集是通过收集和清理开源学术数据集（如 LAION、COYO、OpenImages）构建的。利用光学 OCR 模型和水印检测模型来过滤掉那些文本过多或有水印的不理想图像。此外，还使用 Aesthetic-V2 来过滤掉那些美学分数低的图像。

**实现：**Infinity 将文本到图像的任务重新定义为一个从粗到细的、下一步尺度预测任务。与它的架构相一致，本文提出了一种渐进式的训练策略。具体来说，首先在 256 分辨率的预训练数据集上，使用 2B 参数的 Infinity 进行训练，共进行 150k 次迭代，批大小为 4096，学习率为 6e-5。然后，切换到 512 分辨率，使用相同的超参数进行 110k 次迭代。接下来，在 1024 分辨率下，使用一个更小、更高质量的数据集对 Infinity 进行微调。在这个阶段，使用批大小为 2048、学习率为 2e-5 的参数，对 Infinity 进行 60k 次迭代的训练。所有训练阶段都使用了具有不同长宽比的图像。

定性评价上，特别考虑指令跟随和美学特性

![](https://picx.zhimg.com/v2-5b3b3d75b9ba32afe9ab793dda34174d_r.jpg)

推理速度也略胜相关开源模型

然后论文继续讨论了一些组件的放缩

**无限词汇分类器有利于生成**

把词表大小不断放大，效果能超过基于连续表征的 SD VAE

![](https://picx.zhimg.com/v2-e78da13cfb8aebf9b58ce02d8febeac3_r.jpg)

**词汇量扩展**

对于小型模型（125M 和 361M），词汇量为 2^16 时收敛更快，结果更好。然而，当我们将 Transformer 扩展到 2.2B 时，词汇量为 2^32 的 Infinity 在 40K 次迭代后超过了词汇量为 2^16的 Infinity

**扩展 Transformer 有利于生成**

在将模型大小从 125M 扩展到 4.7B 时，验证损失与评估指标之间存在几乎线性的相关性

![](https://pic2.zhimg.com/v2-dc4594a43d5107e11c44efafc1a256a5_r.jpg)

视觉效果提升，就不展开细说了

![](https://pic3.zhimg.com/v2-39e1d9395f9cc8d263f37284ec579190_r.jpg)

消融实验还有一些 BSC 和推理超参数配置

### 思考

VAR 和把 VAR 改造成适应任意长宽这部分好理解

把词表搞成无限大的并且基于此构建二进制学习 loss 和 BSC 增广的学习方式，这部分感觉像是在发明一种 int 表示浮点数的方法，这样就可以直接套自回归框架

一个无限大的词表感觉就是浮点诶，或者至少和延长序列长度很等价，在图像生成任务上为什么需要特别研究这个呢

评论区有没有大佬能给我指点迷津？
