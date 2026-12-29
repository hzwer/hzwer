# 一些基础模型老 paper 阅读 (ResNext, RegNet, ACNet, RepVGG, RepSR, DBB, OREPA, NAFNet)

2024-05-11 · [知乎原文](https://zhuanlan.zhihu.com/p/697225500)

这些是我两年前在旷视的时候写的，很久没做相关方向，存个档，都快是远古科技了

当时是在做插帧模型设计，想看点论文找灵感，后来做了一篇论文，做的是时空超分的动态模型设计，可惜社区对小领域的模型设计兴趣不高，只中了 WACV：[https://arxiv.org/pdf/2310.17294](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2310.17294)

每篇的一句话总结 from [跃问](https://link.zhihu.com/?target=http%3A//stepchat.cn/)：

![](https://picx.zhimg.com/v2-1114349c6a709592e2abd2d04915fbc7_r.jpg)

## ResNext

[Aggregated Residual Transformations for Deep Neural Networks](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/1611.05431)

这篇是 ResNext，kaiming 名字挂在最后

AlexNet 曾经把网络分成两组，发现一组倾向于学习黑白的信息，而另一组倾向于学习到彩色的信息

分割 - 变换 - 合并

![](https://picx.zhimg.com/v2-779e35362bfc0270304d27a0d8035357_r.jpg)

对于分组，文中是这么说的 “Multi-head attention allows the model to jointly attend to information from different representation subspaces.”

对比 inception 和 ResNeXt，可以看到 ResNeXt的分支是同构的

![](https://picx.zhimg.com/v2-eab1b7bc6a987ead93620aff359a2da9_r.jpg)

## Regnet

[Designing network design spaces](https://link.zhihu.com/?target=https%3A//scholar.google.com/citations%3Fview_op%3Dview_citation%26hl%3Dzh-CN%26user%3DUKpinl8AAAAJ%26citation_for_view%3DUKpinl8AAAAJ%3A2osOgNQ5qMEC)

Ilija 和 kaiming 的 RegNet，主要是总结一种新的模型设计范式，即设计一个好的搜索空间，在里面随机采出的一簇模型平均性能都很好

**设计空间设计**

![](https://pic4.zhimg.com/v2-82027580c613cb9ddaae66a23129720f_r.jpg)

不断缩小设计空间，使得该空间内模型的平均性能提升

![](https://pic3.zhimg.com/v2-2d619a0a4188632ed6f21719fb801ade_r.jpg)

设计空间的评价方式：采 500 个模型，每个模型训 10 epoch

**网络基本设计**

设计目标：

* 简化设计空间结构
* 提高设计空间的可解释性
* 改善或维持设计空间的质量
* 保持设计空间的模型多样性

![](https://picx.zhimg.com/v2-aa9a8296db48372b7b90f9142bbb2475_r.jpg)

**AnyNetX**

现代模型基本上可以划分成 stem-body-head，本文的搜索参数包括 block 的 channel, group, bottleneck ratio，和 stage 有几个 block。称这个搜索空间为 AnyNetX。

AnyNetX 包含了4个stage，每个stage有4个Block参数：

* block的数目 di ≤ 16
* block的宽度 wi ≤ 1024
* Bottleneck的通道缩放比例 bi ∈ {1, 2, 4}
* 分组数目 gi ∈ {1, 2, . . . , 32}

AnyNetXb 的结论： bi <= 2  
AnyNetXc 在 AnyNetXb 的基础上共享相同的分组数目gi 。

![](https://pic1.zhimg.com/v2-25d0fc88cae6c633195e243c94e9adac_r.jpg)

AnyNetXd 在 AnyNetXc 的基础上 逐步增加Block的宽度wi 。此时网络性能有明显提升

AnyNetXe 在 AnyNetXd 的基础上在除了最后一个stage上， 逐步增加Block的数量（深度）di

最后再把各个系数做一下量化

搜索空间变化过程：

![](https://pic2.zhimg.com/v2-7d9cda13fffdd384c47fc0c6d478b17d_r.jpg)

**最终性能**

![](https://pic4.zhimg.com/v2-a51ddd88ca84d8442cff84a1a46cbaa5_r.jpg)

还有一部分额外内容是 diss 现在测 flop 的方法，认为模型速度跟 flops 不是线性关系

![](https://pic3.zhimg.com/v2-1c84b6f9120db9ecb216ccbb7411ee36_r.jpg)

大佬评论 1：“我感觉是个 “大作业实验报告”，主要工作是给实验从 A~E 编了个号。”

大佬评论 2：“没有太多新知，不过不考虑学术contribution，这篇的实验确实很solid，是后续工作的一个不错的baseline。”

来自 [@小赖sqLai](https://www.zhihu.com/people/5ca7f4c8ea75577c614f5a27287a419c)：“最近各种新的文章，本质上想涨点，四个操作，1.加se；2.relu改成prelu或者swish等激活函数；3.加上多尺度信息；4.各种特殊数据扩增，以及更多的epoch。

结论：再怎么高的网络，再怎么惊人的结果，也无非就是基础结构和以上四点的排列组合罢了，至于是nas还是手工设计，没有本质区别。这也是我这几年特别想喷的一个地方，每年几十上百篇nas的顶会文章，作者们真的扪心自问一下，有做出和手工设计差异性的地方吗？”

## ACNet

重参数化宇宙的开始是 ICCV19 丁博士 [@丁霄汉](https://www.zhihu.com/people/1a6cc625143e5e6ef8ca81bc6fc558e4) 的 [ACNet: Strengthening the Kernel Skeletons for Powerful CNN via Asymmetric Convolution Blocks](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/1908.03930.pdf)

![](https://pic2.zhimg.com/v2-0c9bdf7afcd31d202699a9963df56377_r.jpg)

简单来说 ACNet 提出了 不对称的训练 - 推理 方法，实现了推理时免费涨点

同时作者还提供了一些其它 insight：如文章标题，作者认为 ACNet 加强了 kernel 骨架的特征提取能力（我觉得有点牵强哈）

推理时融合就是大家现在熟知的吸 BN 操作

![](https://pic2.zhimg.com/v2-a445a5c7a8a426f709fa9f00fe37da2b_r.jpg)

## RepVGG

**f="[http://openaccess.thecvf.com/content/CVPR2021/html/Ding\_RepVGG\_Making\_VGG-Style\_ConvNets\_Great\_Again\_CVPR\_2021\_paper.html](https://link.zhihu.com/?target=http%3A//openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html)">Repvgg: Making vgg-style convnets great again**

RepVGG 把 ACNet 的故事上升了一个高度，提出了结构重参数化的概念

“we propose to decouple the training-time multi-branch and inference-time plain architecture via structural re-parameterization”

其实技术上一言蔽之，把 resblock 通过重参数化改造后变回 3x3 conv，相当把 shortcut 放到了重参数化里

这样达到的效果就是可以让 VGG-like 的结构达到 ResNet 的性能

![](https://pic4.zhimg.com/v2-1d59da6af7f81d987ed1b792338ce985_r.jpg)

RepVGG 在 intro 部分引了一个为什么 ResNet 好的解释： “An explanation is that a multi-branch topology, e.g., ResNet, makes the model an implicit ensemble of numerous shallower models, so that training a multi-branch model avoids the gradient vanishing problem.”

重参数后续被迁移到很多应用上，比如 YOLOv6 YOLOv7

## RepSR

[RepSR: Training Efficient VGG-style Super-Resolution Networks with Structural Re-Parameterization and Batch Normalization](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2205.05671)

这篇文章主要是把一些小问题研究清楚了，即 low-level 以往大家观察到加 BN 就掉点

这是我看到的第三篇把重参数化放到 SR 里的 paper，不过这篇比较有趣的是把 BN 用上了；作者是 Xintao Wang (ESRGAN)

![](https://pic2.zhimg.com/v2-ba91d8e5ce0a767ba6a9f217cc28e46b_r.jpg)

这篇文章的观点是，BN 可以帮助超分模型训练，但因为训练推理的不对称性，会出现一些 artifacts

而即使是把一些原本不会出 artifacts 的 patch，贴到一些其它的图上，artifacts 又回来了，说明确实是 BN 的统计量有点问题

![](https://pica.zhimg.com/v2-1a7384903abc5149ab6e30c908e6cf34_r.jpg)

观察训练曲线，发现 validation 时常爆炸，train curve 一直很正常  
作者提出的方法是在训练最后阶段用 population 统计量代替 mini-batch 统计量（我理解就是把 BN 切换成 eval 模式再微调），涨了一些点

## DBB

[Diverse Branch Block: Building a Convolution as an Inception-like Unit](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content/CVPR2021/papers/Ding_Diverse_Branch_Block_Building_a_Convolution_as_an_Inception-Like_Unit_CVPR_2021_paper.pdf)

RepVGG 后又一篇白嫖涨点的 paper

训练的时候 inception，推理的时候变成 conv 或 resnet

![](https://pic1.zhimg.com/v2-4e71211643d354a650fbdf05632347d6_r.jpg)

最终性能

![](https://pic1.zhimg.com/v2-ecadf1c7901385fc3c25fc2366737b0c_r.jpg)

可以看到任意加一个带 1x1 的分支，基本上就能涨 0.5+ 的点

蓝色框内观察到的现象是，如果不带 BN 层，只是线性加的话涨点就很少了

按 DBB 的说法，重参数化要 work 的关键在于不同分支都要各自带一个 BN

那如果网络本来优化的时候就没有 BN 怎么办？

## OREPA

[Online convolutional re-parameterization](https://link.zhihu.com/?target=http%3A//openaccess.thecvf.com/content/CVPR2022/html/Hu_Online_Convolutional_Re-Parameterization_CVPR_2022_paper.html)

![](https://pica.zhimg.com/v2-05285a2371f021495f22de5d4ce6edfa_r.jpg)

这篇一个核心的证明是说，带有 scaling 的多分支卷积不会退化成单个卷积

![](https://pic1.zhimg.com/v2-031179c522f5cafd16505f65f4f51f1e_r.jpg)

因为不加太计算量，所以可以搞很多分支

![](https://pic2.zhimg.com/v2-f44555b6636e9082e7a38e3413bc7d17_r.jpg)

实验对比

![](https://pic2.zhimg.com/v2-18ee9bc70377b9309b06eb444e940c1b_r.jpg)

## NAFNet

[Simple Baselines for Image Restoration](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2204.04676)

提出一个图像修复的简单基线模型，核心是带 layernorm 的深层模型和本文提出的非线性无激活组件（用乘法代替激活函数）

![](https://pic2.zhimg.com/v2-9a79bb320b823f6faeec6e3a111f5953_r.jpg)

这个图画的挺有意思的，指出目前模型的 intra-block 复杂性很高

![](https://pic4.zhimg.com/v2-16c24533ffc7e3058ff21fffff6d9557_r.jpg)

块内化简：相比 plain block，NAFNet 的核心是 layernorm 和 simplegate

![](https://pic1.zhimg.com/v2-721def674874dd878411a03d9f2b3d54_r.jpg)

simplegate 就是这个简单的通道互乘：Gate(X, f, g, σ) = f(X) ⊙ σ(g(X))

消融实验

![](https://pic2.zhimg.com/v2-531198ed49f6b4390ae5ee81b45a101d_r.jpg)

本文看起来很 SOTA，可能还有一些 trick 的影响，比如[TLSC](https://link.zhihu.com/?target=https%3A//github.com/megvii-research/tlsc/tree/main/basicsr)

总体架构来说：

好几年前low-level模型干掉norm(BN)发现效果好 – （那时候网络浅）  
2年前的模型 无normalization / 深度浅  
1年前的模型 重新加了normalization / 深度浅  
近几个月的模型（包括transformer-based）加了Layernorm / 深度深

单单做到 layernorm + 深这两点， 性能已经很高了；

此外的模块设计主要是看现存SOTA网络的一些共性，看看它们什么是关键因素  
比如“gate”这个东西在几个月前的SOTA网络比如MAXIM / Restormer / high-level 上的FLUSH 都比较复杂的用了， 本文分解之后发现 gate本身， 或者说 x1 \* x2 这个乘法是涨点关键
