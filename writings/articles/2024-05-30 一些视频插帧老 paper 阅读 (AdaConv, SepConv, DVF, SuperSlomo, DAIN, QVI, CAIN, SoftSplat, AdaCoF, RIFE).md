# 一些视频插帧老 paper 阅读 (AdaConv, SepConv, DVF, SuperSlomo, DAIN, QVI, CAIN, SoftSplat, AdaCoF, RIFE)

2024-05-30 · [知乎原文](https://zhuanlan.zhihu.com/p/700741336)

接上文：[一些基础模型老 paper 阅读 (ResNext, RegNet, ACNet, RepVGG, RepSR, DBB, OREPA, NAFNet)](https://zhuanlan.zhihu.com/p/697225500)，下文 [CVPR24 一些视频插帧新 paper 阅读 SGM、IQ-VFI、SportsSloMo、PerVFI](https://zhuanlan.zhihu.com/p/705793016)

远古科技，可能未来只有写 Related work 的时候能用到了

插帧的基础任务是输入两个视频帧 I0, I1，输出 I0.5，后续的工作会扩展 t 到 0.5 以外的值，也有很多不是输入单帧而是输入多帧的工作

### 2017 - AdaConv

[Video Frame Interpolation via Adaptive Convolution](https://link.zhihu.com/?target=https%3A//scholar.google.com/citations%3Fview_op%3Dview_citation%26hl%3Dzh-CN%26user%3DySHBXyAAAAAJ%26sortby%3Dpubdate%26citation_for_view%3DySHBXyAAAAAJ%3Au5HHmVD_uO8C)

![](https://pic3.zhimg.com/v2-540324b9c317dfe8ab01d74150863bfc_r.jpg)

这篇是 Simon Niklaus 的第一篇论文，受到 15 年全卷积模型席卷一切的影响，做了一个端到端优化的插帧模型

![](https://pica.zhimg.com/v2-d3b05365bbaeba8c7c15e33806fff0a6_r.jpg)

为了求 I0.5 的一个像素，输入是 I0，I1 空间上邻近的两个 K\*K 的补丁，很粗暴，整个网络卷完就出一个像素

对标的主要是那些直接拿计算好的光流直接去取像素的方法

### 2017 - SepConv

[Video Frame Interpolation via Adaptive Separable Convolution](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content_iccv_2017/html/Niklaus_Video_Frame_Interpolation_ICCV_2017_paper.html)

![](https://picx.zhimg.com/v2-3020e34c74b0ca26db8f77f6d2cb8967_r.jpg)![](https://pic4.zhimg.com/v2-e32e59769d4be0fb8ef02d3465c7793d_r.jpg)

Simon Niklaus 在上一篇的基础上，把网络做成图进图出的 UNet，输出预测每一个像素是由原图邻近像素如何加权来的

本来加权的维度是 K x K x 2，把它做一个低秩约束，类似于 [Kernel Prediction Networks](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content_cvpr_2018/html/Mildenhall_Burst_Denoising_With_CVPR_2018_paper.html)，把 K x K 的矩阵分解成 K x 1 和 1 x K，这样 K 能设置到 51

### 2017 - DVF

[Video Frame Synthesis using Deep Voxel Flow](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/1702.02463)

![](https://pic1.zhimg.com/v2-f5d61ffbe1f1e50b3ff3d17213fa3eea_r.jpg)

这篇是 Ziwei Liu 老师的代表作之一，设计非常现代，我写 [DMVFN](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2303.09875) 的时候就借用了 Voxel Flow 的定义

其实就是在预测 I0 和 I1 到 It 的光流（注意这里是 t->0 和 t->1 的光流，可以直接用来 backward warping）时，再预测二者融合的权重

和 SepConv 相似的地方就是也用了类似 UNet 的结构

![](https://pic1.zhimg.com/v2-9f7d8f649dd9fb10539006b8a04f8658_r.jpg)

而且这篇不仅做了 0.5 的内插，还把外插也做了

我后来发现这篇的性能其实很能打，如果有 Vimeo90K 大数据集加持，性能不输 DAIN，是真的 Simple yet Efficient

### 2018 - SuperSlomo

[Super SloMo: High Quality Estimation of Multiple Intermediate Frames for Video Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/1712.00080)

![](https://picx.zhimg.com/v2-0831fad97bcbe57e4c275c55856add05_r.jpg)

这篇论文比前两篇稍晚一点，做法上可以和 Deep Voxel Flow 比较：

![](https://pic1.zhimg.com/v2-5d499ae96f1e5476f298fbb2f71fa2e4_r.jpg)

第一是把一阶段出 Voxel Flow 变成了出光流和融合 mask 的两阶段 UNet

然后光流的部分是用了一般的 0->1, 1->0 光流估计，再把它们数值合并

![](https://pic2.zhimg.com/v2-ee3723b9cfd897d0cb923489bc2e59f3_r.jpg)

这样最主要的好处是可以把 t 作为一个在二阶段的变量，从而实现帧率比较高的插帧（比如设置 t=1/8, 2/8... 7/8)

### 2019 - DAIN

[Depth-Aware Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/1904.00830v1)

![](https://pic3.zhimg.com/v2-b0cdc80de5fb0adfcaf93fb29236d1d8_r.jpg)

本文的主要创新是在用光流图插帧的时候，考虑图片的深度，即显式地建模遮挡。

![](https://pic2.zhimg.com/v2-4dae89a5467e98436d33e991858e5c4b_r.jpg)

同时本文还把特征信息整合进帧合成网络来提升性能，这部分应该算借鉴了 Simon Niklaus 的 [Context-Aware Synthesis for Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content_cvpr_2018/html/Niklaus_Context-Aware_Synthesis_for_CVPR_2018_paper.html)，然后也用了 Kernel 估计来做更高级的前后帧融合。整体感觉是做了一个很重的系统。

看一点训练细节：训练集是 Vimeo90K，训练的时候只预测 t = 0.5，测试时在任意 t 上测试，40 epoch，单卡训了 5 天，参数量是 24M，runtime 为 0.13s（GPU, 640 × 480)

我觉得这篇效果好的原因是同时用了大网络 + 大数据，因此开源至今在 Github 上收了 [8k star](https://link.zhihu.com/?target=https%3A//github.com/baowenbo/DAIN)。

往后的论文，基本上训练的 Vimeo90K 的 epoch 数在增加，很难评说是不是公平对比

因为大家设计的网络越来越小了，训练的开销其实可能还比原来低

![](https://pic2.zhimg.com/v2-46a659b5b320c764f27938ef79c23a2b_r.jpg)

从消融实验看，Depth 的引进涨点不算非常大，但是据说实测加 depth 对很多场景的主观感觉还是有提升的

### 2019 - QVI

[Quadratic Video Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/1911.00627)

![](https://pic3.zhimg.com/v2-8e40c4959b255aece0aafde4a404f34c_r.jpg)

我印象中最早在 NeurIPS 见到的插帧论文，作者有 Xiangyu Xu 和 Siyao Li

主要贡献是 1：提出了一个光流逆转层来逆转光流 2. 在估计中间帧光流时，使用了二次模型而非以往的线性模型方法。这个方法在近一两年的插帧画质相关比赛取得了很好的结果。

![](https://pica.zhimg.com/v2-2124ca8fbb5f7b6fde03fdc542dace34_r.jpg)

这篇的 motivation 十分自然，以往在两帧之间插帧的方法通常意义上只能处理线性情况，如果多用两帧信息就有望处理二次运动。

![](https://pic4.zhimg.com/v2-cc42848f7434c82f5864b699f627b0c9_r.jpg)

用 PWC-Net 估计出四个光流以后，通过下式进行二次插值

![](https://pic1.zhimg.com/v2-92497d939cd00b429c3891d8c8cb7b88_r.jpg)

插值后的结果再加上光流逆转和 refine 层

**光流逆转**

先用前向光流做一个原图到中间帧映射，我通过代码得知映射是类似线性加权的

然后光流逆转的结果根据每个像素 u 和它的一个邻域内的映射结果，套一个高斯核来对流进行加权。

逆转后再加一个 Unet 来修一下光流和插帧结果。

这里我比较困惑的点：前向映射本身在很多区域已经有严重的 artifact，指导光流逆转感觉很怪。

复杂建模和多帧输入带来更高上限：

![](https://pic3.zhimg.com/v2-1f26ad475d1096ff9d6c83dac5ccaa9c_r.jpg)

### 2020 - CAIN

[Channel Attention Is All You Need for Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//ojs.aaai.org/index.php/AAAI/article/view/6693)

![](https://pic1.zhimg.com/v2-042f48c4bd691c670d58ad3f34fa151a_r.jpg)

本文提出在插帧任务中，用 pixelshift + channel attention 来替代 光流 warp，是一个有趣的思路

可视化发现 attention 的区域确实是运动大的物体

比起 DAIN 是快很多的

![](https://pica.zhimg.com/v2-f44b237ccab8ff55264f5a787a0acea0_r.jpg)

但多做实验会发现，这种非映射生成像素的方法，上限非常有限，基本上 CAIN 就做到头了

### 2020 - SoftSplat

[Softmax Splatting for Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2003.05534)

![](https://pic1.zhimg.com/v2-be52b5205fa5cf9cddac0fa2ad40b8da_r.jpg)

Simon Niklaus 的一篇卷死同行的论文，在 vimeo-90k 和 Middlebury benchmark 数据集吊打其他 paper。主要是提出了 softmax splatting，实现一种 forward-warp。

![](https://pic2.zhimg.com/v2-07040514018939ad652ab94f9ea94969_r.jpg)

在 forward-warp 时，处理多个像素映射到一个像素点的方法，直接相加会溢出，可以让网络预测一种加权平均，文中对比发现 softmax 比较好。

![](https://pic2.zhimg.com/v2-d9c780a561b0694a70e982f883d64d4d_r.jpg)

做过比较多插帧实验的话，会发现这篇各种 trick 都做的很对（多年沉淀），比如说光流用的是 finetuned PWC-Net，然后有一个多尺度的帧融合网络，loss 选的是 Laplacian L1 Loss，作者很贴心地在消融实验把这些细节都指出来了

![](https://pic2.zhimg.com/v2-77ac79df95dccd14906bb8f933fd0beb_r.jpg)

注意消融实验，大部分涨点其实来自于 warp context (用光流去映射多层特征)，把它们加入到最后帧融合的 GridNet 里（可以看成高级 UNet）

但是这篇的复现在 2020-2022 年都让社区非常困扰，因为作者当时只开源了一个 warping 算子，回过头看论文性能是真的，但是确实要堆很多 trick 才能刷出来

### 2020 - AdaCoF

[AdaCoF: Adaptive Collaboration of Flows for Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/1907.10244)

![](https://picx.zhimg.com/v2-d11afb56136ffeba5e600f1ec1fc12b9_r.jpg)

这篇的名字容易和 AdaConv 搞混

以往的插帧算法在帧合成时常用 flow-based 或 kernel-based 方案，也有先 kernel 后 flow 的做法，这篇再进一步把 kernel 做成 deformable kernel，这个算子称为 AdaCoF，如下图：

![](https://pic4.zhimg.com/v2-271b9155c55802e9436e5129f9f18c6f_r.jpg)

按照论文“光流协作”的名字，本质上可以把这个操作理解成出一组光流，加上融合权重，映射的时候把图像上的结果取加权平均

![](https://pic3.zhimg.com/v2-ceb812ce9352069f2ea4c41be7e0934a_r.jpg)

实验特别好做，把 SepConv 的输出头替换成作者提出的算子，作者甚至不需要重新画一张图

![](https://picx.zhimg.com/v2-7c6dbe96232778983a47862c0cb7b311_r.jpg)

如果把 kernel 继续加上 dilation，消融实验略微涨点，感觉是手动把光流分散一下

![](https://pic4.zhimg.com/v2-db497e5a076cd6457062cd073a08ee63_r.jpg)

消融实验可以看出，kernel = 1 ，AdaCoF 退化成单个光流的时候，会显著掉点，然后核越大点越高

这篇文章还塞了 perceptual，wgan 这些的实验，显得实验比较充实，而且这个算子速度还挺快

CVPR21 有一个 [CDFI 插帧](https://link.zhihu.com/?target=https%3A//github.com/tding1/CDFI)，是基于这篇文章做的压缩，看起来性能会更好

### 2021 - EDSC

[Multiple Video Frame Interpolation via Enhanced Deformable Separable Convolution](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2006.08070)

![](https://pica.zhimg.com/v2-6dffb8a1627f28fa76a7bcecfbe2b6d2_r.jpg)

这篇我觉得实验和 survey 做的很扎实，毕竟 pami，但我发现我没写过 paper reading，先欠着。。。

### 2022 - RIFE

[Real-Time Intermediate Flow Estimation for Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2011.06294)

![](https://pic4.zhimg.com/v2-980879017d926872d6a767bc75eb8767_r.jpg)

这篇我挂 arXiv 是 20 年底，但是磨到 22 年才投中，中间加了一些新东西也大改了很多

初衷是组里想做一个比较快的插帧网络，我们也感觉虽然当时 DAIN 很流行，效果好，但是实在是跑得太慢了

![](https://pic4.zhimg.com/v2-0735305edf2ff553704f0800302a428f_r.jpg)

但是光凭快又不能直接说服审稿人，于是花了很多精力说明我们性价比比较高，做了上面这张图

![](https://pic2.zhimg.com/v2-5f504e0c99c35a74d3a1e5200f04da0d_r.jpg)

我们是观察 SuperSlomo，DAIN，QVI 方法的时候，发现虽然有很多方法能把光流算的越来越准，但是其实 Flow Reversal 的误差和难度都被低估了，于是我们觉得 end-to-end 把时间 t 输入到网络里，让卷积自己来处理一切会更好

后来写论文才发现这一部分其实是和 DVF 很像，比较不同的是我们模型结构做了流行了多尺度两阶段，然后光流这边的 t 是作为一个通道直接输入的

输入 t 这个做法我感觉 16 年强化学习火热的时候人人都这么用的，所以没意识到其实放到插帧这还算个小创新，现在已经烂大街了

然后早期训这个模型的时候，发现经常训挂，发现主要是从头学光流并不稳定，于是就想着用现有的光流网络生成伪标签

但是光流网络生成的标签在插帧这个下游任务中又不够好用，而且光流网络都跑得很慢，打一遍标签太久了，就想着做一个自蒸馏的方法

![](https://pic1.zhimg.com/v2-dabcb1ebe884823313e1be3b79fb5806_r.jpg)

迭代来迭代去就变成了，多一个 block 能看着图片 Ground Truth 出光流，这样就变成一个特权蒸馏的形式

然后性能最显著的提升点就是多帧插帧的场景，毕竟大多数不能输入 t 的算法是要迭代累计误差的

![](https://pic4.zhimg.com/v2-0b2bf1d378bcd8197f9d1b7f758bccf7_r.jpg)

这里偶然发现，对于 4k 视频，一个提升的 trick 是在小图上估计光流，在大图上用

其实说明数据增广做的不够，训练的时候模型没见过如此大尺度的运动，沿着这个思路我后来还写了一篇论文来填坑：[[WACV2024] 用于高效时空视频超分的尺度自适应特征聚合](https://zhuanlan.zhihu.com/p/668775986)

推荐阅读：[RIFE 后记 - 光流插帧论文避坑指南](https://zhuanlan.zhihu.com/p/541457462)
