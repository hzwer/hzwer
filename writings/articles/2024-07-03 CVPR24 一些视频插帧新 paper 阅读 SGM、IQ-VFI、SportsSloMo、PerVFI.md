# CVPR24 一些视频插帧新 paper 阅读 SGM、IQ-VFI、SportsSloMo、PerVFI

2024-07-03 · [知乎原文](https://zhuanlan.zhihu.com/p/705793016)

接前文：[一些视频插帧老 paper 阅读 (AdaConv, SepConv, DVF, SuperSlomo, DAIN, QVI, CAIN, SoftSplat, AdaCoF, RIFE)](https://zhuanlan.zhihu.com/p/700741336)

CVPR24 的论文陆续放出来了，来瞅瞅插帧新工作

我读的不算认真，如果有问题或重要遗漏欢迎指正

### [Sparse Global Matching for Video Frame Interpolation with Large Motion](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2404.06913)

![](https://pic3.zhimg.com/v2-befcde89a048302c751f0cea75de346e_r.jpg)

CVPR22 一篇光流工作 [Gmflow: Learning optical flow via global matching](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content/CVPR2022/papers/Xu_GMFlow_Learning_Optical_Flow_via_Global_Matching_CVPR_2022_paper.pdf)**，**它在视差 / 运动特别大的时候，依然可以把物体匹配得很好

全卷积的插帧模型遇到大运动很容易就跪了

怎么在插帧这种小模型上把相关全局匹配技术吸收进来还没有现成的方案，我以前试着把 RIFE 改的像 RAFT，结果遇到特别多问题。这篇从标题开始就能看到和 Gmflow 有联系

![](https://pic2.zhimg.com/v2-b556d9cb5601a4981c0649a36e087cd9_r.jpg)

这张图展示的原理：以某种方式把大运动区域的光流（因为省计算量所以做稀疏的）求出来，然后和原始插帧模型估计的光流做结合

论文主要贡献：

1. 提出了一种名为 Sparse Global Matching（SGM）的算法，专门用于有效捕捉插帧任务中的大运动。
2. 设计了一个有效的两步框架来捕捉大运动。首先，通过估计初始中间流来提取局部细节；然后，通过稀疏全局匹配来定位和纠正检测到的光流缺陷。
3. 在常用的大运动基准数据集的最具有挑战性的子集上，所提出的模型实现了最先进的性能。这些子集包括 X-Test-L、Xiph-L、SNU-FILM-L hard / extreme。

左边浅绿底色就是比较标准的插帧网络，然后作者还拿了一个 GMFlow 的全局特征提取：

![](https://pic4.zhimg.com/v2-ebc031e430f1c91dda28898a7289151b_r.jpg)

difference map 是无监督光流 / 深度估计用的比较多的设计，就是用光流 / 匹配把像素在两帧之间来回映射，看一致性，以此找出那些光流估计不好的区域；这里还专门把遮挡抠掉了，反正那些区域是歧义的本来就没法匹配

接着把这些估计不好的区域取 top-k 个点，算出双向光流来

把双向光流变回中间帧光流的这一步比较有意思：

![](https://pic1.zhimg.com/v2-e6487b9b22bb6170c540c542c6d040c8_r.jpg)

第一次见到用光流 warp 光流真能派上用场的地方

然后剩下的步骤就是把这个光流和原始插帧网络的光流结果做融合，具体不表

训练的时候是原始插帧在 Vimeo90K 训 300epoch 冻住，然后融合部分训 100epoch，这样小运动场景的能力也不损失

看一下指标对比，加入 global 分支以后大运动拔高一截：

![](https://pic1.zhimg.com/v2-819b7e8a54bb0f39ddde09540954d640_r.jpg)

从视觉效果看，大分辨率吊打 RIFE：

![](https://pic4.zhimg.com/v2-78f96a8460a0cd29ba1d814cef611247_r.jpg)

消融实验主要是说一下选关键点比随机选点好：

![](https://pica.zhimg.com/v2-5fad2ff9293b98de54e21810c6b18b8c_r.jpg)

这篇瞄准的问题很好，Vimeo90K 训的插帧网络大运动处理肯定不强，做个插件补足一下，又不用和从头设计一个网络的对手竞争，实验也只要展示那些提高的部分，大家都喜欢

### [IQ-VFI: Implicit Quadratic Motion Estimation for Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content/CVPR2024/papers/Hu_IQ-VFI_Implicit_Quadratic_Motion_Estimation_for_Video_Frame_Interpolation_CVPR_2024_paper.pdf)

![](https://pic1.zhimg.com/v2-7fc33faea4561c72d2b64c35d3996024_r.jpg)

这篇是 Mengshun Hu 的 paper，他是插帧、STVSR 专家了，这篇展示技艺的刷点 paper，写作非常成熟

![](https://pica.zhimg.com/v2-f263d97f4207f3c0576d39296cc6b91a_r.jpg)

用两帧输入，对着有歧义的输出硬学，有不少前人工作也讨论过潜在缺陷了，不过遗憾的是这里直接拿一个光流网络过来算 loss 并且梯度反传一直不太能跑通

![](https://pica.zhimg.com/v2-8f1eae4a2fa2f291f1b8f27c54fe60da_r.jpg)

把中间帧用来造伪标签能有些提升，这个标签是能好好设计一下的，本文较大篇幅在讨论相关内容，贡献总结：

1. **提出了一种新颖的基于二次运动的视频帧插值（IQ-VFI）框架**：该框架通过探索潜在的加速度先验和中间运动来处理复杂的运动场景。与传统的线性方法不同，IQ-VFI 能够更好地捕捉和建模曲线运动等复杂场景。
2. **引入了一种新颖的知识蒸馏策略**：为了鼓励 IQ-VFI 提取更多面向视频帧插值任务的加速度和运动线索，作者提出了一种知识蒸馏策略。该策略包括隐式加速度蒸馏损失（LIA）和隐式运动蒸馏损失（LIM），用于自适应地指导潜在加速度先验和中间运动的学习。
3. **在各种基准数据集上取得了SOTA性能**

![](https://pic3.zhimg.com/v2-f30b037741bc4576e5f9ffd86968331e_r.jpg)

一支 3d 卷积（黄色底）在小图上得到 acceleration prior，注意到从这里开始 teacher 就是多看了中间帧的，然后这里先加一个蒸馏

最底层的光流结果再加一个蒸馏

把 Vimeo90K 刷到了 36.60dB，感觉这个比赛已经被杀死了，大家可以卷新数据集了（下一篇会介绍

![](https://pic2.zhimg.com/v2-b388070df588cc6a7189c7db5c222867_r.jpg)

消融实验比较有信息量（在小一点的模型上做的），比方说这里蒸馏能涨 0.2dB，代价是 teacher 需要挺多设计的，如果不好好搞，有可能 teacher 的 psnr 很高（完全漏了标签）但是 student 无法学到东西

特权蒸馏一开始可能能提供不错的梯度，随着 teacher 得到的特权越来越多，它的预测的参考意义可能会下降

从可视化可以比较明显看出来 teacher 不同设置的区别，Model1T 是 pretrained liteflownet 的结果，Model2T 是 finetuned liteflownet，它们都和最后 student 该学的光流长的很不像

![](https://pic4.zhimg.com/v2-cfb751a369048a6f0ff58a9afe14d6c7_r.jpg)

### [SportsSloMo: A New Benchmark and Baselines for Human-centric Video Frame Interpolation](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2308.16876)

终于能刷新的数据集了！这篇通讯作者是 SuperSlomo 一作

![](https://pic3.zhimg.com/v2-036356dd459393ad1e4b39ae37b20720_r.jpg)

继承扩展 UCF101 的志向，搞了百万帧 720p 视频：

![](https://pic3.zhimg.com/v2-a9ed293dd89f6c5cbfa470be019fa66a_r.jpg)

涉及各种运动场景，看着很棒，专门用 Yolov3 对不包含人的片段进行过滤；我下载了这个数据集，有 9G，解压出来 8500 个 mp4，分辨率算是高质量 720p，不过好多运动赛场的片段会有光照闪动的感觉

![](https://pica.zhimg.com/v2-b2b37a9764d044ee20af18798159a3f0_r.jpg)

论文贡献：

1. 引入了SportsSloMo，一个由大量慢动作体育视频组成的新基准数据集。这是第一个专门用于人类中心视频帧插值的高分辨率数据集，支持合成多个中间帧。
2. 我们在新的基准上对最先进的方法进行了基准测试，所有方法的准确性都有所下降，这表明人类中心视频帧插值任务的挑战性。
3. 我们提出了两种辅助损失项，这些损失项考虑了视频帧插值的人类先验，并且可以轻松地插入到现有的视频帧插值方法中。实验结果验证了它们的有效性，在我们的新基准上产生了强大的基线模型。

运动场景确实是高价值场景，这篇工作提了两个简单的辅助 loss，即在人的关键点和分割上加 loss

![](https://pic3.zhimg.com/v2-b19b25e96afe58aa47225915a57f16a6_r.jpg)

然后作者试着把这俩 loss 插入已有的插帧模型里，在 sports 训练集上训一下

![](https://pic3.zhimg.com/v2-e1f9447068a8b6bd1c71f89fd035c600_r.jpg)

### [Perception-Oriented Video Frame Interpolation via Asymmetric Blending](https://link.zhihu.com/?target=https%3A//openaccess.thecvf.com/content/CVPR2024/papers/Wu_Perception-Oriented_Video_Frame_Interpolation_via_Asymmetric_Blending_CVPR_2024_paper.pdf)

![](https://picx.zhimg.com/v2-93ffeb59e9f06507ea9c668b809b3a71_r.jpg)

代码：[GitHub - mulns/PerVFI](https://link.zhihu.com/?target=https%3A//github.com/mulns/PerVFI)

![](https://pic4.zhimg.com/v2-86a1270febecf242b53f2c8f1212d057_r.jpg)

这篇首图也是展示大运动，这个质量堪比 ground-truth

贡献点：

• 提出了一种名为 PerVFI 的新型范式，专门设计用于感知导向的视频帧插值任务。我们提出的方法通过结合非对称协同融合模块（ASB）和条件归一化流基生成器来解决错位问题。

• 为了有效地控制 ASB 中的融合过程，提出了新颖的准二元掩码。该掩码允许整体上具有稀疏的置信值，并且对于局部区域具有自适应值，从而有效地解决了遮挡问题，并对融合过程施加了严格的约束。

• 我们进行了广泛的实验来验证所提出PerVFI的有效性。实验结果表明，PerVFI 范式能够在不准确运动估计存在的情况下生成视觉上令人信服的输出，并在感知质量方面表现出最先进的性能。

![](https://pic3.zhimg.com/v2-1c63f09bd77a2d818726d8c96cd48bde_r.jpg)

结构部分有点复杂，我理解首先作者把所有融合做在金字塔特征上（为了弥补匹配误差），然后 PAM 是一个 flow-guided deformable conv，然后 ADM 是一个对于金字塔各层不同的 blending，更细的细节要读懂有点费劲

Motion Estimator 在训练时随机用 RAFT 或 GMFlow

然后作者认为回归模型很容易学出模糊解，所以改接一个生成式的头

比较神奇的是这篇只训练 64epoch，损失函数用 NLL 和 VGG

从量化结果看，RIFE 竟然还能排上名；我觉得如果要做的更扎实，应该对比其他方法训一下 vgg loss，对 VFIPS 提升的值的概念我也不太有经验

![](https://pic2.zhimg.com/v2-9f936b2234b6fc30bc18c4576d77ebd7_r.jpg)

user study 的优势明显，我想说这个有点欺负不用感知损失来训练的模型

不过看 hard case 的视觉效果还挺好，我猜原始 RIFE 挑也很难挑出这么神奇的 case：

![](https://pic3.zhimg.com/v2-551e0cdc9a51afab67a2600c4d8befca_r.jpg)

这篇在卖一整套话语截然不同的插帧方案，效果如何以及对其他工作会有什么启发我不好下判断

从现在论文的形式来看，我领悟到两个意思，一个是向生成式学习出视觉效果更好的解，另一点是要精心设计 blending 过程，期待未来后续工作能删繁就简方便我们伸手党
