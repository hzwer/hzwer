# 如何评价OpenAI最新的工作CLIP：连接文本和图像，zero shot效果堪比ResNet50？

2022-03-09 · [知乎原文](https://www.zhihu.com/answer/2381466612)

2022 年回头来看，几个高赞答主感觉十分低估 CLIP。不知道关注点怎么就在 zero-shot，大数据集上了。我觉得它涨了多少性能，用的方法多么朴素粗暴，**这些完全不重要**。

我现在感觉 CLIP 是一个远超 best paper 的工作，以前看不出来说明我们水平不行。

CLIP 为 CV 研究者打开了一片非常非常广阔的天地，原因在于 CLIP 真的把自然语言级别的抽象概念带到计算机视觉里了。当然肯定有其它类似工作，但 CLIP 跨过了奇点。

CLIP 夸大了它在 zero-shot 上的贡献吗？我相信 21 年的一众 paper 刷新了大家以往对于 zero-shot 的认知。"zero shot 效果堪比 ResNet50"，这话误导了太多人。

以往我们训练一个猫狗分类模型，换一个线条猫，点云猫，油画猫，穿着奇装异服的猫，分类网络很难还认识，但是现在只要加上一个 CLIP，模型马上就被扩展了。CLIP 论文里就展示了这样的概念。

![](https://pic3.zhimg.com/v2-8ed1a808189b3793c4a3e3e253c1e482_r.jpg)

当然有人说 CLIP 四亿张图见过这些东西，但是仔细想想，CLIP 能正确分类的类别极度抽象，无法想象怎么能在互联网上存在这样的图。

接着把 CLIP 拓展到检测，检索上，无需人类标注实现了各种神奇的 zero-shot。

四亿张图很贵吗？就算对于我们这种小公司也能搞得起，不比 imagenet 贵，又不用雇人一张一张抠图。可能很多学术界朋友不了解工业界现状，弱标注数据上亿张找几个会搞工程的实习生，结合基础建设能花几天？

不然我们继续看图像生成领域的效果。

StyleCLIP 的神奇，我自己也测试过，CLIP 能理解各种抽象妆容，比如烟熏妆，吸血鬼妆：

![](https://pica.zhimg.com/v2-e3fc255446b859a2caab680e0b3d32d6_r.jpg)

我们再看 CLIP + VQGAN 或 BigGAN 的神奇：

![](https://pic3.zhimg.com/v2-15ca74669473e12a28ea6c89e1f69fd4_r.jpg)

我还挺喜欢的一个 CLIPDraw：

![](https://pic1.zhimg.com/v2-aa79c1d2da795fedccaed1c1de4fe712_r.jpg)

CLIP + NeRF，简直是魔法

![](https://picx.zhimg.com/v2-24752eca41a5613f72bc71bb26a1804d_r.jpg)

总之我深深感受到了自己想象力的匮乏。

大佬指了一棵大树，无数低垂果实，我们竟然还说大佬挖坑骗萌新？

附赠我自己生成的图 - 雪后夜之城

![](https://picx.zhimg.com/v2-6028047e0f7ecda0f71c5d4bf1bd95c5_1440w.jpg)
