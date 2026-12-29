# [科(xuan)学炼丹] NIPS2021-ML4CO Dual 赛道冠军方案总结

2022-03-08 · [知乎原文](https://zhuanlan.zhihu.com/p/477522044)

### 参赛成员

曹子轩（主代码手）、徐洋（数学专业，正经理论指导）是北大在读，我们组的实习生。[我](https://link.zhihu.com/?target=https%3A//scholar.google.com/citations%3Fuser%3DzJEkaG8AAAAJ%26hl%3Dzh-CN%26oi%3Dsra) （炼丹术支持），我们组的 leader [周舒畅](https://link.zhihu.com/?target=https%3A//zsc.github.io/) 博士。NIPS workshop 的报告见 [B站视频](https://link.zhihu.com/?target=https%3A//www.bilibili.com/video/BV1nG411W71Y%3Fspm_id_from%3D333.999.0.0%26vd_source%3D7b27810c765723ac19f7bec457e85478)。

组里去年暑期招了不少实习生，找了个有趣比赛来锻炼，[比赛主页](https://link.zhihu.com/?target=https%3A//www.ecole.ai/2021/ml4co-competition/)。

**一句话总结：科学打底，玄学加成，乱拳打死老师傅。**

我们队伍名是 Nuri（起名是我跟大家说很多台风的名字起的很不错，Nuri 是鹦鹉台风，不是某国的火箭），最后方案名是：KIDA: Knowledge Inheritance in Dataset Aggregation。

Dual 赛道是这个比赛中最容易理解和上手的，需要的基础知识是 Branch and Bound 框架（可参考[Gurobi网站](https://link.zhihu.com/?target=https%3A//www.gurobi.com/resource/mip-basics/)）；我们最后对这个框架也仅仅是形式理解。

大白话理解，这个赛道要解决若干个实际问题，是从一些服务器中的调度、资源分配问题中抽象出来的线性规划，求解器一般解法属于一种启发式搜索，在搜索树的每个结点上，选一个分支展开，每个分支有一个求解器给出的 score（不一定是全局较优的，只是求解器策略给出了一个 score）。

我们的目标是训练一个模型，来最终替代求解器做分支展开。最终整个搜索树的求解越快越好，得到的解越优越好。有三个要解决的实际数据集，为了简便就 A B C 吧。

### 7-9 月 - 模仿学习 + 基建

官方给的是一个图卷积网络模型，模型结构最终我们其实只做了一点微调（参考 [JKNet](https://link.zhihu.com/?target=https%3A//proceedings.mlr.press/v80/xu18c/xu18c.pdf)），加了 Dropout 正则化。

首先一般思路，我们要用求解器生成大量的分支决策数据，然后拿网络去把专家知识给学下来。

数据还是比较容易能拟合的，每一步分支分类 top1 正确率在 80% 左右（最多有数百个分支）。

但是在部署这个模型的时候，准确率会低一些。这个实际上非常符合教科书：假如你让一个 AI 学开车，给它的数据都是那些正常驾驶的数据，那它在快撞车的极端情况下就不会处理。

这个问题的经典解法是 [数据集聚合](https://link.zhihu.com/?target=http%3A//proceedings.mlr.press/v15/ross11a)。就是让 AI 主要来做决策，在线收集数据，专家给出一些参考意见让 AI 来纠正自己的行为。真正训练的时候，可能是 AI 训练一个阶段，收集一个新阶段数据集，再训练，如此往复，所以称为数据集聚合。

### 10月 - 玄学模型融合

本来一般的比赛，到了搭好框架的刷榜阶段，就应该堆各种大模型。但问题是这个比赛限定了模型的求解时间，我们发现大模型虽然效果好，但是损失速度，最后实际上得分更差了。我们经过一些模型调整只在 C 数据集上取得第一，A B 数据集还差得很远。

我们以往比赛的经验是，模型训不好不要紧，训多个模型一起上（[我刚入门深度学习的时候靠这个打死了老师傅](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/1712.08987)）。力大砖飞，但是限了算力怎么办？

我们想到了一些奇怪的模型融合方法，mean teacher！或者叫 weight average，其实有不少 paper 但我们是从 mean teacher 了解的。意思是训练 n 个模型，把它们参数平均以后，得到的模型更好。在我们的框架下，我们就把数据聚合中，用不同数据训练出来的模型参数平均。我们称这个方法为 KIDA。

本来我们也就是抱着试一试的心态搞的，结果性能好到出乎意料！

![](https://pic1.zhimg.com/v2-60b93ab2ebf74cd7c2fb2a0d3f921a8c_r.jpg)

模型平均 CWA

在 A 数据集上，我们从第六变成第一了。

### 11月 - bug？feature？

我们此时 A C 数据集已经稳住了，但 B 数据集还很落后，新的尝试都没有带来性能提升。依托我们组做模型压缩的经验，病急乱投医想做一个 float16 加速，看看能不能稍微提一点。结果工程组的同学发现，我们 B 数据集提交的模型没有加载一些层参数，意味着这些层是随机的。

仿佛看到了曙光。正应了那句话，只要你塞的 bug 足够多，后续就能成为改进点！

过了一个周末，实验得到结论，把随机层换成训练后的层，模型性能不升反降？我们又尝试检查了各种细节，发现一个惊人的结论 => 模型准确率和最终部署性能不能说是有偏差，可以说是毫无关系？！这把我们吓得不轻。

接着我们得到一个更可怕的结论，B 数据集上，**专家知识不如纯随机**。问了一些做组合的同学，理论上来说，求解器失败是非常正常的。这里虽然专家知识给的解略好于随机，但是随机不需要计算开销，综合来说得分更高。

比较有趣的是大部分参赛选手并没有意识到这个数据集随机可能能拿到第五名。。。

这个结论我们反复验证，因为无法人工解读数据集的含义，我们只能接受强迫自己接受现实。

最后比赛只剩两三天了，我们追悔莫及，怎么能理所当然地认为专家知识是对的呢？

计划躺平在 B 数据集上交随机，leader 惊呆了，搞个半年交随机？颇有一种要我们一起在军令状上按手印的感觉。

### Finally，奇迹出现

最后结果，我们三个数据集排名 1，6，1，总得分取相乘 = 6。B 数据集随机解还是踩了很多其它队伍。

第二名排名 2，1，4，得分相乘 = 8，我们险胜。特别是数据集 C 的差别毫厘之间。后来看第二名写的 [技术报告](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2112.12251)，感觉满满的怨念渗出（实在对不起老哥）。

最终结果：B 数据集设计算法不如随机，C 数据集也是随机胜过 baseline，A 数据集的 KIDA 降维打击。

![](https://picx.zhimg.com/v2-6bb4d1b0ac2a853aaab3a25c2f9ed75b_r.jpg)

做 talk 的时候，比赛主持者听说我们交了一个随机并且表示专家知识失效，空气有点凝固。另外两个赛道的解法也挺有料的，有兴趣的朋友可以看底部视频链接。还有幸偶遇了 [@田渊栋](https://www.zhihu.com/people/9819f6938be0d3bb133ad0151eefd188) 大佬。

我们的各种实验观察实际上也得到了其它参赛队伍的报告应证，几个有趣的结论点：

1. 数据集聚合很优美，好在我们同学都是强化学习出身，比较熟悉这套方法论。
2. 良好的基础代码建设永远是扎实实验的基础。
3. 不能用专家知识模仿的准确率评价模型性能，我们发现分类 loss 是个与最终性能更相关的指标。
4. KIDA 模型能超越专家知识，我们推测是：如果我们学习一种策略的时候，将 learning-based 模型进行比较强的正则化，模型可能总结出更 general 的知识。这是我的一点直觉，但有待进一步的理论研究。

### 扩展材料

公司 PR 贴：[旷视科技：旷视研究院夺得 NeurIPS 2021 ML4CO 组合优化比赛 Dual task 赛道第一](https://zhuanlan.zhihu.com/p/440726459)

NIPS Talk：[Zixuan Cao - NIPS 2021ML4CO Dual Task 1st Solution](https://link.zhihu.com/?target=https%3A//www.youtube.com/watch%3Fv%3DaFTkMKf77eU)

技术报告：[https://arxiv.org/abs/2201.10328](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2201.10328)

官方汇总 paper：[https://arxiv.org/pdf/2203.02433.pdf](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2203.02433.pdf)

开源复现代码：[https://github.com/megvii-research/NeurIPS2021-ML4CO-KIDA](https://link.zhihu.com/?target=https%3A//github.com/megvii-research/NeurIPS2021-ML4CO-KIDA)
