# ChatGPT 有多高的技术壁垒？国内外除了 OpenAI 还有谁可以做到类似程度？

2024-11-15 · [知乎原文](https://www.zhihu.com/answer/32302607032)

OpenAI 太狠了，ChatGPT 前时代就经常被他们的工作震撼

举个不是很热门的论文为例：[Video PreTraining (VPT): Learning to Act by Watching Unlabeled...](https://link.zhihu.com/?target=https%3A//openreview.net/forum%3Fid%3DAXDNM76T1nc)，发表在 NeurIPS，得分很高 6899，目前引用 200+

简单来说：通过看 youtube 视频，让模型学会玩 我的世界（Minecraft）

确实是一个有意思的事情，最后效果也很好，是第一篇能让 AI 在 Minecraft 里做出钻石工具的工作

![](https://pic3.zhimg.com/v2-d314cb8b698605596221c89c65c93d64_r.jpg)

**力大砖飞！**

这篇论文的投入相当可怕，第一页作者署名就备注说，九个作者的署名是随机顺序的，每个人都至少为这篇论文全职工作了半年，其中有四个人在这个项目上投入了超过一年 -> 研究人员投入至少是 6.5 人年

这个工作从互联网上收集的原始视频数据是 27 万小时

为了收集一些玩家数据，需要找承包商来分发数据收集工作，这部分花费的开销是 16 万美元，收集了 4500 小时的玩家操作数据（招募玩家的报酬是 20 刀一小时）

作为一篇 22 年发表的工作，这篇论文的 GPU 投入是 720 卡 乘以 9 天，中间强化学习的 CPU 开销是 6 万个 CPU 乘以 6 天

论文正文十页，附录二十页

折算一下，几千万人民币，一年多时间产出了 VPT，国内有什么组织能复制一个这个？
