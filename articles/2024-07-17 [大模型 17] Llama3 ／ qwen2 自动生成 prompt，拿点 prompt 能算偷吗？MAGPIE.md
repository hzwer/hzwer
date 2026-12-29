# [大模型 17] Llama3 / qwen2 自动生成 prompt，拿点 prompt 能算偷吗？MAGPIE

2024-07-17 · [知乎原文](https://zhuanlan.zhihu.com/p/708090531)

论文地址：[https://arxiv.org/pdf/2406.08464](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2406.08464)

我总体感觉这篇论文做的难得的扎实，是今后做微调对齐不可不读的文章，开源的数据也整理得非常清楚，业界良心！

接上文：[[大模型 16] 自回归模型做生成和高效视觉 tokenizer：Llamagen 和 TokenPacker](https://zhuanlan.zhihu.com/p/707014298)，下一篇 [[大模型 18] GPT2 重上小学：小学数学和隐式推理过程](https://zhuanlan.zhihu.com/p/711952590)

项目主页：[https://huggingface.co/Magpie-Align](https://link.zhihu.com/?target=https%3A//huggingface.co/Magpie-Align)，项目主页最近还在更新一些论文里没有的内容

[跃问摘要](https://link.zhihu.com/?target=https%3A//yuewen.cn/chats/new)：

![](https://pic2.zhimg.com/v2-405d212400aa8c5a034550d07a44dfad_r.jpg)

自回归的语言大模型可以用很简单的办法自动生成大量的用户询问：只要给一个类似 "<|im\_start|>user\n" 这样的模板，模型就会自动往后补全一个询问，这篇论文从 Llama-3-Instruct 抽了数百万个询问，然后挑了 300K 来训练一个小模型

这里不要 system prompt，附录说它会显著让生成指令难度整体下降

![](https://picx.zhimg.com/v2-0d8b805ac9417c1fab8c34821dd4316f_r.jpg)

magpie 是喜鹊，从 Llama 羊驼那生成数据，然后过滤以后用于训练

第一个发现是，给 pre-query 模板，模型就能直接生成高质量且多样的问题，甚至不用基于种子题库

我感觉这个能力的来源很可能是，业界积累了原来越多 QA 形式的数据，然后这些大模型在预训练的时候就让这些数据也进去了，所以使得模型学了一些问题分布

问题的多样性可以通过下图（t-SNE 对 embedding 降维可视化）直观感受：

![](https://pica.zhimg.com/v2-dbcb867be702a678bc6fedce6499c622_r.jpg)

生成的数据类别：

![](https://pic1.zhimg.com/v2-559083f3a2cc7723650a2c6e6a8b5374_r.jpg)

Pro 是 llama3-70B，Air 是 llama3-8B，Pro 的创意写作会更多一些；整体数据分布和真实用户询问比较相近（这好神奇，为什么会这样？）

生成的时候只是稍微变了几次超参数：

![](https://picx.zhimg.com/v2-79e62f75fff9e7e5beec818d8004fce5_r.jpg)

然后再用 llama3-8B 对生成的所有指令进行难度和质量评分，发现大部分质量是比较好的

用 FAISS 在 all-mpnet-base-v2 的嵌入空间对所有指令进行去重

![](https://pic1.zhimg.com/v2-30120cf39de5fede04e49363d0e87750_r.jpg)

对于生成的数据集，可以用未经对齐的预训练 llama 再回答一下，找出那些通过对齐能提高 reward 的问题（这部分的过滤实验在附录 E.2

原始的 1M Pro 数据，作者估算云服务价格不到 1w 人民币，不算很贵，Air 的话只要 1/10 的价格

实验对比还是比较全面的，基础模型是 llama3-7B：

![](https://pic3.zhimg.com/v2-536bd76c7ea5783e77fc195634ecef60_r.jpg)

第一大栏是和其它微调数据对比，第二栏是一些偏好对齐算法，这部分的性能提升确实夸张，不管是否控制生成长度，对比 Llama-3-8B 的胜率都能超过 50%

magpie 呈现出数据越多对齐越好的趋势，超过了用 UltraFeedback 专门做偏好对齐的效果，相比 llama3-8B-Instruct 也不落下风，说明这 300K 数据构建的还是相当好的

![](https://pic4.zhimg.com/v2-a06763514b926408cf57f4439cb8b5ed_r.jpg)

这部分是在 WildBench 的测试结果

看起来 coding 和 info seeking 强了比较多，佐证 WildChat 也不错，是一个蒸馏 chatGPT3.5/4 的数据集

![](https://pica.zhimg.com/v2-4b8fdad68f72dcb847e55503be0d8ee0_r.jpg)

在 qwen-chat 的基础上也能继续提升

我看到项目主页补充了 qwen72B 生成的数据集，如果把它们和 Llama 相互对比，应该会有很多有趣的发现
