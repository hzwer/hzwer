# [大模型01] 转行笔记 - 从苏神博客了解 transformer

2024-04-02 · [知乎原文](https://zhuanlan.zhihu.com/p/690270763)

个人背景：卷积网络遗老，做过一些 RL/CV 工作，对卷积网络相关的基础模型十分熟悉；去年转行大语言模型，做语言大模型的 alignment，但是不熟悉很多实现细节和 NLP 背景知识。

最近发现苏神 [@苏剑林](https://www.zhihu.com/people/ba2e8e5e459263c8074c6a50cd2763a4) 的博客，就想系统地记录一下学习笔记；才疏学浅，如有错误欢迎指正。一些细节问题是用 [跃问](https://link.zhihu.com/?target=https%3A//stepchat.cn/) 来校正理解的，它也生成了本文的表格和总结。

下一篇文章：[[大模型 02] GPT 大模型的能力突现](https://www.zhihu.com/question/587177332/answer/3452217335)

阅读本文可以带着两个问题（如果都理解了就可以不看啦）

1. 为什么 Bert 微调十分流行，和它的 Attention 结构有什么关系？
2. 纯 Attention 的 Transformer，预训练和微调时有什么不同？

从这篇文章入手 [从语言模型到Seq2Seq：Transformer如戏，全靠Mask](https://link.zhihu.com/?target=https%3A//www.kexue.fm/archives/6933)

文章背景先说基于纯 Attention 的 Transformer 流行，而 Bert 将其推向高潮，这里我知道 Attention 是某种算子，Bert 是某种流行的预训练模型。

### attention 理解

递归看一下 [《Attention is All You Need》浅读（简介+代码）](https://link.zhihu.com/?target=https%3A//www.kexue.fm/archives/4765)

首先一个词可以通过 word2vec 等方法转成词向量（一列实数），类比一张图片被 ResNet 编码成一个一维特征，在这个向量空间内，语义相近的词可能距离比较近（图片也是如此）。

那么一个句子就会编码成一堆向量 A = [x1, x2 ... xn]，RNN 的递归编码方式就是每次在当前编码的基础上加一个词形成新的编码，苏神说“RNN无法很好地学习到全局的结构信息，因为它本质是一个马尔科夫决策过程”，我感觉这里是在说编码只有从左到右一个方向；CNN 一维卷积我们很熟悉；Attention 的做法则是把 xt 和另外两个矩阵 A，B （由其它所有词编码来的）做运算。

我们定义 Attention 函数为 Attention（Q，K，V），其中 QKV 都是输入过了一些全连接层得到的矩阵。我们这里把 Q 看作我们将原来的句子向量（特征）做的第一次变换，我们会用 KV 对它再做编码，将一个 ![n * d_k](https://www.zhihu.com/equation?tex=n+%2A+d_k) 维度的 Q 变成 ![n * d_{out}](https://www.zhihu.com/equation?tex=n+%2A+d_%7Bout%7D) 后输出（从这里我们发现 Attention 似乎可以看成一个全连接层）。具体 Attention 怎么运算呢？细节不太重要，可以想成 (QK^T) 归一化 softmax 一下拿到一堆 0～1 的加权，然后在 V 上查表得到最终值（这里我理解只要实验怎么性能高怎么定就行了）。加权矩阵经常被称为 Attention 矩阵（就是查 V 表的矩阵）。

所谓 Multi-Head Attention 就是把这个过程在同一个特征上做多次，并把最终结果拼接起来（听起来像分组卷积）。比较神奇的是 Google 大部分用的是 Multi-Head Attention（X，X，X）的自注意力方式。

仔细考虑 Attention (X, X, X) ，在某一个词的位置上，相当于计算它和其它词的关系，然后通过关系对其它词的特征做一个加权和，所以我们得到的这个模型是位置无关的。为了捕获序列顺序，我们应该对每个词的位置进行标记，所以要引入 Position Embedding，Google 的引入方式是 Sinusoidal（某种公式）形式，效果类似于训练出的位置向量，但是方便。

额外关注 “计算一个词和其它词的关系” 是一个非常耗时的操作，和全局的所有词进行运算，整体看是 O(n^2) 的。如果做一个局部窗口可以降低复杂度为 O(nr)。

### 表征预训练

回到 《从语言模型到Seq2Seq》，作者列举了一些预训练方式，总结如下：

| 模型 | 基础架构 | 预训练任务 | 上下文信息利用方式 |
| --- | --- | --- | --- |
| ELMo | BiLSTM | 语言模型（LM） | 通过双向LSTM利用前文和后文信息预测一个词 |
| GPT/GPT-2 | Transformer Decoder | 语言模型（LM） | 通过自回归方式，利用前文信息预测下一个词 |
| BERT | Transformer Encoder | 掩码语言模型（MLM）和下一句预测（NSP） | MLM 任务利用掩码词的上下文信息，在一句话中掩去若干个词并预测，NSP任务利用句子对的语义关系 |
| XLNet | Transformer Permutation | 乱序语言模型（Permutation LM） | 通过不同的token排列顺序利用上下文信息 |
| UNILM | Transformer Encoder-Decoder | Seq2Seq任务（包括语言模型） | 通过 Encoder-Decoder 架构进行Seq2Seq预训练，可以同时利用前文和后文信息，我理解为 AutoEncoder / 找一个编码空间 |

语言模型主要有 AR（Autoregressive）和 AE（Autoencoder）两种方式，AR 不容易真的用上上下文信息，而 AE 可能在微调应用的时候和预训练不一致。XLNet 是一个试图把 AR/AE 混起来的做法，接下来可以理解。

从上一节我们知道，Attention 矩阵的权重与 “词与词之间的关系” 直接相关，那么我们只要把 Attention 矩阵加上 mask（掩码），变成一个下三角矩阵，就能只考虑第 i 个词和它之前的词的关系，对前 i 个词进行编码。让编码结果解码预测第 i+1 个词，就能实现单向预测下一个词的预训练。

而 XLNet 所谓的乱序，可以想象成 n 个词有一种特别的出现顺序，比如 → 迎 → 京 → 你 → 欢 → 北 →，每个词到底和哪个词能一起编码，要预测的下一个词是什么，都可以在 Attention 矩阵上表示出来（参见苏神博客图）。我的理解：利用 Attention 矩阵，我们就可以在不改变模型整体设计的情况下（重要的是加载预训练权重），构造很不一样的预训练任务。

### Seq2Seq

在视觉中，img2img 可以涵盖非常多的任务，在语言上 Seq2Seq 也非常泛用，几乎是万能的。

我们已经知道了在预训练时，训练一句话“北京欢迎你” 从左到右预测的 Attention 矩阵形状。 接着思考，如果要从 “今年是 2008 年” seq2seq 地得到 “北京欢迎你”，和 “今年是 2008 年，北京欢迎你” 的预训练还是有细微区别的。因为当 “今年是 2008 年” 作为条件时，它可以使用双向的 Attention 矩阵。 输入部分的Attention 矩阵双向，输出部分的 Attention 矩阵还是单向的，只要把两种形式的 Attention 矩阵结合即可（不能独立画出来就看一眼苏神博客图）。

![](https://pic3.zhimg.com/v2-3535db1e4f3b8e5f557dd6d804b941a2_r.jpg)

到这里就结束了，如果有人看的话，之后再聊一些更深入的内容。
