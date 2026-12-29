# [大模型 10] 编程能力微调相关数据 WizardCoder, OctoPack, XCodeEval, CodeFeedback

2024-05-16 · [知乎原文](https://zhuanlan.zhihu.com/p/698103899)

Talk is cheap, show me the code!

接上文 [[大模型 09] 大模型代码预训练 Code Llama](https://zhuanlan.zhihu.com/p/697911144)，这篇讨论代码微调，下一篇 [[大模型 11] 从开源模型观察缩放定律](https://zhuanlan.zhihu.com/p/698772852)

我挑了几篇我觉得相关数据集比较好用的论文读一下，尽量摘取有信息量的内容

![](https://pic1.zhimg.com/v2-6039fa873376405a20839f77490d2d68_r.jpg)

### WizardCoder

[WizardCoder: Empowering Code Large Language Models with Evol-Instruct](https://link.zhihu.com/?target=https%3A//openreview.net/pdf%3Fid%3DUnUwSIgK5W)，ICLR24

huggingface 找不到论文数据集，但有一个[类似数据集](https://link.zhihu.com/?target=https%3A//huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K)

WizardCoder 是把 WizardLM 提出的指令进化利用在编程领域的工作，对通用指令进化做了编程领域改造。

进化框架非常直观，包含一些方法和一个问题：

![](https://pica.zhimg.com/v2-b7215ee1b83892fbd268f8b6d9087ca0_r.jpg)

用 GPT3.5 做的数据生成。进化方法有几种，1. 增加约束项 2. 具体化某个约束 3. 要求增加题目的推理步骤 4. 提供一段错误代码误导模型 5. 增加时空复杂度要求

种子数据是 20K 的 [codealpaca](https://link.zhihu.com/?target=https%3A//github.com/sahil280114/codealpaca)，然后迭代生成多轮数据训练，每一轮数据和之前所有数据合并训练，直到观察到 HumanEval 的正确率下降停止迭代

总体效果：

![](https://pic2.zhimg.com/v2-dbab115224721490326010b51a7bc935_r.jpg)

因为多轮迭代是加数据量的，所以做了一个消融实验说明即使只用某一轮的，相同样本 / token 数的数据，进化后也比初始轮要好；而且作者验证了新生成内容和 humaneval 测试集的相关性比原始种子还低一些

![](https://pic1.zhimg.com/v2-98f7be8f89680616491a1cc5c5138796_r.jpg)

用不同模型生成数据的差异：GPT3.5 和 GPT4 差别不大，CodeLlama 差一些

![](https://pic3.zhimg.com/v2-a9d5a461efdba59cf086edd2914c9b2a_r.jpg)

### OctoPack

[OctoPack: Instruction Tuning Code Large Language Models](https://link.zhihu.com/?target=https%3A//openreview.net/forum%3Fid%3Dmw1PWNSWZP), ICLR24 spotlight

这篇提出了 commit pack 4T 预训练数据；还提出了 humanevalpack benchmark，包括六种编程语言下的写代码、修代码、代码解释任务  
commit pack 的子集 (74w sample) 做 sft，使得 6B 模型超过之前 starcoder 16B 的效果

CommitPack 就是 Github 上的一个 Commit，各种编程语言都有：

![](https://pic3.zhimg.com/v2-5611cd1ffc5e0c331ef3fef0f5fb5d3c_r.jpg)

以 python 为例

GPT4 对 CommitPack 的分类：

![](https://pic2.zhimg.com/v2-03386f2926ea5600fc62c9924514ec2b_r.jpg)

虽然作者收集了 4T 预训练数据，本文工作主要考虑在一个子集上微调的效果，用来微调的数据集：

![](https://pic4.zhimg.com/v2-dac18ca65ea290b1320217647c60c2d3_r.jpg)

作者考虑几类任务 EVALFIX (NL+C→C) ，EXPLAIN (NL+C→NL) ，SYNTHESIZE (NL→C) ；其中 EXPLAIN 的评测方式，是让模型解释代码，根据解释重新生成一份代码，再看新代码通过率

![](https://pica.zhimg.com/v2-fa0b079133459caffcca5435b213850c_r.jpg)

主要有三个结论：  
1. CommitPack 主要在 Code Fixing 帮助涨点 2. 只有代码预训练的模型，不会解释代码 3. COMMITPACKFT+OASST 效果比较好

![](https://pic1.zhimg.com/v2-b90ecb1b26bc812fdd503ad8149fff84_r.jpg)

名字解释一下：StarCoder -> OCTOCODER (16B)，CodeGeeX2 -> OCTOGEEX (6B)

一个有趣的事情：预训练的 bloomz，在 Go 和 Rust 上是 0 分（因为语料相对太少），但是经过 sft 后有一些分数，而 sft 数据中并没有 Go 和 Rust 相关内容，因此作者认为指令遵循的能力在不同语言之间有一些泛化性；以及作者提出某种编程语言在预训练见的越多，sft 后该语言的性能就越好，比如 Rust 占的比重最少 (1.5%)，因此表现就最差，很符合直觉

模型遇到的困难：即使两个任务非常相近，模型也可能会做其中一个而不会做另一个；模型在代码和自然语言之间切换困难；不会数字数

附录中还有一些过滤词表等有价值的内容

### XcodeEval

[xCodeEval: An Execution based Large Scale Multilingual Multitask Benchmark for Code Understanding, Generation, Translation and Retrieval](https://link.zhihu.com/?target=https%3A//openreview.net/forum%3Fid%3DwpTitXWGNO%26referrer%3D%255Bthe%2520profile%2520of%2520Weishi%2520Wang%255D%28%252Fprofile%253Fid%253D~Weishi_Wang2%29), ICLR24 被拒稿

收集了 codeforces 的 7.5k 题目和相关的 5M+ 解答，构造七个任务，分析 chatGPT 的表现

数据集的特点是量大、题多、语言多、有测例

收集的一份数据是这样，解答既有通过的代码，也有未通过的

![](https://pic4.zhimg.com/v2-7d65e8219f731e9f1a41c2eed7697e2d_r.jpg)

ChatGPT 在 humaneval 上 pass@1 达到 67，但是在 codeforces 上 pass@5 也只有 30，直观说明 codeforces 难很多

![](https://pic2.zhimg.com/v2-841aec3fb07252c83913ae9799bf8857_r.jpg)

各个语言通过率和 pass@k 中 k 的关系如上

注意不同语言的测试集其实不一样，几乎所有语言都有 c++ 解答，然而可能只有简单题有 python 解

作者提供了在检索、编译、写代码、修改代码、翻译任务上的模型表现

除了 c++ 和 Java，模型修改代码的通过率都显著大于直接写代码，我猜测是因为这两种语言涵盖了比较多的难题，对于难题来说，要 chatGPT 做出来可能只能是背一份标准答案。在语言翻译上，当翻译目标是 c++ 或者 python 时模型表现比较好。

![](https://pica.zhimg.com/v2-0de05ce351f55376e8b2eccb69162b4e_r.jpg)

从右图看，chatGPT 竟然在 1600 分段有 10% 的通过率，而常识告诉我 chatGPT 应该不可能做对 1200 分及以上的题。再看左图，对于某个时间点以后的题，chatGPT 的通过率大幅下降，说明 chatGPT 应该是在互联网上见过原题。

剩下值得 LLM 研究者看的内容不多，略过。

### CodeFeedback

[OpenCodeInterpreter: Integrating Code Generation with Execution and Refinement](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2402.14658)

造了一个大量，多轮，包含大模型和人类反馈的数据集 [Code-Feedback](https://link.zhihu.com/?target=https%3A//huggingface.co/datasets/m-a-p/Code-Feedback)

![](https://pic2.zhimg.com/v2-7b4e507d598bfc429f9eb2b27852190d_r.jpg)

薅开源羊毛：先从 Magicoder-OSS-Instruct、Python code of ShareGPT、Magicoder-Evol-Instruct 和 Evol-Instruct-Code 收集了 28w 问题，然后用 Qwen72B 进行难度打分 1-5，只保留难度为 4-5 的问题

编多轮数据的时候，使用 Packing 方法，用 BERT + KNN 把相似的单轮问题打包在一起

为了模型真实场景，对于每个问题，GPT3.5 生成一个初步回答，然后抽取代码片段并执行。将执行的输出和编译器结果给 GPT4，GPT4 给出一个认为正确的答案或者达到最大迭代次数才终止。  
​然后再模拟人类反馈：定义常见的人类反馈类别，包含语法和格式、效率、功能、清晰度、bug 等相关问题。然后让 GPT4 模型选择一个反馈，再自问自答。

生成的过程中，还会让 GPT4 估计生成错代码再 debug。

消融实验：

![](https://pic2.zhimg.com/v2-a9364f2b4d39d7f8070df74782d439cf_r.jpg)

这里比较有趣的是发现要用两份 110k 的 WizardCoder 混上 CodeFeedback 效果最好，看起来 WizardCoder 带来的涨幅还比较显著
