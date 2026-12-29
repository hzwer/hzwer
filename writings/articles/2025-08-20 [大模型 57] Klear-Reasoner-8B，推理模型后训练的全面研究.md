# [大模型 57] Klear-Reasoner-8B，推理模型后训练的全面研究

2025-08-20 · [知乎原文](https://zhuanlan.zhihu.com/p/1941505126624915738)

论文链接：[https://arxiv.org/pdf/2508.07629](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/2508.07629)，快手的团队出的

专栏上一篇：[[大模型 56] Open Vision Reasoner 通过语言认知行为迁移提升视觉推理能力](https://zhuanlan.zhihu.com/p/1939378225852703456)，下一篇：[[大模型 58] 众投未必正确，训个 RL 模型来裁决](https://zhuanlan.zhihu.com/p/1949429417714624110)

这几个月这种后训练的技术报告很多，但是实验细节清楚，结果 SoTA，模型相对比较大的工作并不多

这篇看起来相对扎实一些，所以仔细读一下

> 摘要：我们推出了 Klear-Reasoner，一款具备长推理能力的模型，该模型在解决问题时展现出深思熟虑的特质，并在多个基准测试中取得了卓越的性能。尽管当前社区中已有许多关于推理模型的优秀研究，但由于训练细节披露不完整，复现高性能推理模型仍面临诸多挑战。本报告对推理模型进行了深入分析，涵盖了从数据准备、长链式思维监督微调（long CoT SFT）到强化学习（RL）的整个后训练工作流程，并对每个实验组件进行了详细的消融研究。  
> 在 SFT 数据方面，我们的实验表明，少量高质量数据源比大量多样化数据源更有效，并且无需准确性过滤，困难样本也能取得更好的效果。  
> 此外，我们研究了当前 RL 中裁剪机制的两个关键问题：裁剪抑制了关键的探索信号，并忽略了次优轨迹。为应对这些挑战，我们提出了梯度保持裁剪策略优化（GPPO），该方法温和地反向传播来自裁剪标记的梯度。GPPO 不仅增强了模型的探索能力，还提高了其从负样本中学习的效率。  
> Klear-Reasoner 在数学和编程领域展现出了卓越的推理能力，在 AIME 2024 中得分 90.5%，在 AIME 2025 中得分 83.2%，在 LiveCodeBench V5 中得分 66.0%，在 LiveCodeBench V6 中得分 58.1%。

![](https://pic1.zhimg.com/v2-92c5f1524562b0372e678d1a6ba7b60c_r.jpg)

### 介绍

这里主要在说算法上要对重要性采样做调整，得到 GPPO

Clip-Higher 好像最近流传很开，确实不错，但还可以做得再细致一些

> 略过一些背景，对于强化学习，剪切重要性采样是一种常用的技术。剪切机制主要通过控制策略模型更新的幅度来确保训练的稳定性。通过深入分析，我们确定了当前剪切机制（Schulman et al.，2017）的两个问题：  
> **高熵 token 剪切**：在重要性采样中超过上限阈值 1+ε 的被剪切的 token 中，存在高熵 token，这些 token 通常对应于关键决策点上的有价值的探索行为。直接剪切这些 token 可能会导致探索过早终止，对模型的收敛后性能产生不利影响。尽管 DAPO（Yu et al.，2025）提出了 Clip-Higher 来通过将上限重要性采样阈值调整为 1+ε\_h 来缓解这个问题，但超过这个阈值的高熵 token 仍然面临同样的问题。  
> **负样本的延迟收敛**：当次优轨迹的重要性采样比率低于 1-ε 时，它们的梯度会被强制截断，防止模型基于这些信号进行更新，这反过来又会减慢收敛速度。  
> 为了解决上述两个问题，我们提出了一种梯度保持剪切策略优化（GPPO），它不会丢弃任何 token 的梯度。即使对于截断的 token，它们仍然被包含在反向传播的计算图中并参与梯度计算。GPPO 从这些 token 中反向传播的梯度可以被证明是有界且温和的。这种机制在保持训练稳定性和保留有价值的梯度信息之间取得了平衡。我们的实验结果表明，与使用 Clip-Higher 相比，GPPO 实现了更优越和更稳定的性能。通过将 long CoT SFT 与 GPPO RL 集成用于数学和编码任务，我们得到了 Klear-Reasoner-8B，一个在关键推理基准上超越 Qwen3-8B 和 DeepSeek-R1-0528-Distill-8B 的模型，如图 1 所示。Klear-Reasoner-8B 在 AIME2024 上取得了 90.5% 的成绩，在 AIME2025 上取得了 83.2% 的成绩，在 LiveCodeBench V5 上取得了 66.0% 的成绩，在 LiveCodeBench V6 上取得了 55.4% 的成绩。全面的消融验证了我们训练管道中每个组件的有效性。

此处略过 GRPO，Token-level GRPO 等背景介绍

### 方法

在本节中，我们将详细介绍用于训练 Klear-Reasoner 的监督微调和强化学习过程。

### 3.1 长链式思维监督微调

从高质量来源选 SFT 数据并去重，蒸馏 R1-0528，每题 16 个 response

虽然用 Qwen3-8B 打标了难度，但还是决定保留所有响应

150w sft，感觉不是很多；没有确保正确

> 对于数学和编码任务，我们采用了一种以质量为中心的数据构建策略，灵感来自 OpenThoughts（Guha et al.，2025），优先考虑高质量数据而不是表面多样性。这种方法体现在四个关键设计原则中：  
> **我们的提示仅从高质量来源中精选**：数学提示主要来自 OpenThoughts（Guha et al.，2025）、NuminaMath（LI et al.，2024）和 AceReason-Nemotron 1.1（Liu et al.，2025），而编码提示则来自 OpenThoughts、OpenCodeReasoning（Ahmad et al.，2025b）、AceReason-Nemotron 1.1、TACO（Li et al.，2023）、Apps（Hendrycks et al.，2021）和 Codeforces（Penedo et al.，2025）。  
> **为了确保数据的唯一性和防止污染，实施了严格的去重协议**，包括删除查询的精确匹配，并根据（Chen et al.，2025b，Liu et al.，2025）对测试样本进行 9-gram 重叠过滤。  
> **用于生成响应的教师模型是 Deepseek-R1-0528**，它通过采样为每个提示生成多达 16 个响应。  
> **在使用 Qwen3-8B（Yang et al.，2025）评估样本难度后，我们保留了所有响应**，因为大多数样本符合难度标准，与第 5.1.1 节的见解一致。  
> 通过这个过程，我们构建了一个包含 150 万个数学和编码样本的高质量推理数据集。为了有效利用这些高质量的推理数据，我们使用标准 SFT 目标对模型进行微调。

### 3.2 强化学习

### 3.2.1 数据整理

coding 题小于 16 测例或者 R1 pass@16 < 0.5 时全都扔掉，这样其实留下来的不多

数学题也是留下 R1 能大概率通过基于规则验证器的题

这样剩下的题只有代码 18K，数学 88K

> 我们的目标是为 RL 过滤高质量的推理数据。为此，我们开发了一个数据收集和验证管道，集成了来自各种来源的提示，包括 Skywork-OR1（He et al.，2025）、Acereason（Chen et al.，2025b）、NuminaMath（LI et al.，2024）和 DeepScaleR（Luo et al.，2025b；a）。采用了 9-gram 过滤机制来防止与常见基准数据集重叠（Chen et al.，2025b，Liu et al.，2025），并应用精确去重以确保每个样本的唯一性。  
> 对于代码问题，我们应用了多种过滤策略来减轻可能损害 RL 训练的噪声或低质量样本。我们首先删除测试用例少于 16 个的示例，因为这些示例更容易出现误报。对于每个保留的提示，我们使用 DeepSeek-R1-0120 生成 16 个完成。只有当 DeepSeek-R1-0120 的 pass@16 大于 0.5 时，才保留这些提示，从而减少由错误或不足的测试用例引入的噪声。  
> 对于数学问题，我们专注于确保正确性和清晰度，特别是因为原始数据通常从网络收集并通过 OCR 或解析器处理，可能包含大量噪声（例如，错误的问题或答案）。为了解决这个问题，我们使用 DeepSeek-R1-0120 为每个提示生成 16 个响应，并只保留那些大多数完成通过基于规则的验证器的响应。  
> 最后，经过这些严格的过滤步骤，我们构建了一个高质量的 RL 数据集，包含 88K 个数学样本和 18K 个代码样本。

### 3.2.2 梯度保持剪切策略优化

简单来说，就是把原本 GRPO 中要被裁减的 token 做梯度限制

> 在不使用剪切的经典 PPO 算法（Schulman et al.，2015；2017）中，我们可以推导出损失函数的梯度，如公式 9 所示。这里，(f(a,s)) 表示策略网络输出的 logits。(b) 遍历动作空间 ![\mathcal{A}](https://www.zhihu.com/equation?tex=%5Cmathcal%7BA%7D) 中在状态 (s\_{t}) 下的所有可能动作。  
>  ![[ \nabla_{\theta}\mathcal{L}^{\text{PPO}} = \mathbb{E}{t}\left[r{t}(\theta) \cdot \phi_{\theta}(a_{t},s_{t}) \cdot \hat{A}_{t}\right], ]](https://www.zhihu.com/equation?tex=%5B+%5Cnabla_%7B%5Ctheta%7D%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BPPO%7D%7D+%3D+%5Cmathbb%7BE%7D%7Bt%7D%5Cleft%5Br%7Bt%7D%28%5Ctheta%29+%5Ccdot+%5Cphi_%7B%5Ctheta%7D%28a_%7Bt%7D%2Cs_%7Bt%7D%29+%5Ccdot+%5Chat%7BA%7D_%7Bt%7D%5Cright%5D%2C+%5D)   
> 其中  
>  ![[ \nabla_{\theta}\mathcal{L}^{\text{PPO}} = \mathbb{E}{t}\left[r{t}(\theta) \cdot \phi_{\theta}(a_{t},s_{t}) \cdot \hat{A}_{t}\right], ]](https://www.zhihu.com/equation?tex=%5B+%5Cnabla_%7B%5Ctheta%7D%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BPPO%7D%7D+%3D+%5Cmathbb%7BE%7D%7Bt%7D%5Cleft%5Br%7Bt%7D%28%5Ctheta%29+%5Ccdot+%5Cphi_%7B%5Ctheta%7D%28a_%7Bt%7D%2Cs_%7Bt%7D%29+%5Ccdot+%5Chat%7BA%7D_%7Bt%7D%5Cright%5D%2C+%5D)   
> 然而，缺乏剪切允许重要性采样比率 ![r_{t}(\theta))](https://www.zhihu.com/equation?tex=r_%7Bt%7D%28%5Ctheta%29%29) 的范围为 ![(0,+\infty)](https://www.zhihu.com/equation?tex=%280%2C%2B%5Cinfty%29)。虽然这个广泛的范围通过允许在有希望的方向上进行显著的策略更新来增强探索，但这种过于激进的探索可能会由于过度大的梯度更新而导致训练不稳定。这可能导致振荡或发散的策略更新，最终阻碍收敛到最优策略。  
> 为了缓解上述问题，一种常见的方法是对重要性采样比率应用剪切，约束其上限和下限，如公式 6 和公式 3 所示。类似地，我们可以推导出应用剪切操作后的梯度表达式，如公式 10 所示。  
>  ![[ \nabla_{\theta}\mathcal{L}^{\text{PPO-clip}} = \mathbb{E}{t}\left[\mathbb{I}{t} \cdot r_{t}(\theta) \cdot \phi_{\theta}(a_{t},s_{t}) \cdot \hat{A}_{t}\right] ]](https://www.zhihu.com/equation?tex=%5B+%5Cnabla_%7B%5Ctheta%7D%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BPPO-clip%7D%7D+%3D+%5Cmathbb%7BE%7D%7Bt%7D%5Cleft%5B%5Cmathbb%7BI%7D%7Bt%7D+%5Ccdot+r_%7Bt%7D%28%5Ctheta%29+%5Ccdot+%5Cphi_%7B%5Ctheta%7D%28a_%7Bt%7D%2Cs_%7Bt%7D%29+%5Ccdot+%5Chat%7BA%7D_%7Bt%7D%5Cright%5D+%5D)   
> 其中  
>  ![[ \mathbb{I}{t} =  \begin{cases}  1, & \text{if } r{t}(\theta) \cdot \hat{A}{t} \leq \text{clip}(r{t}(\theta), 1-\epsilon, 1+\epsilon) \cdot \hat{A}_{t} \ 0, & \text{otherwise} \end{cases} ]](https://www.zhihu.com/equation?tex=%5B+%5Cmathbb%7BI%7D%7Bt%7D+%3D++%5Cbegin%7Bcases%7D++1%2C+%26+%5Ctext%7Bif+%7D+r%7Bt%7D%28%5Ctheta%29+%5Ccdot+%5Chat%7BA%7D%7Bt%7D+%5Cleq+%5Ctext%7Bclip%7D%28r%7Bt%7D%28%5Ctheta%29%2C+1-%5Cepsilon%2C+1%2B%5Cepsilon%29+%5Ccdot+%5Chat%7BA%7D_%7Bt%7D+%5C+0%2C+%26+%5Ctext%7Botherwise%7D+%5Cend%7Bcases%7D+%5D)   
> 从上述公式中，我们可以推断出以下内容：当![ (\hat{A}{t}>0) ](https://www.zhihu.com/equation?tex=+%28%5Chat%7BA%7D%7Bt%7D%3E0%29+)*时，只有当重要性采样比率* ![(r{t}(\theta)) ](https://www.zhihu.com/equation?tex=%28r%7Bt%7D%28%5Ctheta%29%29+) 落在范围 ![(0,1+\epsilon)](https://www.zhihu.com/equation?tex=%280%2C1%2B%5Cepsilon%29) 内时，梯度才会传播；当 ![ (\hat{A}{t}<0)](https://www.zhihu.com/equation?tex=+%28%5Chat%7BA%7D%7Bt%7D%3C0%29) *时，只有当* ![r{t}(\theta)](https://www.zhihu.com/equation?tex=r%7Bt%7D%28%5Ctheta%29) 落在范围![(1-\epsilon,+\infty)](https://www.zhihu.com/equation?tex=%281-%5Cepsilon%2C%2B%5Cinfty%29)内时，梯度才存在。与未剪切的情况相比，这种剪切机制有效地限制了梯度更新的范围，将正优势更新上限以防止过度鼓励，并将负优势更新下限以避免过度惩罚。  
> 尽管引入剪切操作在一定程度上稳定了训练，但完全丢弃剪切的 token 梯度也导致了两个关键问题。  
> **高熵 token 剪切**：剪切的一个关键副作用是，无论这些 token 是否包含有价值的探索行为，它都会无限制地抑制重要性采样比率超过预定义阈值 ![ (1+\epsilon)](https://www.zhihu.com/equation?tex=+%281%2B%5Cepsilon%29) 的所有 token 的梯度。在我们的初步实验中，我们观察到与（Yu et al.，2025，Chen et al.，2025a）报告的类似现象：与反思行为相关的高熵 token 通常位于关键决策分支。然而，由于它们的 ![r_{t}^{(j)}(\theta)](https://www.zhihu.com/equation?tex=r_%7Bt%7D%5E%7B%28j%29%7D%28%5Ctheta%29) 值升高，这些 token 通常在第一次 on-policy 更新后被剪切掉，严重阻碍了模型的探索能力。  
>    
> **负样本的延迟收敛**：当次优轨迹的重要性采样比率低于![ (1-\epsilon) ](https://www.zhihu.com/equation?tex=+%281-%5Cepsilon%29+)时，它们的梯度会被强制剪切，防止模型基于这些信号进行更新。结果，模型必须反复采样类似的次优轨迹，然后才能纠正其行为，导致在负样本上的收敛速度变慢，并阻碍及时的策略调整。  
>    
> 现有的方法，如 DAPO 的 clip-higher 操作，通过提高剪切上限来保留高熵 token，但未能解决根本问题，仍然固有地截断了某些样本的梯度信号。从根本上说，上述问题也源于剪切操作引起的副作用。因此，我们方法的核心动机是提出一种平衡的方法，桥接未剪切和剪切方法。这种方法旨在纳入超出剪切边界的样本的梯度信号，同时将这些越界梯度信号约束在定义的范围内。这种约束防止它们对梯度更新产生过度影响，从而保护训练稳定性。  
> 为了解决上述挑战，我们提出了一种梯度保持剪切策略优化（GPPO）。与传统技术完全丢弃剪切范围外的梯度不同，我们的方法引入了一种创新的截断机制，将先前剪切的 token 纳入计算图。这种设计确保了有价值的学习信号被保留，同时保持稳定的策略更新。具体来说，以 GRPO 损失为例，我们将公式 7 修改如下：  
> ![[ \mathcal{L}^{\text{GPPO}}(\theta) = \mathbb{E}{x \sim \mathcal{D}} \left[ \frac{1}{\sum{j=1}^{M} T_{j}} \sum_{j=1}^{M} \sum_{t=1}^{T_{j}} \min \left( \delta \tilde{A}^{(j)}, \text{clip}\left(\delta, \frac{1-\epsilon_{l}}{\operatorname{sg}(\delta)}\delta, \frac{1+\epsilon_{h}}{\operatorname{sg}(\delta)}\delta\right) \tilde{A}^{(j)} \right) \right] ]](https://www.zhihu.com/equation?tex=%5B+%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BGPPO%7D%7D%28%5Ctheta%29+%3D+%5Cmathbb%7BE%7D%7Bx+%5Csim+%5Cmathcal%7BD%7D%7D+%5Cleft%5B+%5Cfrac%7B1%7D%7B%5Csum%7Bj%3D1%7D%5E%7BM%7D+T_%7Bj%7D%7D+%5Csum_%7Bj%3D1%7D%5E%7BM%7D+%5Csum_%7Bt%3D1%7D%5E%7BT_%7Bj%7D%7D+%5Cmin+%5Cleft%28+%5Cdelta+%5Ctilde%7BA%7D%5E%7B%28j%29%7D%2C+%5Ctext%7Bclip%7D%5Cleft%28%5Cdelta%2C+%5Cfrac%7B1-%5Cepsilon_%7Bl%7D%7D%7B%5Coperatorname%7Bsg%7D%28%5Cdelta%29%7D%5Cdelta%2C+%5Cfrac%7B1%2B%5Cepsilon_%7Bh%7D%7D%7B%5Coperatorname%7Bsg%7D%28%5Cdelta%29%7D%5Cdelta%5Cright%29+%5Ctilde%7BA%7D%5E%7B%28j%29%7D+%5Cright%29+%5Cright%5D+%5D)   
> 这里， ![\delta = r_{t}^{(j)}(\theta)](https://www.zhihu.com/equation?tex=%5Cdelta+%3D+r_%7Bt%7D%5E%7B%28j%29%7D%28%5Ctheta%29) 是重要性采样比率， ![\operatorname{sg}(\cdot)](https://www.zhihu.com/equation?tex=%5Coperatorname%7Bsg%7D%28%5Ccdot%29) 表示停止梯度操作。值得注意的是，项 ![\frac{\delta}{\operatorname{sg}(\delta)}](https://www.zhihu.com/equation?tex=%5Cfrac%7B%5Cdelta%7D%7B%5Coperatorname%7Bsg%7D%28%5Cdelta%29%7D) 在数值上总是等于 1，因此前向计算保持不变。由于我们将梯度传播与剪切约束解耦，反向计算与标准剪切方法不同，后者直接丢弃落在剪切边界外的样本的梯度。我们提出的方法的梯度表达式如公式 12 所示。

![[ \nabla_{\theta}\mathcal{L}^{\text{GPPO}}(\theta) = \mathbb{E}{x \sim \mathcal{D}} \left[ \frac{1}{\sum{j=1}^{M} T_{j}} \sum_{j=1}^{M} \sum_{t=1}^{T_{j}} \mathcal{F}{j,t}(\theta) \cdot \phi{\theta}(a_{j,t},s_{j,t}) \cdot \tilde{A}^{(j)} \right], ]](https://www.zhihu.com/equation?tex=%5B+%5Cnabla_%7B%5Ctheta%7D%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BGPPO%7D%7D%28%5Ctheta%29+%3D+%5Cmathbb%7BE%7D%7Bx+%5Csim+%5Cmathcal%7BD%7D%7D+%5Cleft%5B+%5Cfrac%7B1%7D%7B%5Csum%7Bj%3D1%7D%5E%7BM%7D+T_%7Bj%7D%7D+%5Csum_%7Bj%3D1%7D%5E%7BM%7D+%5Csum_%7Bt%3D1%7D%5E%7BT_%7Bj%7D%7D+%5Cmathcal%7BF%7D%7Bj%2Ct%7D%28%5Ctheta%29+%5Ccdot+%5Cphi%7B%5Ctheta%7D%28a_%7Bj%2Ct%7D%2Cs_%7Bj%2Ct%7D%29+%5Ccdot+%5Ctilde%7BA%7D%5E%7B%28j%29%7D+%5Cright%5D%2C+%5D)

![](https://pic3.zhimg.com/v2-765add8a74c3a3cbe579e5e47b59293c_r.jpg)
> 通过比较公式 10 和公式 12，我们观察到我们的方法避免了梯度变为零的情况，这意味着它充分利用了所有样本的梯度信号。具体来说，当正样本具有较大的重要性采样比率 ![\delta > 1 + \epsilon_{h}](https://www.zhihu.com/equation?tex=%5Cdelta+%3E+1+%2B+%5Cepsilon_%7Bh%7D) 时，它可能对应于高熵 token。我们的方法保留了这些样本的梯度，从而增强了模型的探索能力。相反，当负样本具有 ![\delta < 1 - \epsilon_{l}](https://www.zhihu.com/equation?tex=%5Cdelta+%3C+1+-+%5Cepsilon_%7Bl%7D) 时，标准剪切机制会丢弃其梯度，导致收敛延迟。通过在这些情况下保留梯度，我们的方法能够更快地从负样本中学习，从而为模型提供更强的快速试错能力。  
> 特别值得注意的是，尽管我们的方法纳入了剪切范围外的样本的梯度贡献，但它仍然保持稳定的策略更新。这是因为对于在条件 ![\delta < 1 - \epsilon_{l}](https://www.zhihu.com/equation?tex=%5Cdelta+%3C+1+-+%5Cepsilon_%7Bl%7D) 和 ![\tilde{A}^{(j)} < 0](https://www.zhihu.com/equation?tex=%5Ctilde%7BA%7D%5E%7B%28j%29%7D+%3C+0) 下剪切的 token，它们的反向传播梯度被约束为 ![1 - \epsilon_{l}](https://www.zhihu.com/equation?tex=1+-+%5Cepsilon_%7Bl%7D) ，而对于在条件 ![\delta > 1 + \epsilon_{h}](https://www.zhihu.com/equation?tex=%5Cdelta+%3E+1+%2B+%5Cepsilon_%7Bh%7D) 和 ![\tilde{A}^{(j)} > 0](https://www.zhihu.com/equation?tex=%5Ctilde%7BA%7D%5E%7B%28j%29%7D+%3E+0) 下剪切的 token，它们的梯度被约束为 ![1 + \epsilon_{h}](https://www.zhihu.com/equation?tex=1+%2B+%5Cepsilon_%7Bh%7D)。换句话说，对于剪切的 token，我们以受控的方式调整它们的梯度，以确保训练稳定性，避免如公式 9 中描述的剧烈梯度更新。  
> 总之，我们的方法不仅加速了模型在从负样本中学习时的收敛，还通过高熵 token 促进了探索，同时通过适度的梯度反向传播保持了训练稳定性。GPPO 的更一般形式如附录 A.2 所示。此外，MiniMax-M1（Chen et al.，2025a）的并行工作通过他们提出的 CISPO 方法探索了相关方向。为了在所有 token 上启用梯度反向传播，CISPO 采用带有校正分布的 vanilla REINFORCE 目标进行 RL 训练。虽然附录 A.1 揭示了 CISPO 和我们的方法 GPPO 之间的梯度相似性，但它们的更新策略在根本上有所不同。GPPO 采用了第 2.1 节中建立的悲观更新原则：当优势 (\hat{A}\_{t}) 为正时，GPPO 抑制过于乐观的更新，而 CISPO 不施加任何限制；相反，当优势为负时，GPPO 不施加限制，而 CISPO 施加限制。关键的是，这种区别源于不同的设计理念。GPPO 通过梯度分析得出了更原则性的剪切方法，而 CISPO 更倾向于启发式设计。

### 3.2.3 结合 SFT 损失的 RL 训练

我对这个 trick 感觉一般，毕竟 RL 的 sample 数量比起上阶段 SFT 差很远

> 与 Yue et al.（2025）类似，我们计算每个 rollout 中生成的正例的语言模型（LM）损失，并将这个损失纳入 RL 训练过程。首先，我们认为 **SFT 损失可以提高正例的利用效率**。此外，**正例上的 SFT 损失在训练过程中充当锚点**，约束策略模型的输出以保持合理的分布。我们认为这有助于 **减轻奖励黑客行为** 并 **增强训练稳定性**。  
> 类似地，我们采用 token 级别的损失，相应的公式如下：  
>  ![[ \mathcal{L}^{\text{LM}}(\theta) = -\frac{1}{\sum_{j \in \Phi} T_{j}} \sum_{j \in \Phi} \sum_{t=1}^{T_{j}} \pi_{\theta}(a_{t}|s_{t}) ]](https://www.zhihu.com/equation?tex=%5B+%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BLM%7D%7D%28%5Ctheta%29+%3D+-%5Cfrac%7B1%7D%7B%5Csum_%7Bj+%5Cin+%5CPhi%7D+T_%7Bj%7D%7D+%5Csum_%7Bj+%5Cin+%5CPhi%7D+%5Csum_%7Bt%3D1%7D%5E%7BT_%7Bj%7D%7D+%5Cpi_%7B%5Ctheta%7D%28a_%7Bt%7D%7Cs_%7Bt%7D%29+%5D)   
> 其中， ![\Phi](https://www.zhihu.com/equation?tex=%5CPhi) 表示 rollout 中正确样本的索引集合。最终的 ![\mathcal{L}^{\text{LM}}(\theta)](https://www.zhihu.com/equation?tex=%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BLM%7D%7D%28%5Ctheta%29) 与 GPPO 损失联合训练，相应的表达式如下：  
>  ![[ \mathcal{L}(\theta) = \mathcal{L}^{\text{GPPO}}(\theta) + \alpha \mathcal{L}^{\text{LM}}(\theta) ] ](https://www.zhihu.com/equation?tex=%5B+%5Cmathcal%7BL%7D%28%5Ctheta%29+%3D+%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BGPPO%7D%7D%28%5Ctheta%29+%2B+%5Calpha+%5Cmathcal%7BL%7D%5E%7B%5Ctext%7BLM%7D%7D%28%5Ctheta%29+%5D+) 其中， ![\alpha](https://www.zhihu.com/equation?tex=%5Calpha) 是一个超参数，用于平衡这两种损失的权重。

### 3.2.4 数学和代码 RL 的奖励设计

代码按测例给分，能提高性能，非常合理

> 我们的强化学习框架为数学推理和代码生成任务采用了不同的奖励方案。  
> **对于数学任务**，我们使用 **二元奖励系统**，其中解决方案根据最终正确性获得正奖励或负奖励。值得注意的是，我们 **惩罚未能在指定的 `<think>...</think>` 标签内封装其推理过程的响应**。  
> **对于代码任务**，RL 经常面临 **稀疏奖励** 的挑战，特别是在代码生成中，模型可能产生大部分正确的解决方案，但仅在极端情况下失败。传统的方法将这些样本完全标记为负，忽视了它们的部分正确性。我们认为这些部分正确的解决方案包含有价值的学习信号。为了克服这一挑战，我们引入了一种基于测试用例通过率的 **软奖励机制**。例如，如果生成的代码通过了 16 个测试用例中的 4 个，它将获得比例奖励 0.25（4/16）。  
> 这种 **软 pass@k 奖励系统** 提供了 **细粒度的反馈**，减轻了稀疏奖励，保留了部分正确解决方案的学习信号，并鼓励了 **渐进的质量改进**。

### 4 评估

在本节中，我们将展示 Klear-Reasoner-8B 的最终实验结果。首先，我们详细描述训练配置，然后分析训练结果，最后讨论评估结果。

### 4.1 训练细节

sft 学习率似乎比较大，RL学习率却相当小。RL这里数学和coding是分开做的。

> 以下是 Klear-Reasoner-8B 的训练过程描述。Klear-Reasoner-8B 基于 Qwen3-8B-Base 模型，首先通过长链式思维监督微调（long CoT SFT）进行微调，然后在数学和编码任务上使用强化学习（RL）进行训练。  
> **对于训练数据**，我们从各种来源收集数学和编码问题，并应用 9-gram 过滤以去除与评估集污染的数据，遵循（Liu et al.，2025）。  
> **对于长 CoT SFT 数据**，我们使用 DeepSeek-R1-0528 为每个问题生成响应。无论是长 CoT SFT 还是 RL，我们都将最大训练长度设置为 32K。  
> **在长 CoT SFT 期间**，我们采用最大学习率 8e⁻⁵，使用余弦衰减策略，降至最小值 4e⁻⁵，总共训练 4 个周期以确保模型收敛，遵循 Guha et al.（2025）。  
> **对于 RL**，我们采用多阶段训练方法，每步的全局批量大小为 128。具体来说，我们采用两阶段训练方法，首先训练数学 RL，然后训练代码 RL。我们使用离策略训练策略，数学 RL 的恒定学习率为 1e⁻⁶，小批量大小为 16；代码 RL 的恒定学习率为 5e⁻⁷，小批量大小为 32。对于 rollout，我们为每个提示采样 8 个响应。值得一提的是，我们使用测试用例的通过率作为代码 RL 的奖励。  
> **RL 训练与 SFT 损失联合进行**，如第 3.2.3 节所述，其中我们将 (\alpha) 设置为 0.1。此外，我们利用第 3.2.2 节中提出的 GPPO。我们仅应用第 2.4 节中描述的 token 级别的策略梯度损失和第 2.3 节中描述的 Clip-Higher，其中 (\epsilon\_{h} = 0.28)，遵循（He et al.，2025），在训练期间不使用 KL 损失。

这个表比较奇怪的是，模型 SFT 和 RL 都在 32K 训练，但是用 64K 能测出好结果（可能是 YaRN 的影响？）

![](https://pic4.zhimg.com/v2-94f8d9cc56d6a6aa8d501b03dae6ea7b_r.jpg)
> **表 1**：我们报告了平均 pass@1 结果（avg@n），所有其他评估指标均遵循 DeepSeek-R1 评估框架（temperature=0.6，top\_p=0.95）。LCB 表示 LiveCodeBench。默认情况下，我们包括模型开发人员提供的官方性能数据（如果可用）。否则，† 表示基于官方推荐配置的评估结果。标记为♠的模型表示最大推理长度为 96K tokens，而标记为♣的模型表示最大推理长度为 64K tokens；所有其他模型使用 32K 推理长度。给定数据集上的最佳分数用 **粗体** 标记，第二好的分数用 **下划线** 标记。

### 4.2 基准和基线

> 我们在具有挑战性的基准上评估模型，以评估其能力。对于数学能力，我们测量在 AIME2024、AIME2025 以及 HMMT2025 Feb 上的性能。对于编码能力，我们使用 LiveCodeBench V5（涵盖 2024 年 8 月至 2025 年 2 月）和 LiveCodeBench V6（涵盖 2025 年 2 月至 2025 年 5 月）。  
> 我们将我们的模型与几个强大的基线进行比较，包括 OpenReasoning-Nemotron-7B（Ahmad et al.，2025a）、Deepseek-R1-0528-Distill-8B（DeepSeek-AI et al.，2025）、Qwen3-8B（Yang et al.，2025）、POLAR-4B-Preview（An et al.，2025）、AceReason-Nemotron-1.1-7B（Liu et al.，2025）、MiMo-7B-RL（Xiaomi，2025）、AReal-boba-RL-7B（Fu et al.，2025）和 Skywork-OR1（He et al.，2025）。

### 4.3 评估结果

> 如表 1 所示，我们展示了在数学和代码基准上的评估结果。我们得出以下结论：  
> **SFT 模型性能**：Klear-Reasoner-8B-SFT 模型的性能与 Qwen3-8B 相当。值得注意的是，虽然 Qwen3-8B 是通过从更大模型中进行 logits 蒸馏获得的，但 Klear-Reasoner-8B-SFT 仅通过数据蒸馏（即长 CoT SFT）进行训练，这证明了我们长 CoT SFT 方法的有效性。  
>    
> **RL 模型性能**：在 SFT 模型的基础上，我们通过数学和代码任务的 RL 微调进一步优化了 Klear-Reasoner-8B。在 32K 推理预算下，Klear-Reasoner-8B 已经匹配了在 64K/96K 推理预算下运行的社区 SOTA 模型的性能，在 AIME2024 上取得了 83.2% 的成绩，在 AIME2025 上取得了 75.6% 的成绩，在 HMMT2025 上取得了 60.3% 的成绩，在 LiveCodeBench V5 上取得了 61.6% 的成绩，在 LiveCodeBench V6 上取得了 53.1% 的成绩。  
>    
> **更多的推理预算**：当我们将推理预算扩展到 64K 并采用 YaRN（Peng et al.，2024）方法，缩放因子为 2.5 时，Klear-Reasoner-8B 实现了最佳性能，在 AIME2024 上取得了 90.5% 的成绩，在 AIME2025 上取得了 83.2% 的成绩，在 HMMT2025 上取得了 70.8% 的成绩，在 LiveCodeBench V5 上取得了 66.0% 的成绩，在 LiveCodeBench V6 上取得了 58.1% 的成绩。值得注意的是，无论是长 CoT SFT 还是 RL，我们的模型都只在 32K 长度上进行训练。  
>    
> **RL 微调超越了数据密集型 SFT**：OpenReasoning-Nemotron-7B 是从 Qwen2.5-7B 使用来自 DeepSeek-R1-0528-Distill-8B 的 500 万个长 CoT 蒸馏样本中得出的。尽管 Klear-Reasoner-8B-SFT（使用较少的数据样本进行训练）的性能低于 OpenReasoning-Nemotron-7B（Ahmad et al.，2025a），但使用 64K 推理预算的 RL 训练的 Klear-Reasoner-8B 仍然显著超越了 OpenReasoning-Nemotron-7B。这验证了 RL 微调可以有效弥补训练数据有限的劣势，并进一步提升模型性能。

| 基准 | Easy Only True | Easy Mixed | Hard Only True | Hard Mixed | Overall Only True | Overall Mixed |
| --- | --- | --- | --- | --- | --- | --- |
| AIME 2024 | 45.00 | 40.22 | 45.63 | 47.29 | 44.58 | 42.92 |
| AIME 2025 | 31.25 | 30.63 | 33.13 | 33.54 | 32.29 | 32.50 |
| LiveCodeBench V5 | 20.79 | 20.07 | 25.81 | 26.88 | 24.73 | 23.66 |

> **表 2**：数据正确性对不同基准上模型性能的影响。每个组比较了仅在正确数据上训练的结果（Only True）与在包含正确和错误数据的混合数据上训练的结果（Mixed），评估了 easy、hard 和 overall 子集。实验在 OpenR1-Math-220k 数据集的平衡子集（通过 K-Center Greedy 选择）上进行。粗体值表示每个组（easy、hard 或 overall）内的最佳性能。

| 基准 | QwQ-32B | DeepSeek-R1-0120 | DeepSeek-R1-0528 |
| --- | --- | --- | --- |
| AIME 2024 | 62.71 | 67.71 | 73.54 |
| AIME 2025 | 53.13 | 50.00 | 64.58 |
| LiveCodeBench V5 | 44.44 | 50.90 | 53.05 |

R1 0528 比起 0120 主要就是 AIME 涨的多

> **表 3**：不同教师模型对监督微调性能的影响。粗体值表示跨教师模型的最佳性能。请注意，DeepSeek-R1-0528 下的结果对应于早期阶段的 SFT 模型。这些结果表明，即使从高性能 SFT 模型开始，精心设计的 RL 方法也可以进一步增强模型能力。

### 5 分析

> 在本节中，我们对长链式思维 SFT 和 RL 方法进行详细的分析研究。这些实验中使用的 SFT 模型与之前介绍的 Klear-Reasoner-8B-SFT 不同，而是基于我们早期版本的 SFT 模型（如表 3 所示）。在所有评估中，我们严格控制单个变量，以确保有效和公平的比较。

### 5.1 SFT 分析

### 5.1.1 数据正确性的影响

这里说是用正确错误混合数据训练，hard 上点更高，其实我感觉是因为采样问题比较大，每个题固定 roll 16 解，导致正确解分布严重偏向简单题

用错数据比没数据好，但是我感觉不会比对数据好

从 nvidia OCR 就说要用错数据，然后做一些实验，反正我目前不太信

> 理解 CoT 样本的正确性对于有效的模型训练至关重要。我们的研究利用了提供明确正确性标签的 OpenR1-Math-220k 数据集，并揭示了数据正确性对性能的影响在很大程度上取决于任务的难度，这挑战了仅使用正确数据总是最优的传统观念。  
> 最初，当比较在精心策划的完整数据集的平衡子集上进行的 SFT 性能时，我们观察到仅使用正确 CoT 数据进行训练与使用正确和错误响应的混合进行训练之间没有统计学上的显著差异。例如，如表 2 的“Overall”列所示，性能差距很小：AIME 2025 基准在仅使用正确数据训练时得分为 32.29%，而在混合数据训练时得分为 32.50%。  
> 关键的见解出现在我们通过模型注释的难度标签将数据集分为简单和困难子集时。通过这种方式，出现了一个显著的差异。**对于简单任务**，仅使用正确数据进行训练始终产生更好的结果。例如，在 AIME 2024 基准上，仅使用正确数据训练导致性能比使用混合响应训练提高了 4.78%。这表明，当底层推理相对简单且与模型的先验能力很好地对齐时，接触错误路径主要起到有害噪声的作用，干扰了模型对已建立、正确模式的理解。

| 基准 | Top1 | Top2 | Top4 | Top6 | Top8 | Top10 |
| --- | --- | --- | --- | --- | --- | --- |
| AIME 2024 | 40.83 | 37.71 | 37.29 | 33.96 | 29.38 | 30.42 |
| AIME 2025 | 36.04 | 31.86 | 29.79 | 29.17 | 28.96 | 30.63 |
| LiveCodeBench V5 | 24.37 | 20.79 | 19.80 | 13.35 | 19.89 | 14.70 |
| LiveCodeBench V6 | 23.47 | 23.85 | 20.61 | 14.50 | 19.66 | 14.31 |

> **表 4**：结合 Top-K 高质量数学数据子集对 SFT 性能的影响。对于每个 Top-K 设置，我们使用 K-Center 贪心算法构建一个包含 31,600 个示例的训练集。粗体值表示每个 Top-K 设置下的最佳性能。

| 基准 | Top1 | Top2 | Top4 | Top6 |
| --- | --- | --- | --- | --- |
| AIME 2024 | 31.25 | 28.33 | 27.71 | 28.33 |
| AIME 2025 | 27.50 | 25.42 | 23.33 | 22.29 |
| LiveCodeBench V5 | 26.52 | 27.24 | 26.97 | 25.18 |
| LiveCodeBench V6 | 26.53 | 29.20 | 28.24 | 25.38 |

> **表 5**：结合 Top-K 高质量代码数据子集对 SFT 性能的影响。对于每个 Top-K 设置，我们使用 K-Center 贪心算法构建一个包含 31,600 个示例的训练集。粗体值表示每个 Top-K 设置下的最佳性能。  
> **相比之下，对于困难任务**，将错误示例与正确示例一起纳入训练中，令人惊讶地提高了性能。在 AIME 2024 困难子集上，使用混合数据训练的准确性比仅使用正确样本训练高出 1.66%。这个反直觉的发现表明，在具有高不确定性和较弱初始学习信号的情况下，错误示例起到了有价值的作用。它们提供了必要的对比，帮助模型更好地理解正确的推理路径，并可能促进探索，从而提高性能。  
> 这个观察结果与我们在第 3.1 节中描述的数据构建策略一致，我们选择不过滤困难样本的正确性，因为它们可能对模型的学习过程有益。

### 5.1.2 教师模型消融实验

QwQ-32B 就是不那么好蒸馏，而且和 R1 混在一起会坏事，应该是共识了

> 本节通过消融实验评估**教师模型选择**对监督微调（SFT）效果的影响。具体做法是：固定使用 OpenThoughts3-1.2M 数据集中的同一批 prompt，分别用三种不同的教师模型——QwQ-32B、DeepSeek-R1-0120 和 DeepSeek-R1-0528——生成回答，随后进行 SFT，并在相同条件下比较学生模型的最终表现。  
> 从表 3 可以观察到明显的性能差距：  
> **DeepSeek-R1-0528**（我们设置中最强的教师）生成的蒸馏数据，在所有基准测试中均带来最高的学生模型性能。  
> **QwQ-32B** 生成的数据则导致最弱的结果。  
> 这些差异突出表明**教师质量是蒸馏式 SFT 的瓶颈**：  
> 更强的教师模型能够产生更准确、连贯且结构化的回答，提供更丰富的训练信号，从而提升学生模型的泛化能力。  
> 较弱的教师可能生成模糊或不完整的答案，引入噪声并降低下游性能。  
> 因此，**选择能力强的教师模型**对于实现高效的知识迁移至关重要。

### 5.1.3 数据质量与多样性的权衡

> 在选择训练数据时，经常需要在“数据质量”与“多样性”之间做权衡。高质量数据往往只来自少数几个源头，从而限制了其多样性；反之，如果引入更多来源的数据以提升多样性，整体数据质量又可能下降。本节探讨如何为数学与代码推理任务的长链式思维（long-CoT）数据集在质量与多样性之间取得平衡。我们沿用 OpenThoughts（Guha et al., 2025）给出的数据质量排序。数学与代码任务的实验结果分别见表 4 与表 5。  
> 从结果中可以观察到一条清晰的趋势：仅使用 Top-1 或 Top-2 最高质量来源进行微调的模型表现最佳；随着引入的数据来源增多，性能持续下降。该模式在数学与代码两个领域均成立，且与 OpenThoughts 的报告一致。我们将这种现象归因于两个主要原因：  
> 高质量来源往往囊括了最行之有效、内部一致的推理模式，这些模式对解决数学与代码等复杂任务至关重要。在训练预算固定的前提下，模型更受益于聚焦于这类核心推理模式。  
> 引入低质量来源的边际效用为负。这些来源难免带来噪声，例如逻辑漏洞、错误推导或低效解题策略，在训练时会与有限模型容量产生竞争。此外，异质来源之间可能存在冲突的推理风格，进一步干扰学习并降低训练效率。  
> 综上所述，要在长链式思维推理中取得强劲表现，优先考虑数据质量与内部一致性，远比一味追求表面多样性更为有效。基于上述发现，我们的长链式思维 SFT 数据主要取自少数几个高质量数据集，而非广而杂的数据集。具体而言，数学数据主要来自 OpenThoughts；代码数据则主要来自 OpenCodeReasoning、TACO、APPS 与 Codeforces。

### 5.2 RL 分析

### 5.2.1 Gradient-Preserving Clipping Policy Optimization（GPPO）的有效性

GPPO 看起来不错，值得一试

![](https://pic1.zhimg.com/v2-7569f12735ec6d65479fb0b7e9fefff4_r.jpg)
> 本节考察 GPPO 对 RL 训练的影响。图 2(a) 与 2(b) 分别给出了在 AIME2024 与 LiveCodeBench V5 上的评估结果。与传统截断方法（GRPO w/ Clip-Higher）相比，我们的方案在两个基准上均获得了更优的性能。我们将这些提升归因于以下两个关键因素：  
> **更好地利用高熵 token**。高熵 token 通常对应策略中的关键决策点。传统截断方法由于重要性采样比过大，会丢弃这些 token 的梯度，从而限制了模型的探索能力。尽管 DAPO 的 clip-higher 方法在一定程度上缓解了这一问题，但超出边界的 token 仍会被直接截断，问题并未根本解决。相比之下，我们的方法保留了这些 token 的梯度，并在有界范围内对其进行约束，以温和的方式更新模型参数，确保模型始终维持探索能力。  
> **负样本收敛加速**。传统截断方法对低于下界的重要性采样比直接截断梯度，导致模型无法利用这些负信号，必须反复采样相似的负轨迹才能修正行为。而我们的方法能够充分利用这些负样本，减少重复采样，从而显著提升快速试错的能力。  
> 我们还观察到，同期工作 CISPO 在 AIME2024 上相较传统截断方法也有明显提升，这进一步验证了“对被截断 token 进行梯度反传”这一思路的有效性。然而，直接将 GPPO 与 CISPO 比较可以发现：GPPO 不仅在基准测试上表现更稳定，而且在 AIME2024 与 LiveCodeBench V5 上的收敛效果也更好。我们认为这一优势来源于 GPPO 的“悲观更新”策略。由于 GPPO 保留了 min(·) 操作，当优势 ˆAt 为正时，它会抑制过于乐观的更新；而 CISPO 基于 REINFORCE 的公式则没有这种限制。相反，当优势为负时，GPPO 不对更新幅度施加限制，而 CISPO 则会进行限制。这种悲观更新机制使得 GPPO 在优化信号上更清晰，策略训练也更稳定。  
> 值得指出的是，如图 2(c) 所示，三种方法的训练过程均保持稳定，大多数梯度范数介于 0.05 与 0.08 之间。这表明将梯度流与截断约束解耦不仅提升了学习能力，也维持了训练的鲁棒性。

### 5.2.2 RL 训练中 SFT 损失的影响

RL 中适度 SFT 是好的，有些参数要调

> 本节研究式 (14) 中超参数 α 的不同取值所带来的影响。如表 6 所示，除 α = 0.05 在 AIME2024 上略有下降外，其余 α > 0 的情形均优于 α = 0。这说明引入适度的 SFT 监督可以有效引导策略产生更高质量的响应，从而提升模型性能。当 α = 0.1 时，效果最佳。我们认为，合适的 α 可以提高正样本在训练中的利用效率。同时，SFT 监督起到了策略正则化的作用，使输出分布保持在合理范围内。然而，过大的 α 会过度放大有限正 SFT 样本的梯度，导致策略对这些特定样本过拟合，进而抑制两个关键能力：从负轨迹中学习的能力，以及自主探索新解空间的能力。

![](https://pic4.zhimg.com/v2-d92e7a8a1a1b9d03043d19b5c6adff9b_r.jpg)

### 5.2.3 Soft Reward 与 Hard Reward 对比

因为代码测例经常有错，或者是 python 因为系统原因很多题无法完全通过，所以软奖励肯定会好，符合直觉

> Soft reward 与 hard reward 策略的比较显示，soft reward 具有明显优势。如图 3(a) 与 3(b) 所示，按测试用例通过率比例给予奖励，其平均奖励始终高于 hard reward 基线。密集监督使模型能从部分正确的输出中学习，缓解了奖励稀疏问题，并提供了更丰富的训练信号。  
> 除提升平均奖励外，soft reward 还降低了奖励方差，这对策略优化的稳定性至关重要。在 hard reward 设置下，奖励的二元性导致波动剧烈，尤其在早期完全正确的解很少时，策略梯度估计的方差增大，训练噪声增加。相比之下，soft reward 提供连续且结构化的反馈，学习过程更稳定，梯度更加一致。  
> 这些在奖励密度与稳定性上的改进最终提升了下游性能。如图 3(a) 所示，采用 soft reward 的模型在 LiveCodeBench V5 上得分 61.0，高于 hard reward 的 59.2，1.8 分的提升验证了缓解奖励稀疏与方差问题不仅能改善学习动态，也能增强代码 RL 的泛化能力。

## 5.2.4 通过测试用例过滤改进代码 RL

> 我们观察到，开源代码数据集中某些测试用例存在缺陷，会导致正确代码执行失败。为了减轻代码 RL 训练中此类问题用例的负面影响，我们采用基于估计 pass@16 分数的数据过滤策略。将该过滤策略应用于 DeepScaleR 数据集并训练 100 个 RL step 后，发现使用过滤数据训练的模型在 LiveCodeBench V5 的最终性能上持续优于未过滤数据训练的模型，如图 4 所示。此外，使用过滤数据的模型在训练过程中表现出更平稳的上升趋势。这些改进表明，测试用例过滤减少了因测试缺陷导致的正确结果被误判为负样本的情况，从而提供了更可靠的强化学习信号，使策略优化更高效。

## 5.2.5 零优势样本过滤的影响

这个工作因为 rollout 只有 8 次，那就有很大比例的零优势组，所以要着重处理

> 在 GRPO 中，当某个 prompt 生成的所有响应全部正确或全部错误时，该组的优势为零。这就引出一个问题：这类“零优势组”在强化学习优化中扮演什么角色？我们在实验中研究了训练时过滤掉这些零优势组的影响。  
> 结果如图 5(a) 所示。过滤配置在 AIME2024 基准上表现出持续且稳定的提升，说明移除零优势样本有助于保持清晰的优化信号。相反，未过滤配置虽然在奖励值上稳定增长，但 AIME2024 性能却出现明显波动。这表明，即使奖励优化看似未受影响，零优势样本的存在仍会使模型泛化能力变得不可预测。  
> 从策略梯度优化的角度可以解释这一现象：零优势样本产生的策略梯度为零，无法提供有效学习信号。更关键的是，大量此类样本会稀释非零优势样本的贡献，造成优化方向的不明确。这不仅减缓学习速度，还可能引入训练噪声，导致泛化性能的不稳定。零优势样本过滤通过聚焦于提供更清晰、可操作信号的样本，缓解了这些问题。

## 总结

感觉 sft 和 RL 规模都不是很大，但是点却意外的高

> Klear-Reasoner 通过将长链式思维监督微调（long-CoT SFT）**与**梯度保留截断策略优化（Gradient-Preserving Clipping Policy Optimization, GPPO）相结合，在数学与编程推理能力上取得了显著进展。  
> **质量优先的 SFT 策略**确保模型始终学习准确、可靠的推理模式；  
> **GPPO** 突破了传统截断机制的限制，保留所有 token 的梯度信息，既维持训练稳定，又实现有效探索；  
> 配套的**软奖励设计、数据过滤以及适度的 SFT 监督**等技术，进一步提升了强化学习的效率。  
> 在多项极具挑战性的基准测试上，Klear-Reasoner 均达到或超越了同量级模型的当前最佳水平。这些结果证明：**系统化的数据策划、有针对性的监督微调，以及精心设计的强化学习优化策略**，能够共同带来长链式推理能力的显著提升。
