# [大模型 60] SGD、Adam 到 Muon，优化器知识扫盲

2025-09-16 · [知乎原文](https://zhuanlan.zhihu.com/p/1951321670942986841)

专栏上一篇：[[大模型 59] IFEval 大模型指令遵循测试](https://zhuanlan.zhihu.com/p/1949519308641272467)

自 17 年的 AdamW 以来，新的优化算法不少，但是被社区广泛关注和验证的并不多

最近 Muon 有越来越火的趋势，来学习一下

参考资料：[Muon：有望成为下一代Adam的优化器](https://zhuanlan.zhihu.com/p/1941915712949051758)；[Muon续集：为什么我们选择尝试Muon？](https://zhuanlan.zhihu.com/p/28129254107)；[QK-Clip：让Muon在Scaleup之路上更进一步](https://zhuanlan.zhihu.com/p/1928077863275467521)；[Kimi k2 中的Muon 优化器](https://zhuanlan.zhihu.com/p/1929938106150257267)；[AdaMuon：能否进一步助力Muon替代Adam？](https://zhuanlan.zhihu.com/p/1943999201227810425)

深度学习模型一次优化的步骤：

1. 前向传播：模型接收输入数据，逐层计算并生成输出。这个过程会得到一个预测结果，然后将预测结果与真实标签进行比较，计算出损失函数 L(θt​) 的值。

2. 反向传播：利用链式法则，从损失函数开始，逐层向后计算损失函数对模型参数的梯度∂L(θt​)。

3. 参数更新：利用前面计算出的梯度，根据特定的优化器算法来更新模型参数。

形式化地：

1. ![\theta_t \rightarrow \partial L(\theta_t)](https://www.zhihu.com/equation?tex=%5Ctheta_t+%5Crightarrow+%5Cpartial+L%28%5Ctheta_t%29)  
2. ![\partial L(\theta_t) \rightarrow h(\partial L(\theta_t))](https://www.zhihu.com/equation?tex=%5Cpartial+L%28%5Ctheta_t%29+%5Crightarrow+h%28%5Cpartial+L%28%5Ctheta_t%29%29)（ h 代表一种优化器算法）  
3. ![\theta_{t+1} \rightarrow \theta_t - \eta h(\partial L(\theta_t))](https://www.zhihu.com/equation?tex=%5Ctheta_%7Bt%2B1%7D+%5Crightarrow+%5Ctheta_t+-+%5Ceta+h%28%5Cpartial+L%28%5Ctheta_t%29%29) （选一个学习率，把参数改一下）

h(⋅) 决定了如何将原始梯度 ∂L(θt​) 转化为最终用于更新参数的“方向”和“步长”。设计 h(⋅) 的目标是：

* 加速收敛：让模型更快地找到最优解。
* 避免陷入局部最优或鞍点：找到更好的全局解。
* 提高训练稳定性：防止参数更新过大导致模型发散。
* 处理稀疏梯度：对于含有大量零梯度的场景，能更有效地更新参数。

### 1. 基础的 h(\cdot)：SGD (随机梯度下降)

这是最简单也是最基础的设计。 ![h(\partial L(\theta_t)) = \partial L(\theta_t)](https://www.zhihu.com/equation?tex=h%28%5Cpartial+L%28%5Ctheta_t%29%29+%3D+%5Cpartial+L%28%5Ctheta_t%29) ，![h(\cdot)](https://www.zhihu.com/equation?tex=h%28%5Ccdot%29) 实际上是恒等函数。参数更新公式直接就是： ![\theta_{t+1} \rightarrow \theta_t - \eta \partial L(\theta_t)](https://www.zhihu.com/equation?tex=%5Ctheta_%7Bt%2B1%7D+%5Crightarrow+%5Ctheta_t+-+%5Ceta+%5Cpartial+L%28%5Ctheta_t%29)

缺陷：

* 震荡：如果损失函数的等高线是狭长的，SGD 会在梯度方向上反复震荡，收敛速度慢。

> 想象一下一个二维的损失函数，有两个参数，比如 w1​ 和 w2​。这个损失函数就像一个山谷，而等高线就是山谷中相同高度的点的连线。  
> 等高线是狭长的椭圆形的情况：  
> 在长轴方向（比如 w1​ 方向），损失函数的变化很小，坡度非常平缓。需要走很远才能看到损失值的显著变化。  
> 在短轴方向（比如 w2​ 方向），损失函数的变化很大，坡度非常陡峭。走一小步，损失值就会急剧变化。  
> 当使用基础的 SGD 时，每次更新都是沿着梯度的负方向。由于在陡峭的短轴方向上梯度很大，在平缓的长轴方向上梯度很小，SGD 的更新路径就会是这样的：  
> 在陡峭方向上快速下降，但很容易“冲过头”。因为梯度太大，一步跨得太远，导致它在谷底的两侧反复震荡。  
> 在平缓方向上进展缓慢。因为梯度太小，它只能一点一点地向最低点挪动。  
> 这种“之”字形或“锯齿形”的震荡路径，就是“狭长”等高线导致的问题。模型在陡峭方向上浪费了大量的更新次数来回震荡，而在平缓方向上却进展缓慢，导致收敛速度非常慢。

### **2. 引入动量 (Momentum)**

为了解决 SGD 的震荡问题，我们可以为 ![h(\cdot)](https://www.zhihu.com/equation?tex=h%28%5Ccdot%29) 引入一个“惯性”。 ![v_t = \beta v_{t-1} + \partial L(\theta_t)](https://www.zhihu.com/equation?tex=v_t+%3D+%5Cbeta+v_%7Bt-1%7D+%2B+%5Cpartial+L%28%5Ctheta_t%29) ![h(\partial L(\theta_t)) = v_t](https://www.zhihu.com/equation?tex=h%28%5Cpartial+L%28%5Ctheta_t%29%29+%3D+v_t) 其中，![v_t](https://www.zhihu.com/equation?tex=v_t) 是动量项，它累积了过去所有梯度的指数加权平均值。![\beta](https://www.zhihu.com/equation?tex=%5Cbeta) 是动量系数，通常设为 0.9。 原理：

* 在梯度方向一致时，![v_t](https://www.zhihu.com/equation?tex=v_t) 会逐渐增大，加速收敛。
* 在梯度方向反复变化（震荡）时，正负梯度会相互抵消，使得 ![v_t](https://www.zhihu.com/equation?tex=v_t) 减小，从而抑制震荡。

**动量 (Momentum) 的一个变体：Nesterov 动量**

* **标准动量**：先计算当前位置的梯度，然后加上历史动量的“惯性”来共同决定更新方向。
* **Nesterov 动量**：它有一个“向前看”的步骤。它首先按照历史动量的方向“预估”一下参数下一步会到达的位置，然后计算**那个未来位置**的梯度。最后用这个“未来梯度”来修正最终的更新方向。

**直观理解**：想象一下你从山坡上滚下一个球。

* **标准动量**：球在当前位置感受坡度，然后结合自身速度决定下一步怎么滚。
* **Nesterov 动量**：球先根据自身速度预判一下自己下一瞬间会滚到哪里，然后去感受那个“预判点”的坡度，再结合自身速度来修正方向。这使得它能更早地“察觉”到前方的坡度变化（比如上坡），从而提前减速，避免冲过头。

### **3. 引入自适应学习率**

不同的参数可能需要不同的学习率。例如，出现频率低的特征对应的参数需要更大的学习率。Adagrad 和 RMSprop 就是这种思想的代表。

**Adagrad：** ![g_t = \partial L(\theta_t)](https://www.zhihu.com/equation?tex=g_t+%3D+%5Cpartial+L%28%5Ctheta_t%29) ![G_t = G_{t-1} + g_t^2](https://www.zhihu.com/equation?tex=G_t+%3D+G_%7Bt-1%7D+%2B+g_t%5E2) （所有历史梯度的平方和） ![h(g_t) = \frac{g_t}{\sqrt{G_t + \epsilon}}](https://www.zhihu.com/equation?tex=h%28g_t%29+%3D+%5Cfrac%7Bg_t%7D%7B%5Csqrt%7BG_t+%2B+%5Cepsilon%7D%7D) 其中，![G_t](https://www.zhihu.com/equation?tex=G_t) 是一个对角矩阵，其对角线元素是所有历史梯度平方的累积和。

原理： 累积的梯度越大（即参数变化越频繁），学习率 ![\frac{\eta}{\sqrt{G_t+\epsilon}}](https://www.zhihu.com/equation?tex=%5Cfrac%7B%5Ceta%7D%7B%5Csqrt%7BG_t%2B%5Cepsilon%7D%7D) 就越小。这使得不频繁更新的参数获得更大的学习率，而频繁更新的参数学习率逐渐衰减。

**RMSprop：** 为了解决 Adagrad 学习率持续衰减导致后期训练困难的问题，RMSprop 引入了指数加权平均来代替简单的累积。 ![s_t = \beta s_{t-1} + (1-\beta)g_t^2](https://www.zhihu.com/equation?tex=s_t+%3D+%5Cbeta+s_%7Bt-1%7D+%2B+%281-%5Cbeta%29g_t%5E2) ![h(g_t) = \frac{g_t}{\sqrt{s_t + \epsilon}}](https://www.zhihu.com/equation?tex=h%28g_t%29+%3D+%5Cfrac%7Bg_t%7D%7B%5Csqrt%7Bs_t+%2B+%5Cepsilon%7D%7D)

原理： 只关心最近一段时间内的梯度平方，使得学习率不会无限衰减，更适合处理非凸优化问题。

### **4. 动量 + 自适应学习率 (Adam)**

Adam (Adaptive Moment Estimation) 结合了动量和自适应学习率的优点，是目前最常用的优化器。 Adam 的 ![h(\cdot)](https://www.zhihu.com/equation?tex=h%28%5Ccdot%29) 涉及两个动量项：

1. 一阶矩（梯度 g 的指数加权平均）：类似于动量。 ![m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t](https://www.zhihu.com/equation?tex=m_t+%3D+%5Cbeta_1+m_%7Bt-1%7D+%2B+%281-%5Cbeta_1%29+g_t)
2. 二阶矩（梯度 g 平方的指数加权平均）：类似于 RMSprop。 ![v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2](https://www.zhihu.com/equation?tex=v_t+%3D+%5Cbeta_2+v_%7Bt-1%7D+%2B+%281-%5Cbeta_2%29+g_t%5E2) 为了在训练初期修正偏差，Adam 对 ![m_t](https://www.zhihu.com/equation?tex=m_t) 和 ![v_t](https://www.zhihu.com/equation?tex=v_t) 进行了校正： ![\hat{m}_t = \frac{m_t}{1-\beta_1^t}](https://www.zhihu.com/equation?tex=%5Chat%7Bm%7D_t+%3D+%5Cfrac%7Bm_t%7D%7B1-%5Cbeta_1%5Et%7D) ![\hat{v}_t = \frac{v_t}{1-\beta_2^t}](https://www.zhihu.com/equation?tex=%5Chat%7Bv%7D_t+%3D+%5Cfrac%7Bv_t%7D%7B1-%5Cbeta_2%5Et%7D) 最终的 ![h(\cdot)](https://www.zhihu.com/equation?tex=h%28%5Ccdot%29) 为： ![h(g_t) = \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}](https://www.zhihu.com/equation?tex=h%28g_t%29+%3D+%5Cfrac%7B%5Chat%7Bm%7D_t%7D%7B%5Csqrt%7B%5Chat%7Bv%7D_t%7D+%2B+%5Cepsilon%7D)

> （随机变量的**矩**是描述其分布形态的量）

3. 原理： Adam 综合了动量和 RMSprop 的优点，为每个参数维护独立的动量和自适应学习率。

### **5. 从 Adam 到 AdamW**

**核心思想：权重衰减（Weight Decay）解耦**

* **L2 正则化与权重衰减**：为了防止过拟合，我们经常在损失函数中加入 L2 正则化项：![L_{total}(\theta) = L_{original}(\theta) + \frac{\lambda}{2} ||\theta||^2](https://www.zhihu.com/equation?tex=L_%7Btotal%7D%28%5Ctheta%29+%3D+L_%7Boriginal%7D%28%5Ctheta%29+%2B+%5Cfrac%7B%5Clambda%7D%7B2%7D+%7C%7C%5Ctheta%7C%7C%5E2)。在计算梯度时，这会产生一个额外的梯度项 ![λθ](https://www.zhihu.com/equation?tex=%CE%BB%CE%B8)。因此，参数更新变为：![\theta_{t+1} = \theta_t - \eta(\nabla L_{original} + \lambda\theta_t)](https://www.zhihu.com/equation?tex=%5Ctheta_%7Bt%2B1%7D+%3D+%5Ctheta_t+-+%5Ceta%28%5Cnabla+L_%7Boriginal%7D+%2B+%5Clambda%5Ctheta_t%29)。这个 ![\lambda\theta_t](https://www.zhihu.com/equation?tex=%5Clambda%5Ctheta_t) 项就是所谓的**权重衰减**，它让权重在每次更新时都“衰减”一点。
* **Adam 的原始实现**：在 Adam 的原始实现中，这个 ![λθ_t](https://www.zhihu.com/equation?tex=%CE%BB%CE%B8_t) 项被包含在梯度 ![\partial L(\theta_t)](https://www.zhihu.com/equation?tex=%5Cpartial+L%28%5Ctheta_t%29) 中，并一起参与了二阶矩 ![v_t](https://www.zhihu.com/equation?tex=v_t) 的计算。这意味着，权重越大，其对应的自适应学习率 ![\eta / (\sqrt{\hat{v}_t} + \epsilon)](https://www.zhihu.com/equation?tex=%5Ceta+%2F+%28%5Csqrt%7B%5Chat%7Bv%7D_t%7D+%2B+%5Cepsilon%29) 就越小。对于那些需要较大权重的参数，L2 正则化带来的惩罚反而因为自适应学习率的存在而被削弱了。这使得 L2 正则化在 Adam 中效果不佳。
* **AdamW 的修正**：AdamW (Adam with Decoupled Weight Decay) 修正了这一点。它将权重衰减的步骤与梯度更新的步骤**解耦**（分开）。

1. **梯度更新**：先只用原始梯度 ![\nabla L_{original}](https://www.zhihu.com/equation?tex=%5Cnabla+L_%7Boriginal%7D) 来计算 Adam 的更新量（包含动量和自适应学习率）。
2. **权重衰减**：然后，在应用这个更新量之后，再单独对权重进行衰减。

**形式化对比：**

+ **Adam:** ![\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} (\hat{m}_t + \lambda\theta_t)](https://www.zhihu.com/equation?tex=%5Ctheta_%7Bt%2B1%7D+%3D+%5Ctheta_t+-+%5Cfrac%7B%5Ceta%7D%7B%5Csqrt%7B%5Chat%7Bv%7D_t%7D+%2B+%5Cepsilon%7D+%28%5Chat%7Bm%7D_t+%2B+%5Clambda%5Ctheta_t%29)
+ **AdamW:** ![\theta_{t+1} = \theta_t - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\theta_t \right)](https://www.zhihu.com/equation?tex=%5Ctheta_%7Bt%2B1%7D+%3D+%5Ctheta_t+-+%5Ceta+%5Cleft%28+%5Cfrac%7B%5Chat%7Bm%7D_t%7D%7B%5Csqrt%7B%5Chat%7Bv%7D_t%7D+%2B+%5Cepsilon%7D+%2B+%5Clambda%5Ctheta_t+%5Cright%29)

简单来说，AdamW 让权重衰减变得更纯粹、更有效，不会受到梯度历史（二阶矩 ![v_t](https://www.zhihu.com/equation?tex=v_t)）的影响。这在训练大型模型（如 Transformers）时，被证明能够带来更好的泛化性能和更稳定的训练过程。

### 6. 几何视角看网络权重（Muon）

Muon 优化器的核心思想，是将其优化对象从独立的、扁平化的参数向量，转变为具有内在结构的**权重矩阵**本身。这与 Adam 等基于一阶矩和二阶矩进行逐元素调整的优化器形成了鲜明对比。Muon 认为，理想的权重更新应该是一种能够保持网络良好几何性质的变换，而不仅仅是数值上的加减。

在训练 Transformer 等模型时，研究人员通过检查发现，由 SGD-Momentum 或 Adam 计算出的更新矩阵通常具有非常高的条件数。这意味着这些矩阵接近低秩，更新过程被少数几个方向主导。

> “条件数”就是用来描述优化空间更像一个规则的“圆形碗”（条件数低），还是更像一个崎岖的“狭长峡谷”（条件数高）。  
> **Hessian 矩阵 (Hessian Matrix)**: 这个地形的“曲率”（弯曲程度）可以用一个叫做 Hessian 矩阵 (H) 的东西来描述。它告诉我们在不同方向上，这个地形是陡峭还是平缓。  
> **特征值 (Eigenvalues)**: Hessian 矩阵的特征值 (λ) 就对应了各个主要方向上的曲率大小。最大的特征值 (λ\_max) 代表了最陡峭方向的曲率，最小的特征值 (λ\_min) 代表了最平缓方向的曲率。  
> **条件数的定义**: 条件数 (Condition Number, 通常用 k 或 C 表示) 就是**最大特征值与最小特征值的比值**。  
> k = λ\_min / λ\_max​

**Muon 的核心思想：矩阵正交化**

为了实现这个“几何”目标，Muon 在优化过程中引入了**矩阵正交化**。这个概念可以理解为：

* 在每次更新权重矩阵时，Muon 都试图让它保持某种形式的“正交性”。
* 正交矩阵有一个重要的性质：它能保持向量的长度不变，只改变其方向。在深度学习中，这意味着权重更新不会过度放大或缩小特征空间，从而增强训练的稳定性。

Muon 通过一种叫做牛顿-舒尔茨迭代 (Newton-Schulz iteration) 的方法来近似实现这种正交化。这是一种高效的矩阵运算，它将 SGD 动量产生的原始梯度进行后处理，从而得到一个既有动量方向，又具备良好几何性质的更新方向。

**具体更新过程**

我们可以将一次权重矩阵 ![W](https://www.zhihu.com/equation?tex=W) 的更新看作两个阶段：

**计算“提议”更新**

* **Adam/AdamW**: 基于梯度 ![g_t](https://www.zhihu.com/equation?tex=g_t) 计算出一阶矩 ![m_t](https://www.zhihu.com/equation?tex=m_t) 和二阶矩 ![v_t](https://www.zhihu.com/equation?tex=v_t)，然后得到最终的更新方向和步长 ![\Delta W_t = \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}](https://www.zhihu.com/equation?tex=%5CDelta+W_t+%3D+%5Ceta+%5Cfrac%7B%5Chat%7Bm%7D_t%7D%7B%5Csqrt%7B%5Chat%7Bv%7D_t%7D+%2B+%5Cepsilon%7D)。
* **Muon**: 通常使用一个更简单的方式来提议更新，比如**带动量的 SGD**。它计算出动量项 ![m_t](https://www.zhihu.com/equation?tex=m_t)，得到一个临时的、未经过几何校正的更新 ![\Delta W_{prop} = \eta \cdot m_t](https://www.zhihu.com/equation?tex=%5CDelta+W_%7Bprop%7D+%3D+%5Ceta+%5Ccdot+m_t)。

**应用/校正更新**

* **Adam/AdamW**: 直接应用更新：![W_{t+1} = W_t - \Delta W_t](https://www.zhihu.com/equation?tex=W_%7Bt%2B1%7D+%3D+W_t+-+%5CDelta+W_t)。
* **Muon**: 这是关键区别。它**不直接减去** ![\Delta W_{prop}](https://www.zhihu.com/equation?tex=%5CDelta+W_%7Bprop%7D)。相反，它先进行一个临时的更新：![W_{temp} = W_t - \Delta W_{prop}](https://www.zhihu.com/equation?tex=W_%7Btemp%7D+%3D+W_t+-+%5CDelta+W_%7Bprop%7D)。然后，它对这个临时的 ![W_{temp}](https://www.zhihu.com/equation?tex=W_%7Btemp%7D) **执行牛顿-舒尔茨迭代**，将其“拉向”一个更接近正交矩阵的状态，得到 ![W_{t+1}](https://www.zhihu.com/equation?tex=W_%7Bt%2B1%7D)。

**Muon 为什么强大？**

Muon 的这种设计带来了几个显著的优势：

* **更强的训练稳定性**：通过控制权重矩阵的“几何”变化，Muon 能有效防止梯度爆炸或消失，使得训练过程更加平稳。
* **出色的泛化能力**：有理论研究表明，Muon 隐式地对权重矩阵的谱范数 (spectral norm) 进行了约束。这是一种正则化形式，可以防止模型过度自信，从而提高其在未见过数据上的表现。

> 谱范数：  
> 在神经网络中，每个线性层（比如一个全连接层）的权重矩阵 ![W](https://www.zhihu.com/equation?tex=W) 都扮演着一个**线性变换**的角色。当一个输入向量 ![x](https://www.zhihu.com/equation?tex=x) 经过这一层时，它会被变换成一个新的向量 ![y = Wx](https://www.zhihu.com/equation?tex=y+%3D+Wx)。这个过程可以被看作是**对输入向量的拉伸、旋转或压缩**。  
> **谱范数：最大拉伸倍数**  
> 一个向量经过矩阵变换后，它的长度（或“大小”）通常会发生变化。有些向量经过 ![W](https://www.zhihu.com/equation?tex=W) 变换后长度会变得很小，而有些则会变得很大。  
> **权重矩阵的谱范数 ![\|W\|_2](https://www.zhihu.com/equation?tex=%5C%7CW%5C%7C_2) 正是所有可能输入向量中，被这个矩阵拉伸**（或“放大”）**的最大倍数。**  
> 用数学语言说： ![\|W\|_2 = \max_{x \ne 0} \frac{\|Wx\|_2}{\|x\|_2}](https://www.zhihu.com/equation?tex=%5C%7CW%5C%7C_2+%3D+%5Cmax_%7Bx+%5Cne+0%7D+%5Cfrac%7B%5C%7CWx%5C%7C_2%7D%7B%5C%7Cx%5C%7C_2%7D)  
> 其中，![\|x\|_2](https://www.zhihu.com/equation?tex=%5C%7Cx%5C%7C_2) 表示向量 ![x](https://www.zhihu.com/equation?tex=x) 的欧几里得范数（也就是向量的长度）。这个公式就是在寻找一个向量 ![x](https://www.zhihu.com/equation?tex=x)，使得它被矩阵 ![W](https://www.zhihu.com/equation?tex=W) 变换后，**长度变化率达到最大**。这个最大的变化率就是谱范数。  
> **为什么谱范数很重要？**  
> 现在，我们把这个概念放到深度学习的背景下。一个深度神经网络由许多层组成，每一层都有一个权重矩阵。当数据通过网络时，它会经过一系列的矩阵乘法：  
> ![x_{out} = W_L W_{L-1} \dots W_1 x_{in}](https://www.zhihu.com/equation?tex=x_%7Bout%7D+%3D+W_L+W_%7BL-1%7D+%5Cdots+W_1+x_%7Bin%7D)  
> 如果每个权重矩阵的谱范数都大于 1，那么向量的长度在每层都会被放大。这个放大效应会像滚雪球一样积累，导致：  
> **梯度爆炸**：当反向传播时，梯度也会被这些权重矩阵的转置（其谱范数与原矩阵相同）连续相乘。如果每个层的谱范数都大于 1，梯度就会指数级增长，导致训练不稳定。  
> **模型过拟合**：如果模型中的权重矩阵被训练得谱范数非常大，这意味着它对输入中的微小扰动会产生巨大的反应。这使得模型对训练数据过于敏感，泛化能力差。  
> **Muon** 通过**正交化**来控制权重矩阵的谱范数。  
> 正交矩阵的谱范数恒等于 1。这意味着一个正交矩阵不会改变任何向量的长度。  
> Muon 的**牛顿-舒尔茨迭代**就是一种将矩阵**近似地**推向正交化的方法。  
> 通过这种方式，Muon 在优化过程中**隐式地约束了权重矩阵的谱范数**，使其不会变得过大。这带来了两个关键好处：  
> **稳定性**：由于每层的最大放大倍数被限制，梯度爆炸问题得到缓解，训练过程变得更加稳定。  
> **正则化**：这种对谱范数的约束相当于一种正则化，它可以防止模型过度放大输入中的噪声或无关信息，从而提高模型的泛化能力。

* **计算效率更高**：在处理大型 LLM 时，Muon 已经被证明能够比 AdamW 等传统优化器提供更高的计算效率，用更少的训练计算量（FLOPs）达到更好的性能。

**Muon 的局限性**

* **针对性强**：Muon 的主要设计是针对神经网络中的隐藏层权重矩阵。对于其他类型的参数，例如嵌入层、分类头或偏置项，它仍然需要配合 AdamW 等标准优化器来使用（相当于可能要调两套超参数）。
* **实现复杂**：由于涉及矩阵正交化等复杂的矩阵运算，Muon 的实现比 AdamW 要复杂得多，这可能会增加其应用和调试的学习曲线。
* **对小模型优势不明显**：Muon 的优势主要体现在**大规模模型**的训练上。对于小型模型或非LLM任务，AdamW 由于其简单和普适性，可能仍然是更好的选择。
