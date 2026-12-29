# [Diffusion 1] 去噪扩散模型 DDPM 半小时理论扫盲

2024-11-27 · [知乎原文](https://zhuanlan.zhihu.com/p/9140786426)

本文希望先跳过很多不熟悉的名词和定理，找出我认为适合初学者理解的部分，下一篇文章 [[Diffusion 2] 整流流 Rectified Flow 理论简介](https://zhuanlan.zhihu.com/p/9361591521)

有个完整理解后，再看 [ewrfcas：由浅入深了解Diffusion Model](https://zhuanlan.zhihu.com/p/525106459) 就不会觉得害怕

本文大量参考了网上文献和使用 [跃问](https://link.zhihu.com/?target=https%3A//yuewen.cn/) 辅助，如有纰漏求指正

主要参考的是苏神的 [生成扩散模型漫谈（一）：DDPM = 拆楼 + 建楼](https://link.zhihu.com/?target=https%3A//www.kexue.fm/archives/9119) 和 [生成扩散模型漫谈（二）：DDPM = 自回归式VAE](https://link.zhihu.com/?target=https%3A//www.kexue.fm/archives/9152)，[DDPM 论文](https://link.zhihu.com/?target=https%3A//proceedings.neurips.cc/paper_files/paper/2020/file/4c5bcfec8584af0d967f1ab10179ca4b-Paper.pdf)

假设读者记得一些概率论的基本知识，如果忘了可以移步 [Deja vu：一文带你看懂DDPM和DDIM（含原理简易推导，pytorch代码）](https://zhuanlan.zhihu.com/p/666552214) 看前置知识

> [核心价值](https://www.zhihu.com/question/471098472/answer/1991530744) 以能量模型为抓手，将得分匹配下沉到朗之万方程的动态轨迹，打通马尔可夫链底层逻辑，发力变分推断引爆点，形成去噪过程递归闭环，拉通前向-反向全链路，卡位生成模型赛道，造势图像生成风口，布局多模态蓝海，沉淀噪声调度护城河，赋能潜在空间表征，倒逼模型优化，输出高质量样本反馈，升华生成建模格局，重塑数据生成认知矩阵，击穿传统生成模型研究员心智，打出一套组合拳。

### 生成扩散模型介绍

从 2019 BigGAN 可以生成 ImageNet 某一类别的 128p 图片，2022-2023 的 DALLE-2/3 又是新的里程碑

![](https://pica.zhimg.com/v2-2c2aecf3386cd1755c24787e1b83b854_r.jpg)

用卷积神经网络做图像任务，模型性能随着模型参数 / 训练数据量增加，其实经常是边际收益递减的

我理解 transformer 流行的一个原因是在模型放大时能有不错的边际收益，而生成扩散模型则找到了一种可以在推理时使用非常大算力来提升效果的范式，这两者实现它们和卷积神经网络的差异化

### 分步扩散和生成

我们的目标是一个生成模型，它从随机噪声 z 变成数据样本 x

扩散过程就是把 x 反过来走 T 步变成 z，即把样本 x 逐步加噪，最终成为高斯噪声，即 ![x = x0 \rightarrow x1 \rightarrow x2 ... \rightarrow x_T = z](https://www.zhihu.com/equation?tex=x+%3D+x0+%5Crightarrow+x1+%5Crightarrow+x2+...+%5Crightarrow+x_T+%3D+z) (1)

如果我们能把中间扩散的每一步的逆过程 **生成** 建模出来，得到一个生成函数 ![\mu: x_{t-1} = \mu(x_t)](https://www.zhihu.com/equation?tex=%5Cmu%3A+x_%7Bt-1%7D+%3D+%5Cmu%28x_t%29) (2)

然后从随机噪声 z 开始，生成 T 步就得到了 x

> CV+DL 白话：训练的时候，随机采样数据 x 和步数 t，学 ![x_t](https://www.zhihu.com/equation?tex=x_t) 到 ![x_{t-1}](https://www.zhihu.com/equation?tex=x_%7Bt-1%7D)的变换模型，推理的时候，从一个随机高斯噪声递归调用 T 步学出来的模型得到生成结果

具体来说，DDPM 的扩散过程是

![\boldsymbol{x}_t = \alpha_t \boldsymbol{x}_{t-1} + \beta_t \boldsymbol{\varepsilon}_t, (\boldsymbol{\varepsilon}_t\sim\mathcal{N}(\boldsymbol{0}, \boldsymbol{I}),\alpha_t>0,\beta_t > 0, \alpha_t^2 + \beta_t^2=1)](https://www.zhihu.com/equation?tex=%5Cboldsymbol%7Bx%7D_t+%3D+%5Calpha_t+%5Cboldsymbol%7Bx%7D_%7Bt-1%7D+%2B+%5Cbeta_t+%5Cboldsymbol%7B%5Cvarepsilon%7D_t%2C+%28%5Cboldsymbol%7B%5Cvarepsilon%7D_t%5Csim%5Cmathcal%7BN%7D%28%5Cboldsymbol%7B0%7D%2C+%5Cboldsymbol%7BI%7D%29%2C%5Calpha_t%3E0%2C%5Cbeta_t+%3E+0%2C+%5Calpha_t%5E2+%2B+%5Cbeta_t%5E2%3D1%29) (3)

其一般形式来自 Variational Diffusion ModelsVariational Diffusion Models

可以看到第 t 步的结果是 t-1 的结果和一个高斯噪声的线性组合，特点是组合系数 ![\alpha, \beta](https://www.zhihu.com/equation?tex=%5Calpha%2C+%5Cbeta) 的平方和为 1，这是为了使得每一步 ![\boldsymbol{x}_t \sim \mathcal{N}(\boldsymbol{0},\boldsymbol{I})](https://www.zhihu.com/equation?tex=%5Cboldsymbol%7Bx%7D_t+%5Csim+%5Cmathcal%7BN%7D%28%5Cboldsymbol%7B0%7D%2C%5Cboldsymbol%7BI%7D%29)

之后推导中可以把系数看作是我们选的常数项

这里系数的约束可以使得，在经历了 t 步扩散过程后，相对初始的 x0，仍然有 ![\boldsymbol{x}_t = \bar\alpha_t \boldsymbol{x}_{0} + \bar\beta_t \boldsymbol{\varepsilon}_t](https://www.zhihu.com/equation?tex=%5Cboldsymbol%7Bx%7D_t+%3D+%5Cbar%5Calpha_t+%5Cboldsymbol%7Bx%7D_%7B0%7D+%2B+%5Cbar%5Cbeta_t+%5Cboldsymbol%7B%5Cvarepsilon%7D_t)(4)（约束条件同上），这里把 t 步的递归扩散过程全部展开，然后把 x0 的成分和噪声的成分拿出来，再计算叠加后的高斯噪声的均值方差即可（[推导过程](https://link.zhihu.com/?target=https%3A//yuewen.cn/share/172622425235750912%3Futm_source%3Dshare%26utm_content%3Dweb_linkcopy%26version%3D2)），结果是 ![\bar\alpha_t=\alpha_t\cdots\alpha_1,\bar\beta_t=\sqrt{1 - \bar\alpha_t^2}](https://www.zhihu.com/equation?tex=%5Cbar%5Calpha_t%3D%5Calpha_t%5Ccdots%5Calpha_1%2C%5Cbar%5Cbeta_t%3D%5Csqrt%7B1+-+%5Cbar%5Calpha_t%5E2%7D)

(4) 形式上也可以写成 ![p(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)=\mathcal{N}(\boldsymbol{x}_{t-1};\bar{\alpha}_{t-1} \boldsymbol{x}_0, \bar{\beta}_{t-1}^2 \boldsymbol{I})](https://www.zhihu.com/equation?tex=p%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_0%29%3D%5Cmathcal%7BN%7D%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%3B%5Cbar%7B%5Calpha%7D_%7Bt-1%7D+%5Cboldsymbol%7Bx%7D_0%2C+%5Cbar%7B%5Cbeta%7D_%7Bt-1%7D%5E2+%5Cboldsymbol%7BI%7D%29) （5），只是把均值方差写进了高斯分布参数

当我们有很多的数据对 ![(\boldsymbol{x}_{t-1},\boldsymbol{x}_t)](https://www.zhihu.com/equation?tex=%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%2C%5Cboldsymbol%7Bx%7D_t%29) 后，就可以用欧式距离 ![\begin{equation}\left\Vert\boldsymbol{x}_{t-1} - \boldsymbol{\mu}(\boldsymbol{x}_t)\right\Vert^2\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cleft%5CVert%5Cboldsymbol%7Bx%7D_%7Bt-1%7D+-+%5Cboldsymbol%7B%5Cmu%7D%28%5Cboldsymbol%7Bx%7D_t%29%5Cright%5CVert%5E2%5Cend%7Bequation%7D) 作为损失函数来学生成模型了

看生成过程，其实就是把 (3) 移项，可以得到 ![\boldsymbol{x}_{t-1} = \frac{1}{\alpha_t}\left(\boldsymbol{x}_t  - \beta_t \boldsymbol{\varepsilon}_t\right)](https://www.zhihu.com/equation?tex=%5Cboldsymbol%7Bx%7D_%7Bt-1%7D+%3D+%5Cfrac%7B1%7D%7B%5Calpha_t%7D%5Cleft%28%5Cboldsymbol%7Bx%7D_t++-+%5Cbeta_t+%5Cboldsymbol%7B%5Cvarepsilon%7D_t%5Cright%29) (6)

把它写成生成函数定义的形式， 是![\begin{equation}\boldsymbol{\mu}(\boldsymbol{x}_t) = \frac{1}{\alpha_t}\left(\boldsymbol{x}_t   - \beta_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{x}_t, t)\right)\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cboldsymbol%7B%5Cmu%7D%28%5Cboldsymbol%7Bx%7D_t%29+%3D+%5Cfrac%7B1%7D%7B%5Calpha_t%7D%5Cleft%28%5Cboldsymbol%7Bx%7D_t+++-+%5Cbeta_t+%5Cboldsymbol%7B%5Cepsilon%7D_%7B%5Cboldsymbol%7B%5Ctheta%7D%7D%28%5Cboldsymbol%7Bx%7D_t%2C+t%29%5Cright%29%5Cend%7Bequation%7D) (7)

这里可以看到可训练参数 ![\theta](https://www.zhihu.com/equation?tex=%5Ctheta) 是噪声项的下标，表示我们实际上是在预测第 t 步添加到数据样本中的噪声（实现上就是一个输入 xt 和 t 的神经网络）

代入损失函数有

![\begin{equation}\left\Vert\boldsymbol{x}_{t-1} - \boldsymbol{\mu}(\boldsymbol{x}_t)\right\Vert^2 = \frac{\beta_t^2}{\alpha_t^2}\left\Vert \boldsymbol{\varepsilon}_t - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{x}_t, t)\right\Vert^2=\frac{\beta_t^2}{\alpha_t^2}\left\Vert \boldsymbol{\varepsilon}_t - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\alpha_t\left(\bar{\alpha}_{t-1}\boldsymbol{x}_0 + \bar{\beta}_{t-1}\bar{\boldsymbol{\varepsilon}}_{t-1}\right) + \beta_t \boldsymbol{\varepsilon}_t, t)\right\Vert^2\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cleft%5CVert%5Cboldsymbol%7Bx%7D_%7Bt-1%7D+-+%5Cboldsymbol%7B%5Cmu%7D%28%5Cboldsymbol%7Bx%7D_t%29%5Cright%5CVert%5E2+%3D+%5Cfrac%7B%5Cbeta_t%5E2%7D%7B%5Calpha_t%5E2%7D%5Cleft%5CVert+%5Cboldsymbol%7B%5Cvarepsilon%7D_t+-+%5Cboldsymbol%7B%5Cepsilon%7D_%7B%5Cboldsymbol%7B%5Ctheta%7D%7D%28%5Cboldsymbol%7Bx%7D_t%2C+t%29%5Cright%5CVert%5E2%3D%5Cfrac%7B%5Cbeta_t%5E2%7D%7B%5Calpha_t%5E2%7D%5Cleft%5CVert+%5Cboldsymbol%7B%5Cvarepsilon%7D_t+-+%5Cboldsymbol%7B%5Cepsilon%7D_%7B%5Cboldsymbol%7B%5Ctheta%7D%7D%28%5Calpha_t%5Cleft%28%5Cbar%7B%5Calpha%7D_%7Bt-1%7D%5Cboldsymbol%7Bx%7D_0+%2B+%5Cbar%7B%5Cbeta%7D_%7Bt-1%7D%5Cbar%7B%5Cboldsymbol%7B%5Cvarepsilon%7D%7D_%7Bt-1%7D%5Cright%29+%2B+%5Cbeta_t+%5Cboldsymbol%7B%5Cvarepsilon%7D_t%2C+t%29%5Cright%5CVert%5E2%5Cend%7Bequation%7D)(8)

推导中把 xt 变成了 x0 的加噪形式 (4)

忽略权重项，把 ![\alpha_t ](https://www.zhihu.com/equation?tex=%5Calpha_t+) 放进去，得到 ![\begin{equation}\left\Vert \boldsymbol{\varepsilon}_t - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\bar{\alpha}_t\boldsymbol{x}_0 + \color{red}{\alpha_t\bar{\beta}_{t-1}\bar{\boldsymbol{\varepsilon}}_{t-1} + \beta_t \boldsymbol{\varepsilon}_t}, t)\right\Vert^2\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cleft%5CVert+%5Cboldsymbol%7B%5Cvarepsilon%7D_t+-+%5Cboldsymbol%7B%5Cepsilon%7D_%7B%5Cboldsymbol%7B%5Ctheta%7D%7D%28%5Cbar%7B%5Calpha%7D_t%5Cboldsymbol%7Bx%7D_0+%2B+%5Ccolor%7Bred%7D%7B%5Calpha_t%5Cbar%7B%5Cbeta%7D_%7Bt-1%7D%5Cbar%7B%5Cboldsymbol%7B%5Cvarepsilon%7D%7D_%7Bt-1%7D+%2B+%5Cbeta_t+%5Cboldsymbol%7B%5Cvarepsilon%7D_t%7D%2C+t%29%5Cright%5CVert%5E2%5Cend%7Bequation%7D) (9)

> 小结：到这里我们已经了解很多了，我们知道了一个单步的具体优化过程，其中只有一个关键步骤是高斯噪声叠加过程的理解  
> 接下来这个小节是为了把两个 ![\epsilon](https://www.zhihu.com/equation?tex=%5Cepsilon) 通过一些技巧变成一个，使得我们采样时方差变小，优化更简单

### **损失函数优化（可以跳过）**

以上红色的这一项，可以看成一个随机变量 ![\bar{\beta}_t\boldsymbol{\varepsilon}|\boldsymbol{\varepsilon}\sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})](https://www.zhihu.com/equation?tex=%5Cbar%7B%5Cbeta%7D_t%5Cboldsymbol%7B%5Cvarepsilon%7D%7C%5Cboldsymbol%7B%5Cvarepsilon%7D%5Csim+%5Cmathcal%7BN%7D%28%5Cboldsymbol%7B0%7D%2C+%5Cboldsymbol%7BI%7D%29) （从 0 开始一直叠加高斯噪声，和 (4) 同理）

类似的 ![\beta_t \bar{\boldsymbol{\varepsilon}}_{t-1} - \alpha_t\bar{\beta}_{t-1} \boldsymbol{\varepsilon}_t](https://www.zhihu.com/equation?tex=%5Cbeta_t+%5Cbar%7B%5Cboldsymbol%7B%5Cvarepsilon%7D%7D_%7Bt-1%7D+-+%5Calpha_t%5Cbar%7B%5Cbeta%7D_%7Bt-1%7D+%5Cboldsymbol%7B%5Cvarepsilon%7D_t) 可以看成 ![\bar{\beta}_t\boldsymbol{\omega}|\boldsymbol{\omega}\sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})](https://www.zhihu.com/equation?tex=%5Cbar%7B%5Cbeta%7D_t%5Cboldsymbol%7B%5Comega%7D%7C%5Cboldsymbol%7B%5Comega%7D%5Csim+%5Cmathcal%7BN%7D%28%5Cboldsymbol%7B0%7D%2C+%5Cboldsymbol%7BI%7D%29) ，我们可以通过协方差（内积的期望）为 0 验证这两个随机变量相互独立

接下来将 ![\boldsymbol{\varepsilon}_t](https://www.zhihu.com/equation?tex=%5Cboldsymbol%7B%5Cvarepsilon%7D_t) 用它们表示为 ![\begin{equation}\boldsymbol{\varepsilon}_t = \frac{\beta_t \boldsymbol{\varepsilon} - \alpha_t\bar{\beta}_{t-1} \boldsymbol{\omega}}{\bar{\beta}_t}\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cboldsymbol%7B%5Cvarepsilon%7D_t+%3D+%5Cfrac%7B%5Cbeta_t+%5Cboldsymbol%7B%5Cvarepsilon%7D+-+%5Calpha_t%5Cbar%7B%5Cbeta%7D_%7Bt-1%7D+%5Cboldsymbol%7B%5Comega%7D%7D%7B%5Cbar%7B%5Cbeta%7D_t%7D%5Cend%7Bequation%7D) (10)，可以代入损失函数 (9)，将式子展开计算期望，得到损失函数 ![\begin{equation}\frac{\beta_t^2}{\bar{\beta}_t^2}\mathbb{E}_{\boldsymbol{\varepsilon}\sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})}\left[\left\Vert\boldsymbol{\varepsilon} - \frac{\bar{\beta}_t}{\beta_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\bar{\alpha}_t\boldsymbol{x}_0 + \bar{\beta}_t\boldsymbol{\varepsilon}, t)\right\Vert^2\right]+\text{常数}\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cfrac%7B%5Cbeta_t%5E2%7D%7B%5Cbar%7B%5Cbeta%7D_t%5E2%7D%5Cmathbb%7BE%7D_%7B%5Cboldsymbol%7B%5Cvarepsilon%7D%5Csim+%5Cmathcal%7BN%7D%28%5Cboldsymbol%7B0%7D%2C+%5Cboldsymbol%7BI%7D%29%7D%5Cleft%5B%5Cleft%5CVert%5Cboldsymbol%7B%5Cvarepsilon%7D+-+%5Cfrac%7B%5Cbar%7B%5Cbeta%7D_t%7D%7B%5Cbeta_t%7D%5Cboldsymbol%7B%5Cepsilon%7D_%7B%5Cboldsymbol%7B%5Ctheta%7D%7D%28%5Cbar%7B%5Calpha%7D_t%5Cboldsymbol%7Bx%7D_0+%2B+%5Cbar%7B%5Cbeta%7D_t%5Cboldsymbol%7B%5Cvarepsilon%7D%2C+t%29%5Cright%5CVert%5E2%5Cright%5D%2B%5Ctext%7B%E5%B8%B8%E6%95%B0%7D%5Cend%7Bequation%7D) (11)，忽略常数和权重就是 DDPM 最终损失函数

### 参数选取

有了生成函数 ![\mu](https://www.zhihu.com/equation?tex=%5Cmu) ，在生成过程中引入一些额外噪声 z，就有 ![\begin{equation}\boldsymbol{x}_{t-1} = \frac{1}{\alpha_t}\left(\boldsymbol{x}_t - \beta_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{x}_t, t)\right) + \sigma_t \boldsymbol{z},\quad \boldsymbol{z}\sim\mathcal{N}(\boldsymbol{0}, \boldsymbol{I})\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cboldsymbol%7Bx%7D_%7Bt-1%7D+%3D+%5Cfrac%7B1%7D%7B%5Calpha_t%7D%5Cleft%28%5Cboldsymbol%7Bx%7D_t+-+%5Cbeta_t+%5Cboldsymbol%7B%5Cepsilon%7D_%7B%5Cboldsymbol%7B%5Ctheta%7D%7D%28%5Cboldsymbol%7Bx%7D_t%2C+t%29%5Cright%29+%2B+%5Csigma_t+%5Cboldsymbol%7Bz%7D%2C%5Cquad+%5Cboldsymbol%7Bz%7D%5Csim%5Cmathcal%7BN%7D%28%5Cboldsymbol%7B0%7D%2C+%5Cboldsymbol%7BI%7D%29%5Cend%7Bequation%7D)（12）

在实践中，DDPM 设置生成步数 T=1000，后续有很多工作讨论加速和优化

对于 ![\alpha](https://www.zhihu.com/equation?tex=%5Calpha) ，选择是 ![\begin{equation}\alpha_t = \sqrt{1 - \frac{0.02t}{T}}\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Calpha_t+%3D+%5Csqrt%7B1+-+%5Cfrac%7B0.02t%7D%7BT%7D%7D%5Cend%7Bequation%7D) (13)，是一个从 1 到 0 单调递减的数列

这种选择一方面会使 ![\bar{\alpha}_T\approx 0](https://www.zhihu.com/equation?tex=%5Cbar%7B%5Calpha%7D_T%5Capprox+0) (14)，可以简单估算，使得扩散了 T 步之后，得到的 xT 和原本的 x 基本没关系

另一方面据苏神解释，在图像上用欧式距离时，当两张图片非常接近时才好度量，所以不管是选取大的 T，还是单调递减的 ![\alpha](https://www.zhihu.com/equation?tex=%5Calpha)，都是希望在靠近图片一侧的扩散过程的每一步都走的不太远，而在靠近噪声一侧走得远一点也无妨

我感觉就算选取了更好的度量，我们仍然会希望把更多的推理开销花在靠近图片的一侧而不是最初叠加噪声的过程

> 小结：以上其实就是完整推导，后面是从 VAE 的角度再解释一遍，大部分推导技巧是一致的

### VAE 角度理解

稍微介绍几句 VAE，做过一段神经网络的朋友应该都知道编解码结构，z = g(x), x' = f(z)

用一张图 x 和 f(g(x)) 计算欧式距离就可以训练这样一对网络

如果我们抛弃掉 g，随便采样一个 z，解码 f(z) 出来会发现基本上是噪声

这是因为 z 的先验分布 q(z) 没有建模，f 对随机的 z 是不鲁棒的

VAE 会将条件分布 p(z|x)（编码）和 q(x|z)（解码）以及 q(z) 建模为高斯分布

但是这种一步到位的做法并不能提供足够强的表达能力

我们可以把编码过程 ![x = x0 \rightarrow x1 \rightarrow x2 ... \rightarrow x_T = z](https://www.zhihu.com/equation?tex=x+%3D+x0+%5Crightarrow+x1+%5Crightarrow+x2+...+%5Crightarrow+x_T+%3D+z) （1）的每一步 ![p(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})](https://www.zhihu.com/equation?tex=p%28%5Cboldsymbol%7Bx%7D_t%7C%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%29) 建模为高斯分布，通过多步近似来提供更强的拟合能力，解码过程同理

相应的联合分布就是 ![\begin{equation}\begin{aligned}&p(\boldsymbol{x}_0, \boldsymbol{x}_1, \boldsymbol{x}_2, \cdots, \boldsymbol{x}_T) = p(\boldsymbol{x}_T|\boldsymbol{x}_{T-1})\cdots p(\boldsymbol{x}_2|\boldsymbol{x}_1) p(\boldsymbol{x}_1|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0) \\  &q(\boldsymbol{x}_0, \boldsymbol{x}_1, \boldsymbol{x}_2, \cdots, \boldsymbol{x}_T) = q(\boldsymbol{x}_0|\boldsymbol{x}_1)\cdots q(\boldsymbol{x}_{T-2}|\boldsymbol{x}_{T-1}) q(\boldsymbol{x}_{T-1}|\boldsymbol{x}_T) q(\boldsymbol{x}_T)  \end{aligned}\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cbegin%7Baligned%7D%26p%28%5Cboldsymbol%7Bx%7D_0%2C+%5Cboldsymbol%7Bx%7D_1%2C+%5Cboldsymbol%7Bx%7D_2%2C+%5Ccdots%2C+%5Cboldsymbol%7Bx%7D_T%29+%3D+p%28%5Cboldsymbol%7Bx%7D_T%7C%5Cboldsymbol%7Bx%7D_%7BT-1%7D%29%5Ccdots+p%28%5Cboldsymbol%7Bx%7D_2%7C%5Cboldsymbol%7Bx%7D_1%29+p%28%5Cboldsymbol%7Bx%7D_1%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29+%5C%5C++%26q%28%5Cboldsymbol%7Bx%7D_0%2C+%5Cboldsymbol%7Bx%7D_1%2C+%5Cboldsymbol%7Bx%7D_2%2C+%5Ccdots%2C+%5Cboldsymbol%7Bx%7D_T%29+%3D+q%28%5Cboldsymbol%7Bx%7D_0%7C%5Cboldsymbol%7Bx%7D_1%29%5Ccdots+q%28%5Cboldsymbol%7Bx%7D_%7BT-2%7D%7C%5Cboldsymbol%7Bx%7D_%7BT-1%7D%29+q%28%5Cboldsymbol%7Bx%7D_%7BT-1%7D%7C%5Cboldsymbol%7Bx%7D_T%29+q%28%5Cboldsymbol%7Bx%7D_T%29++%5Cend%7Baligned%7D%5Cend%7Bequation%7D) (15)

这里就是简单连乘，其中特别的项 ![\tilde{p}(\boldsymbol{x}_0)](https://www.zhihu.com/equation?tex=%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29) 是数据分布， ![q(\boldsymbol{x}_T)](https://www.zhihu.com/equation?tex=q%28%5Cboldsymbol%7Bx%7D_T%29) 是编码的先验分布

做生成模型的目标是希望生成模型的联合分布 q 尽可能接近真实数据的联合分布 p，可以通过最小化 KL 散度实现

![\begin{equation}KL(p\Vert q) = \int p(\boldsymbol{x}_T|\boldsymbol{x}_{T-1})\cdots  p(\boldsymbol{x}_1|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0) \log \frac{\color{red}{p(\boldsymbol{x}_T|\boldsymbol{x}_{T-1})\cdots p(\boldsymbol{x}_1|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0)}}{q(\boldsymbol{x}_0|\boldsymbol{x}_1)\cdots q(\boldsymbol{x}_{T-1}|\boldsymbol{x}_T) q(\boldsymbol{x}_T)} d\boldsymbol{x}_0 d\boldsymbol{x}_1\cdots d\boldsymbol{x}_T\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7DKL%28p%5CVert+q%29+%3D+%5Cint+p%28%5Cboldsymbol%7Bx%7D_T%7C%5Cboldsymbol%7Bx%7D_%7BT-1%7D%29%5Ccdots++p%28%5Cboldsymbol%7Bx%7D_1%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29+%5Clog+%5Cfrac%7B%5Ccolor%7Bred%7D%7Bp%28%5Cboldsymbol%7Bx%7D_T%7C%5Cboldsymbol%7Bx%7D_%7BT-1%7D%29%5Ccdots+p%28%5Cboldsymbol%7Bx%7D_1%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29%7D%7D%7Bq%28%5Cboldsymbol%7Bx%7D_0%7C%5Cboldsymbol%7Bx%7D_1%29%5Ccdots+q%28%5Cboldsymbol%7Bx%7D_%7BT-1%7D%7C%5Cboldsymbol%7Bx%7D_T%29+q%28%5Cboldsymbol%7Bx%7D_T%29%7D+d%5Cboldsymbol%7Bx%7D_0+d%5Cboldsymbol%7Bx%7D_1%5Ccdots+d%5Cboldsymbol%7Bx%7D_T%5Cend%7Bequation%7D) (16)

### 联系到 DDPM

在 DDPM 中，模型每一步的编码过程 p (3)，是不含可训练参数的，所以标红的 p 是常数项

所以 (16) 就是 ![-\int p(\boldsymbol{x}_T|\boldsymbol{x}_{T-1})\cdots  p(\boldsymbol{x}_1|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0) \left[\color{red}{\log q(\boldsymbol{x}_T)} + \sum_{t=1}^T\log q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)\right]  d\boldsymbol{x}_0 d\boldsymbol{x}_1\cdots d\boldsymbol{x}_T](https://www.zhihu.com/equation?tex=-%5Cint+p%28%5Cboldsymbol%7Bx%7D_T%7C%5Cboldsymbol%7Bx%7D_%7BT-1%7D%29%5Ccdots++p%28%5Cboldsymbol%7Bx%7D_1%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29+%5Cleft%5B%5Ccolor%7Bred%7D%7B%5Clog+q%28%5Cboldsymbol%7Bx%7D_T%29%7D+%2B+%5Csum_%7Bt%3D1%7D%5ET%5Clog+q%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_t%29%5Cright%5D++d%5Cboldsymbol%7Bx%7D_0+d%5Cboldsymbol%7Bx%7D_1%5Ccdots+d%5Cboldsymbol%7Bx%7D_T)（17）

对比一下就是把 log 下面的分母变出前面负号，然后写成求和形式

这里的先验分布 ![q(\boldsymbol{x}_T)](https://www.zhihu.com/equation?tex=q%28%5Cboldsymbol%7Bx%7D_T%29)一般取标准高斯分布， [所以取 log 是常数项](https://link.zhihu.com/?target=https%3A//yuewen.cn/share/172954215938994176%3Futm_source%3Dshare%26utm_content%3Dweb_linkcopy%26version%3D2)

看求和中的第 t 步

![\begin{equation}\begin{aligned}&\,-\int p(\boldsymbol{x}_T|\boldsymbol{x}_{T-1})\cdots  p(\boldsymbol{x}_1|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0) \log q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) d\boldsymbol{x}_0 d\boldsymbol{x}_1\cdots d\boldsymbol{x}_T\\  =&\,-\int p(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})\cdots  p(\boldsymbol{x}_1|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0) \log q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) d\boldsymbol{x}_0 d\boldsymbol{x}_1\cdots d\boldsymbol{x}_t （去掉 _t 后面的部分)\\  =&\,-\int p(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})p(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0) \tilde{p}(\boldsymbol{x}_0) \log q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) d\boldsymbol{x}_0 d\boldsymbol{x}_{t-1}d\boldsymbol{x}_t (把_1到_{t-2}的部分缩起来) \end{aligned}\end{equation}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bequation%7D%5Cbegin%7Baligned%7D%26%5C%2C-%5Cint+p%28%5Cboldsymbol%7Bx%7D_T%7C%5Cboldsymbol%7Bx%7D_%7BT-1%7D%29%5Ccdots++p%28%5Cboldsymbol%7Bx%7D_1%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29+%5Clog+q%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_t%29+d%5Cboldsymbol%7Bx%7D_0+d%5Cboldsymbol%7Bx%7D_1%5Ccdots+d%5Cboldsymbol%7Bx%7D_T%5C%5C++%3D%26%5C%2C-%5Cint+p%28%5Cboldsymbol%7Bx%7D_t%7C%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%29%5Ccdots++p%28%5Cboldsymbol%7Bx%7D_1%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29+%5Clog+q%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_t%29+d%5Cboldsymbol%7Bx%7D_0+d%5Cboldsymbol%7Bx%7D_1%5Ccdots+d%5Cboldsymbol%7Bx%7D_t+%EF%BC%88%E5%8E%BB%E6%8E%89+_t+%E5%90%8E%E9%9D%A2%E7%9A%84%E9%83%A8%E5%88%86%29%5C%5C++%3D%26%5C%2C-%5Cint+p%28%5Cboldsymbol%7Bx%7D_t%7C%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%29p%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_0%29+%5Ctilde%7Bp%7D%28%5Cboldsymbol%7Bx%7D_0%29+%5Clog+q%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_t%29+d%5Cboldsymbol%7Bx%7D_0+d%5Cboldsymbol%7Bx%7D_%7Bt-1%7Dd%5Cboldsymbol%7Bx%7D_t+%28%E6%8A%8A_1%E5%88%B0_%7Bt-2%7D%E7%9A%84%E9%83%A8%E5%88%86%E7%BC%A9%E8%B5%B7%E6%9D%A5%29+%5Cend%7Baligned%7D%5Cend%7Bequation%7D) (18)

因为 ![q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) ](https://www.zhihu.com/equation?tex=q%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_t%29+) 不依赖于其它步，t+1 之后的分布可以积分为 1（意思是它们对这一步没有影响），而 ![p(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)=\mathcal{N}(\boldsymbol{x}_{t-1};\bar{\alpha}_{t-1} \boldsymbol{x}_0, \bar{\beta}_{t-1}^2 \boldsymbol{I})](https://www.zhihu.com/equation?tex=p%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_0%29%3D%5Cmathcal%7BN%7D%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%3B%5Cbar%7B%5Calpha%7D_%7Bt-1%7D+%5Cboldsymbol%7Bx%7D_0%2C+%5Cbar%7B%5Cbeta%7D_%7Bt-1%7D%5E2+%5Cboldsymbol%7BI%7D%29) 是之前 (5) 提供过的结果

根据高斯分布性质 ![-\log q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) = \frac{1}{2\sigma_t^2} \|\boldsymbol{x}_{t-1} - \mu(\boldsymbol{x}_t)\|^2 + \text{常数}](https://www.zhihu.com/equation?tex=-%5Clog+q%28%5Cboldsymbol%7Bx%7D_%7Bt-1%7D%7C%5Cboldsymbol%7Bx%7D_t%29+%3D+%5Cfrac%7B1%7D%7B2%5Csigma_t%5E2%7D+%5C%7C%5Cboldsymbol%7Bx%7D_%7Bt-1%7D+-+%5Cmu%28%5Cboldsymbol%7Bx%7D_t%29%5C%7C%5E2+%2B+%5Ctext%7B%E5%B8%B8%E6%95%B0%7D) （19)

其实就是 (8) 多了权重和常数项，往后推的结果和 (11) 也只是有权重系数区别

这个系列为了督促自己补齐相关知识，希望能持续写一段时间

感谢点赞 + 收藏
