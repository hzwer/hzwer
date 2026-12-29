# OpenClaw小龙虾如何系统性节省Token，有没有可落地的方案？

2026-03-09 · [知乎原文](https://www.zhihu.com/answer/2014141275079738495)

我一天烧几百m的claude opus token，账单都不敢看了，今天到处看省钱攻略

当然最省钱的是换便宜模型，但是模型选差了就不出活了

看一些攻略说简化 memory 或者 agent 设定，对于新手意义有限

得经常主动和 openclaw 强调节约，让它自己想好办法。我让我养的🦞从 memory 中总结一些经验

1. 大文件不要整个读，采样关键段就行

2. 上下文窗口不要太大 100k 通常足够用

3. heartbeat 选个便宜的或者免费模型（如 step 3.5 flash）

4. 前台不要跑重任务，主要要及时响应用户，具体任务目标交给便宜的 subagent

5. 批量起 subagent 时，回复带 ANNOUNCE\_SKIP，不要猛灌 token 回主 agent，采用检查 log 的方式交互结果

6. exec 命令用管道收敛输出。 grep -c 代替 grep | wc -l，tail -5 代替整个 log，du -sh 代替 ls -la。每个 exec 的 stdout 都是 token，管道越紧凑越好。

7. tool call 结果里的报错堆栈是 token 大户。 一个 Python traceback 轻松 2k+ token。exec 里加 2>/dev/null 或 2>&1 | tail -3 过滤掉不需要的 stderr。

8. 多个无依赖的 tool call 合并成一次。 同时调 3 个 exec 比串行调 3 次省一轮 assistant→user 的来回，少重复一次 system prompt 解析。

9. 别反复读同一个文件，记住哪些文件已经在上下文里。

10. compaction 后别急着补上下文。 compaction 刚做完最忌讳「为了安全再 read 一遍所有文件」——那就白压缩了。只读当前任务需要的。

11. 时常想想怎么节约 token

今天看账单只花了前天 1/5
