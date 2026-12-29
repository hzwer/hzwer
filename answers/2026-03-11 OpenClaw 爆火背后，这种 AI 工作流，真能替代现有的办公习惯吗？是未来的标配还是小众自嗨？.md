# OpenClaw 爆火背后，这种 AI 工作流，真能替代现有的办公习惯吗？是未来的标配还是小众自嗨？

2026-03-11 · [知乎原文](https://www.zhihu.com/answer/2015107309869757281)

## 《hzwer 的 OpenClaw 实战完全指南：让小龙虾 24 小时值班干活》

深度使用了两周，来总结一些工作流和坑点。因为每个人遇到的问题可能不同，我也只是在我的一些任务上跑通流程，仅供参考，欢迎拍砖。

注意：本文代码块内容不是给人读的，基本是要发给小龙虾读

> **核心定位**：OpenClaw 是 AI 的 OS Shell，通过飞书/TG 实现 24 小时自主调度与巡检。  
> **架构策略**：  
> **a. 指挥官模式**：主 Agent（推荐 Claude Sonnet）坐镇中枢负责调度，严禁执行长任务以免卡死；具体脏活交给 Subagent 并发处理。  
> **b. 成本分层**：用国产模型高频 Heartbeat 监控与简单子任务，节省上下文带来的高额开销。  
> **c. 异步哲学**：前台只看进展，后台静默执行；利用 `HEARTBEAT.md` 维持任务连续性。  
> **避坑指南**：  
> **a. Git 隔离**：并发时严禁 `git add .`，必须指定目录，防止代码污染。  
> **b. Token 极致优化**：利用管道符（grep/tail）收敛输出，减少 Traceback 堆栈灌入。  
> **c. 质量审计**：不迷信 AI 产出的数字，必须建立独立的自动化审计链路，警惕“自我验证”的陷阱。

## 一、我理解的 OpenClaw：AI 的 OS Shell

OpenClaw 是 AI 的 OS Shell。它将 IM（飞书/TG）作为终端，让 AI 成为具备长驻运行、自主调度、定时巡检、环境操作能力的”值班员”。

**和直接用 codex/claude code 有什么区别？**

1. 前端交互比较友好，用飞书可以方便指挥和让它汇报
2. 可以方便地调一群 codex/subagent，时不时问一下进度

## 二、安装与初始配置

**快捷安装：**

```
npm install -g openclaw && openclaw init
```

然后去配置好飞书和 git 项目权限。

**实战经验：** 用 Codex 或 Cursor 来安装和配置 OpenClaw 比纯手动更省心。当 Openclaw 挂掉的时候，去终端运行 `openclaw gateway restart` 重启，如果还是不行，在 `~/.openclaw` 找旧配置文件覆盖现有配置。

### Openclaw 配置文件结构

```
~/.openclaw/
├── openclaw.json        # 全局配置（模型、channel、插件）
├── workspace/
│   ├── AGENTS.md        # Agent 行为规则（相当于 system prompt 补充）
│   ├── SOUL.md          # Agent 人格设定
│   ├── USER.md          # 用户信息（让 agent 了解你）
│   ├── TOOLS.md         # 环境特定的配置笔记
│   ├── MEMORY.md        # Agent 的长期记忆
│   ├── HEARTBEAT.md     # Heartbeat 时的检查清单
│   └── memory/
│       └── YYYY-MM-DD.md # 每日记录
```

## 三、核心概念

### Session（会话）

每次对话是一个 session，agent 在 session 内有完整上下文。Session 重启后上下文清空，靠文件系统（MEMORY.md 等）维持连续性。

### Heartbeat（心跳）

定时触发的检查机制。Agent 收到 heartbeat 后执行 HEARTBEAT.md 中定义的检查任务。可以用来：

* 监控后台任务进度
* 检查 subagent 是否卡住

### Subagent（子代理）

通过 `sessions_spawn` 启动的独立 session。用于：

* 并发执行耗时任务
* 隔离风险操作
* 扩展并发能力

### Skill（技能）

可插拔的能力模块，每个 skill 有自己的 SKILL.md 说明文件。Agent 根据任务自动选择合适的 skill。

目前我只装了 self-improvement：

* 自动 learning 结果（仅供参考）

```
1. 响应优先与异步直觉
不要试图让用户等待结果，要让用户等待“进展”。任何超过 5 秒的重型任务，默认进入后台观测态，主进程必须立即释放，保持心跳。这种“即时反馈、异步交付”的策略，是系统不僵死的唯一保证。
2. 尊重直觉，路径最短
当用户给出诊断方向时，这就是全局最高优先级的先验信息。不要用所谓的“标准排查流程”去对抗用户的直觉。如果用户说 A 错了，就从 A 查起，哪怕最后证明 A 是对的，这种信任成本的投入也远低于“南辕北辙”带来的挫败感。
3. 边界意识与透明上报
自动化不是“擅作主张”。当基础设施（如 Quota、凭证、网络）出现非预期的硬阻碍时，立即熔断并汇报，严禁进入“自我魔改”的死循环。内部操作追求可逆性，完成即通报，让执行过程对用户保持半透明。
4. 生产力工具的克制与极简
好的 Prompt 不是文学创作，是精密指令。能用 6 行说清的绝不写 15 行，能用 Python 脚本零成本构建的内容绝不往上下文（Context）里塞。在处理大规模任务时，要警惕 Context 膨胀带来的智力下降和成本飙升，保持主 session 的“轻量化”是长期作业的基础。
5. 环境鲁棒性与防御性执行
永远不要假设环境是完美的。没有 rg 就用 find，DNS 不行就拉 hosts，环境变量要手动 source。在自动化脚本中，对交互式询问、路径替换、时间戳偏移等细碎的“环境陷阱”要有预判。记住：所有的自动化脚本，最终都会死在某个不起眼的输入确认（y/n）上。
```

## 四、可以直接发给 openclaw 学习的规则

```
基础配置
a. openclaw 前台响应优先，不要在前台等长任务。后台跑、立刻回复，不要 sleep。前台 hang 住人会很崩溃
b. 让 openclaw 在工作流项目中维护有用的代码小工具，要求 openclaw 做好项目文档清理，不要把垃圾都写进去
c. 主 agent 上下文窗口不要设置太大，设置 100k 以上的话后续响应太慢会出问题
d. codex 比 subagent 要好用且省钱，直接跟 openclaw 说”真干活要开 tmux 交给 codex，给 codex 的任务不宜太复杂，要经常检查，要告诉 codex 目标是什么，让它们自己改自己验收！”（用便宜模型 + 妥善处理 subagent 交互也可以）
e. codex 做修改比较谨慎一般不会出问题，只会在做不出来的时候长时间卡住
f. codex 可能有不同的运行环境，比如某些 key 拿不到，要主 agent 持续关注
g. heartbeat 可以做频繁点，用来查看任务目标和 codex 进展，但是不能用太费钱的模型，因为每次都会灌十几k的 system prompt，比如可以选免费的 step-3.5-flash
h. heartbeat 持续反馈无进展时，可能是哪 hang 住了要排查
节约 token 相关
a. 大文件不要整个读，采样关键段就行
b. 上下文窗口不要太大，100k 通常足够用
c. heartbeat 选个便宜的或者免费模型（如 step 3.5 flash）
d. 前台不要跑重任务，主要要及时响应用户，具体任务目标交给便宜的 subagent
e. 批量起 subagent 时，回复带 ANNOUNCE_SKIP，不要猛灌 token 回主 agent，采用检查 log 的方式交互结果
f. exec 命令用管道收敛输出。grep -c 代替 grep | wc -l，tail -5 代替整个 log，du -sh 代替 ls -la。每个 exec 的 stdout 都是 token，管道越紧凑越好。
g. tool call 结果里的报错堆栈是 token 大户。一个 Python traceback 轻松 2k+ token。exec 里加 2>/dev/null 或 2>&1 | tail -3 过滤掉不需要的 stderr。
h. 多个无依赖的 tool call 合并成一次。同时调 3 个 exec 比串行调 3 次省一轮 assistant→user 的来回，少重复一次 system prompt 解析。
i. 别反复读同一个文件，记住哪些文件已经在上下文里。
j. compaction 后别急着补上下文。compaction 刚做完最忌讳「为了安全再 read 一遍所有文件」——那就白压缩了。只读当前任务需要的。
k. 时常想想怎么节约 token
```

## 五、一个工作流设计实践：用 Git 管理 AI Benchmark 数据集

### OpenClaw + Git 驱动大规模数据集工程

**架构：Git 是基础设施，OpenClaw 是调度中枢**

Git 管数据（2k 个 task/docker 的版本、diff、回溯），OpenClaw 管人和 agent 的协作。两者配合形成闭环：

* **Git 负责**：每次修改是什么、谁改的、能不能回退
* **OpenClaw 负责**：什么时候改、谁来改、改完怎么验证

### OpenClaw 在其中做了什么

**1. 任务调度器**

用户在飞书说一句「把剩下 522 个 task 修完」，OpenClaw 主 agent 读取 todo list，按并发上限 spawn subagent，每个 subagent 拿一个 task、改代码、跑验证、git commit + push。人不需要写脚本、开终端、盯进度。

**2. 值班监控**

Heartbeat 每 30 分钟自动巡检：哪些 subagent 完成了、哪些卡住了、PASS/FAIL 各多少。数据不变 = 异常，自动 kill 重发。人睡觉时流水线照跑，醒来看 Feishu 消息就知道进度。

**3. 质量闭环**

Oracle validation（solution 能过 test）→ IQ review（instruction 质量审查）→ 系统化审计（验证 AI 修改是否正确）。每个阶段 OpenClaw 批量 spawn subagent 执行，结果汇总后由主 agent 判断下一步策略。发现 5.2% 错误率后自动生成审计脚本、定位可疑文件、执行 revert。

**4. 人机接口**

用户通过 IM（飞书）下指令、看进展、做决策。不需要 SSH 到机器上看日志。OpenClaw 把「32 个 agent 并发修 task + git 操作 + 测试验证」这些复杂度藏在后面，用户只看到消息通知。

### 一句话总结

**Git 是账本，OpenClaw 是管家。** 账本保证每笔账可查可溯，管家保证活有人干、干完有人验、出错有人兜。

## 六、Agent 配置最佳实践

### 模型选择

| 角色 | 推荐模型 | 核心评价 | 关键注意事项 |
| --- | --- | --- | --- |
| 主 Agent | Claude Sonnet/Opus | 交互最稳，干活最积极。 | 选 Medium 规格，作为核心大脑。 |
| 子 Agent (精锐) | Claude Sonnet/Opus | 智商极高，但烧不起。 | 慎用：烧钱极快（$500/hr 不够）。 |
| 子 Agent (主力) | Step 3.5 Flash / Kimi K2.5 | 性价比黑马，任务分发最顺手。 | 最理想的”高管+苦力”组合。 |
| 子 Agent (备选) | Codex 带上平时用的模型 | 限制在 Codex 的工具集不容易坏事。 | 简单任务调 subagent 可能更方便 |
| 监工 (Heartbeat) | Step 3.5 Flash / Kimi K2.5 | 成本极低，适合超高频调用。 | 专门负责监控与定时汇报。 |

### 避坑与配置策略

* **Token 节省**：子 Agent 务必开启 `ANNOUNCE_SKIP`，严防上下文反灌导致主 Agent 费用爆炸。上下文控制在 100k 以内，响应速度明显变慢，且触发上下文压缩会卡很久。
* **稳定性**：夜间大批量任务建议弃用车队 GPT Codex 切换至稳定 API。
* **我跑不通的配置**：OpenClaw + 并发 Claude Code（不知道为什么搜不到合适教程）

## 七、Heartbeat 机制

Heartbeat 比较好用的是两种用法：

1. **定期汇报**，比如每半个小时报告某个 repo 中近期改动
2. **给主 session 发消息**，提醒它不要停，关注当前任务目标

## 八、Subagent 并发工作流

这是 OpenClaw 最强大的能力之一。在 terminal-bench-train 项目中，我们用 subagent 实现了峰值 32 **并发**的批量任务修复。

**坑点主要是费钱！**

### 基本模式

```
主 Agent（值班员）
├── spawn subagent-1 → 修复 task-A
├── spawn subagent-2 → 修复 task-B
├── spawn subagent-3 → 修复 task-C
└── heartbeat 定期检查进度，kill 卡住的，补发新任务
```

### Subagent 任务设计原则

```
任务要具体：给明确的目标和验收标准，让 subagent 自己改自己跑测试
不要太复杂：一个 subagent 一个任务，不要塞一堆事情
要求 git commit + push：subagent 完成后自动提交，不要攒在本地
指定文件范围：git add <specific_dir>/，绝不能 git add .
真实事故：一个 subagent 用了 git add .，把其他 subagent 的未提交改动全扫进了自己的 commit。一个 commit 声称修一个 task，实际改了 63 个文件，给 58 个无关 task 打了错误标签。
```

## 九、与 Feishu 集成

有的时候调错指令会挂掉，所以专门和 openclaw 强调一下

### 基本使用

OpenClaw 通过 Feishu 机器人接收消息并回复。在群聊中 @机器人 即可触发。

### 消息发送

```
# 回复当前会话 → 直接输出文本即可（自动路由）
# 主动发消息到指定目标
message(action="send", channel="feishu", target="user:ou_xxx", message="...")
message(action="send", channel="feishu", target="chat:oc_xxx", message="...")
```

## 十、与 Codex/外部 CLI 工具协作

### Codex CLI 使用

```
# 基本命令
codex exec --dangerously-bypass-approvals-and-sandbox -C <workdir> '<prompt>'

# 注意事项：
# - 不要同时用 --full-auto 和 --dangerously-bypass-approvals-and-sandbox（互斥）
# - sandbox (Landlock) 会阻止 shell 命令，需要 bypass
# - KEY 放在 ~/.codex/.env
```

### 实战经验

* Codex 唯一缺点就是配置起来麻烦些
* **Codex 比 OpenClaw 原生 subagent 更好用更省钱**（对于代码修复类任务）
* Codex 修改谨慎，一般不出问题，只会在做不出来时长时间卡住
* 给 Codex 的任务不宜太复杂，经常检查进度
* 确保 /etc/hosts 等基础设施正常：Codex 可能依赖 DNS 或 hosts 映射

## 十一、Git 安全与并发规则

| 规则 | 原因 |
| --- | --- |
| git add <dir>/ 不要 git add . | 防止并发污染 |
| 每个逻辑改动单独 commit | 便于 review 和 revert |
| 改了就 commit + push | 不要本地攒一堆 |
| 定期质检 | 不能只看数字涨，要验证数字是真的 |

## 十二、成本控制

### 模型分层

* **主 session**：质量优先
* **Heartbeat**：免费/便宜模型（频率高）
* **批量 subagent**：考虑按任务难度选模型

## 十三、关键 QA

**Q1: 为什么我的模型问一句答一句，说干活了实际上没动**

A: 可能供应商 system prompt 有问题；可能用的模型不够好

**Q2: 为什么我飞书发消息卡住了**

A: 1. 可能在做上下文压缩 2. 可能前台触发了 sleep 等指令卡住了，需要跟 agent 强调不要在前台干重活

## 十四、Openclaw 生成的项目维护实践细节

### terminal-bench-train：用 AI Agent 大规模修复训练数据集

**项目本质**

2k 个 task，每个包含 instruction、solution、tests、Dockerfile 四个组件。目标不是”能跑通”，而是四件事同时成立：**自洽**（组件互相一致）、**高质量**（不是 hack）、**instruction 清晰**（无歧义但不泄露答案）、**防作弊**（agent 不能绕过 test）。

### 最核心的 insight

**a. 数字会骗人，质检比产出重要**

一个并发 subagent 用了 `git add .`，把其他 subagent 的未提交改动扫进自己的 commit，给 58 个未验证的 task 打了标签。清理后重新来过。

**教训**：自动化产出必须有独立的验证链路，不能自己标自己。

**b. AI 批量修改的错误率不是 0，但可以系统性审计**

IQ review 阶段让 subagent 修改了 662 个 task 的 instruction。事后用脚本扫描发现 5.2% 错误率（~36 个需要 revert）。根本原因：模型分不清「what to do」和「how to do it」——包名、配置键、权限值是任务定义的一部分（必须保留），但具体命令和步骤是实现细节（可以删除）。

**教训**：AI 批量操作后必须有自动化审计脚本，人工只审可疑的子集。

**c. 并发 subagent 的瓶颈不是算力，是 git 安全**

峰值跑到 12 并发没问题，但 git 是单点。所有 subagent 共享一个 repo，必须严格限定 `git add <task_dir>/`。并发 git push 偶尔冲突，需要 retry 逻辑。

**教训**：并发的天花板是共享状态管理，不是计算资源。

**d. Hard tail 任务需要不同策略**

从 80% 推到 95% 相对顺利，但剩下的 70 个全部 FAIL——kafka 下载超时、Docker daemon 启动失败、GPG 兼容性、长编译。这些不是”再试一次”能解决的，需要改 Dockerfile 预装依赖、调超时、甚至重新设计 task。

**e. 主 agent 的价值是调度和判断，不是执行**

主 agent 不应该自己去修 task，而是：分配任务给 subagent → 监控进度 → 发现卡住的 kill 掉重发 → 汇总结果 → 决定下一步策略。一旦主 agent 被长任务 block 住，整个流水线停摆。

**教训**：主 agent 是值班指挥官，不是一线工兵。

**f. Instruction 质量决定 benchmark 价值**

防作弊不是事后补丁，是 instruction 设计问题。如果 instruction 里写了 `chmod 755 /etc/xxx`，agent 直接抄就行，test 只是在验证复制粘贴能力。好的 instruction 描述目标和约束（”确保该服务在重启后自动启动”），不描述具体实现路径。

## 十五、遗留问题（希望社区能解答）

1. **上下文压缩时，主 agent 有时会直接忘了自己在干什么**，或者忘掉已经学会的经验。用 heartbeat 提醒它任务目标可以缓解，但有时会把 subagent 模型换了，或者又踩一起的坑。
2. **即使配置健全，opus 依然太贵了**，暂不知道主 agent 换其他模型表现如何。
3. **目前经常要让主模型 review commit 以防误改事故**。
