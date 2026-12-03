# Test96 原生模拟执行与独立重放：结果到论断评审

评审角色：paper architect/reviewer。日期：2026-12-02。范围为已封存的 T60/T61；只读核对既有结果，未执行新物理实验、修改门限、重选候选或干预三个后续应用。本轮按委托只写本文件。

## 规范判定

- **claim_supported: yes**，严格限定为：“在本次冻结无接触 Test96 中，B5 已产生 77 条使用原入选样条、通过原生模拟执行硬门且完成独立全长重放的完整链。”这是已观察到的模拟能力论断；不是“85 条规划有效轨迹均可执行”，也不是方法优势或硬件可行性论断。
- **what_results_support:** 六法共 576 个方法—任务请求，385 条原入选轨迹全部有全长原生执行及独立重放记录，其中 350 条通过执行硬门。B5 的执行有效率为 77/85（90.59%，以已入选轨迹为条件）；以原始 96 个任务为分母，完整链成功为 77/96（80.21%）。B5 的 85/85 全长重放一致，包含 8 条执行硬门失败轨迹。执行与重放证据均绑定原来选定的候选、初态、模型和时间基。
- **what_results_dont_support:** 不支持将规划有效等同于执行有效、将重放一致等同于任务或约束成功、将 85/85 重放率表述为 100% 执行成功率；不支持硬件安全、真实执行器可行性、连续时间约束证明、接触捕获能力或未经测量分布上的泛化。也不支持用这一阶段反转两个既有规划优势假设的负结果，或仅凭各法不同入选集合上的条件成功率宣称控制/执行优势。
- **missing_evidence:** 对已经登记的 385 条入选轨迹，没有缺失执行尝试、缺失全长原生记录或缺失独立重放终态。191 个方法—任务请求没有规划入选轨迹，保留为 `NOT_RUN_NO_PLAN`，不是执行过程的漏测，也不是实际执行失败样本。仍缺硬件及接触验证、连续时间证明、失效机制的独立识别和跨分布复现；三个应用的结果不属于本轮证据。`paper/PAPER_CLAIM_AUDIT.json` 不存在。
- **suggested_claim_revision:** 使用“在冻结 Test96 中观察到 77/96 条 B5 完整原生模拟执行—重放成功链，并保留 11 个无有效规划任务及 8 个执行硬门失败任务”的有限论断。将“全部已尝试”“全部全长重放一致”和“部分通过执行验收”分别陈述，不使用“全部可执行”或“验证了硬件可行性”。
- **next_experiments_needed:** 报告上述有限论断不需要新增实验。继续已登记的应用工作，待各自收据封存后单独评审。若后续要主张硬件、接触、跨分布或失败修复收益，需要另行预先声明协议和独立验证；本次不通过补种子、调门限或重跑替换正式失败记录。
- **confidence: high**，针对当前冻结样本的数值、来源一致性及上述有限论断。动量失效根因与外部泛化不在此高置信度判定内。

`paper_claim_audit: unavailable`。下游全文写作判定为 **provisional — no paper claim audit available**。`routing_action: confirm bounded simulation evidence; retain planning negatives; continue registered applications`。本文件由受委托的独立评审角色给出，不是执行者自行将结果升级为优势结论。

## 1. 分母与同一原始轨迹的执行—重放链

T60/T61 均已标记 DONE，其输出哈希与实际文件一致。冻结集合为 96 个任务 × 6 方法 = 576 个方法—任务请求。执行对象是每个有成功规划的方法—任务组原来选出的 **一条** 候选；不是全部 1,728 个规划候选请求，也不是全部 897 条规划通过候选。执行没有重新做候选择优。

| 方法 | 原入选计划 / 96 任务 | 无入选计划 | 执行有效 / 已入选 | 执行硬门失败 | 全长重放有效 / 已入选 | 完整链 / 96 任务 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 61/96 | 35 | 56/61 | 5 | 61/61 | 56/96 |
| B1 | 66/96 | 30 | 58/66 | 8 | 66/66 | 58/96 |
| B2 | 89/96 | 7 | 83/89 | 6 | 89/89 | 83/96 |
| B3 | 0/96 | 96 | 不适用（无入选轨迹） | 0 | 不适用（无入选轨迹） | 0/96 |
| B4 | 84/96 | 12 | 76/84 | 8 | 84/84 | 76/96 |
| B5 | 85/96 | 11 | 77/85 | 8 | 85/85 | 77/96 |
| 合计 | 385/576 方法—任务组 | 191 | 350/385 | 35 | 385/385 | 350/576 方法—任务组 |

来源：`artifacts/ffgd/v2/executions/test96/{manifest,replay_report}.json`，并与冻结 `benchmarks/test96/comparison.json` 逐组核对。合计行的 576 不是 576 个独立任务，不能据此作独立同分布推断。B3 没有任何被执行的候选，因此其条件执行成功率未定义，不能记作 0/0 = 0%。

B5 的 77/96 同时包含规划、选择和执行链的成败：11 个任务没有有效计划，8 个有计划但执行硬门失败；后者仍有完整重放。85/96 是得到全长已记录重放的任务比例，不是成功执行任务率。

## 2. 来源、原生观测覆盖与未发现的替换

本评审用短时只读程序重新完成下列检查，没有调用执行器或传播器：

1. 576 份 `executions/test96/<task>/<method>/execution_attempt.json` 的 SHA256 均与既有独立回读索引一致；其 JSON 内容逐份等于正式 manifest 对应行。方法、任务、原 planning run 和 selected index 与冻结 planning comparison 一致。
2. 对 385 个实际执行条目，读取原 `planning_result.json`、选定 `candidate_NNN/candidate.npz`、执行 `provenance.json`、`execution.json`、`acceptance.json`、`result.json` 和独立重放 `result.json`。重新计算小型候选的内容身份；选定候选、执行 provenance、原生 summary 和执行收据中的候选身份完全一致。原始执行门、末端误差和终态与汇总一致。
3. 逐份读取 385 个 `execution.npz` 的小型初态、mask、样条控制点、时长及时间基数组；它们与原规划初态和选定样条一致。检查原生 states、ctrl、raw_torque、qfrc_applied、xfrc_applied 的数组头长度；全部为完整 N 步输入、N+1 状态，且 N 等于登记 planned steps，最后状态纳入实际状态界检查。未发现选择后的轨迹替换或样条修复。
4. 385 份原始重放报告的 SHA256 均与独立回读索引一致，内容与执行 manifest 内嵌报告一致；每份 source path、source file 和 source SHA256 都指向该条原始 `execution.npz`，模型身份与执行 provenance 一致。全部重放只恢复一次初态，没有逐帧状态注入，没有修改原状态或报告，最大状态绝对差均为 0。

实际完整时长为 **4.512–13.870 s**；物理步长统一为 **0.0005 s**，控制周期为 **0.002 s**（4 个物理子步）。每条轨迹 9,024–27,740 个原生子步，共 **6,654,132 个子步**。原始记录均 `FINISHED`，385/385 到达计划时长；没有中途终止后用前缀冒充全长的情况。全部记录显示初态恢复后的状态写入次数为 0，没有任务笛卡尔辅助力、预设目标外力、力矩截断步骤或安全中止。

本轮没有重复读取并重算所有大型执行 NPZ 的全文件 SHA256；大型文件身份采用 T61 已验签的 trace 摘要及其与原重放报告、独立回读的绑定，并额外复核本轮直接读取的边界数组与数组头。没有重新演算轨迹的所有状态或物理指标。这个有限复核范围不应被写成“本次评审重新执行了 385 条轨迹”。

在以上范围内，**没有发现 recorded/replayed source 不匹配、错误候选、变更初态、模型错配、时间基错配或汇总计数矛盾**。

## 3. 失败分布与关键反例

35 条执行失败均保留为 `FAILED`，不是基础设施失败或未完成测量。原生任务末端门、几何门、原始力矩门及原生状态写入门均为 385/385 通过。执行失败的门为：

| 互斥失败组合 | 轨迹数 |
|---|---:|
| 世界线动量与角动量门同时失败 | 23 |
| 仅世界线动量门失败 | 5 |
| 仅世界角动量门失败 | 6 |
| 仅 planner 与 mapped q67 两个加速度比门同时失败 | 1 |
| 合计 | 35 |

故线动量门触发 28 次、角动量门触发 29 次，涉及 **34 条不同轨迹**；不能把 28+29 当作 57 条失败。两种动量绝对阈值分别为 0.001 kg·m/s 和 0.001 kg·m²/s。最大实际残差分别为 0.00263894 和 0.00245400。这里支持“超过冻结原生执行动量误差门”，尚不能单凭该分类断言其唯一根因是控制器、规划动力学或积分误差；也不能因为重放能重复这些误差而将它们消除。

B5 的 8 条失败是 7 条动量门失败及 1 条加速度门失败。动量失败任务为 0020、0026、0039、0051、0059、0063、0069（共同前缀 `v2_test_`）；0087 是独立的加速度反例。

`executions/test96/v2_test_0087/B5/execution_attempt.json` 记录原 selected index = 2，9,152/9,152 步、4.576 s 完整执行，两个末端均在容差内：最大位置误差 2.9868997 mm，最大旋转误差约 0.6691°。但原生实际加速度最大比为：

- planner：**1.0017987338296277**；
- mapped q67：**1.0027675753795255**。

这两个冻结比值门均失败；其余门通过。因此记录正确地为 `execution_status=FAILED`，同时独立重放为 `REPLAY_VALID`，9,152 步、最大状态差 0，重放中 `actual_state_bounds_passed=false`。不得将轻微超限四舍五入成 1 或用一致重放覆盖执行失败。该例具体说明：**规划通过、末端达到目标和可精确重放，都不充分保证实际状态导数满足执行约束。**

全体 385 条轨迹的最大双臂终端位置误差为 4.9922117 mm，最大旋转误差为 0.0156977363 rad（约 0.8994°）；最低原生净空为 0.1863883 mm，最大 raw torque ratio 为 0.2523277。它们说明这批轨迹的对应已观测门通过，不能升级为对所有连续时刻、模型误差或真实机器人安全裕度的证明。

## 4. 方法比较的范围

各方法条件执行率的分母是该方法自己通过规划并被选中的任务集合，集合和所选轨迹不同。例如 B2 是 83/89，B5 是 77/85；直接比较两个百分比不能隔离学习先验、去噪时机或控制器的独立效应。B4 和 B5 的 76/96、77/96 可描述整个冻结流程在相同 96 任务上的结果，不能替代登记的候选通过率主指标，也不能无预登记检验地称为显著执行优势。

本轮另外重新枚举了共同入选任务，只作描述性来源核对：

| 比较顺序 A / B | 两法均有原入选计划的任务数 | 两者执行均有效 | 仅 A 有效 | 仅 B 有效 | 两者均失败 |
|---|---:|---:|---:|---:|---:|
| B5 / B2 | 82 | 72 | 3 | 4 | 3 |
| B5 / B4 | 81 | 72 | 2 | 1 | 6 |
| B4 / B2 | 81 | 72 | 1 | 4 | 4 |

这三行分别对应 82、81、81 个事后共同入选任务；不是所有 96 任务，亦非同一个固定交集。即使同任务配对，两法仍执行各自原选出的不同轨迹，selected seed 也无需相同。不能把这些行解释为给同一轨迹更换控制器的实验，不能把条件入选集的差异当作无选择偏差的因果估计；本轮没有为其生成新的显著性结论。

## 5. 与先前规划结论和后续应用的边界

前次 `2026-12-02_run01/response.md` 的两个独立规划判定保持不变：

- 学习初始化优势 B4−B2：`claim_supported=no`；严格候选通过率差 −20.1389 pp，任务分层 95% 区间 [−26.0417, −13.8889] pp。
- 去噪内更新时机优势 B5−B4：`claim_supported=no`；差 0.0000 pp，95% 区间 [−3.1250, +3.1250] pp。不能以未检出优势主张等价。

本轮新增的“存在完整原生模拟执行与重放链”证据，与“没有建立预注册规划优势”可以同时成立。完整执行77条并不使后者转为肯定；35条执行失败也不否定全部已经实测通过的350条链。

本轮不评审刚性臂接近、连续体七航点或刚柔协同应用，不以正在运行的应用、开发轨迹或未来预期补足正式 Test96。各应用需等待自己的终态及收据，再判断其具体成功、失败或阻塞；接触动力学和硬件结果仍不在本轮范围。

## 6. 可用于论文的表述

> On the frozen, contact-free Test96 benchmark, all 385 selected plans across the six methods were attempted in native torque-controlled simulation and independently replayed over their full recorded horizons. Of these, 350 satisfied the execution acceptance gates. For B5, 77 of 85 selected plans passed execution, yielding 77 complete planning–execution–replay chains over the original 96 tasks (80.21%). All 85 B5 traces reproduced their recorded states in independent replay, including eight execution failures: seven exceeded the frozen momentum-error gates and one exceeded the actual acceleration limits. Replay consistency therefore establishes reproducibility of the recorded simulation, rather than execution success or hardware feasibility. These findings do not change the unsupported preregistered planning-advantage hypotheses.

## 7. 关键工件身份

下列 SHA256 均由本轮重新计算；T60/T61 正式输出同时与工作单元收据核对。路径相对仓库根目录。

| 工件 | SHA256 |
|---|---|
| `artifacts/ffgd/v2/benchmarks/test96/comparison.json` | `ab10eb7a8c8a0773910a1179b91b3ebb956c5b0237515795515c3aa29d5e4cf3` |
| `artifacts/ffgd/v2/executions/test96/manifest.json` | `a9934798935b1ccf202335d8ea45d4ae022d97eb7632ce3aec7a8dcf3c42679b` |
| `artifacts/ffgd/v2/executions/test96/replay_report.json` | `ed7c639779fe0253f4f513ed9bb7f3a7f45003aa4efb5c7f3567b080c89c0103` |
| `artifacts/ffgd/v2/executions/test96/execution_config.json` | `ff5f90d963db9e70fb3755a7c1c649cca99e1374c0c51b2076494ea1905a8c13` |
| `artifacts/ffgd/v2/logs/t61_independent_execution_readback.json` | `3b6b64ef981b645e43cab1b1e2f5dccbfd0b9867c67ee7d809fde1fdb9f5060f` |
| `artifacts/ffgd/v2/executions/test96/v2_test_0087/B5/execution_attempt.json` | `a1eb5500b83fd6c63f19255fba7bb6bcc9886582e13ac372373215eec6c78299` |

0087 的原始 trace SHA256 为 `d5543320070001a4690f5bb72ca02c7a704ba4f0ec2e96866f534a64bf8963e9`，取自已核对的执行收据及独立重放 source digest；该大文件全量摘要本轮未重算。验收语义核对于 `ffgd/v2/spec_execution.py::_audit_native_attempt`、`scripts/ffgd_v2_test96.py::_trace_binding` 和 `ffgd/execution_acceptance.py::inspect_actual`，并与原始 JSON verdict 交叉验证。
