# 24 个冻结测试任务的四组同预算比较

2026-12-01。原 EMA 检查点、同一物理模型和独立验收。24 个任务各用三个配对种子，共 288 个候选和 96 个方法与任务组合。批跑约 1 小时 55 分钟，全部组合一次完成。55 项相关软件回归通过。 [冻结协议](EXPERIMENT_TEST24_PROTOCOL.md) · [冻结任务](../artifacts/ffgd/paper_test24/frozen_v1/holdout_manifest.json) · [完成审计](../artifacts/ffgd/paper_test24/benchmark_v1/completion_audit.json)

## 通过率、误差和耗时

| 方法 | 候选严格通过 | 至少一个合格候选的任务 | 终点位置误差中位数 mm | 终点姿态误差中位数 ° | 每任务墙钟中位数 s |
|---|---:|---:|---:|---:|---:|
| A 完整 FFGD | 42/72 | 18/24 | 4.566 | 0.653 | 97.59 |
| B 五次插值加物理优化 | 39/72 | 14/24 | 4.757 | 0.652 | 72.66 |
| C 扩散后精化 | 40/72 | 17/24 | 4.095 | 0.656 | 88.66 |
| D 纯扩散 | 0/72 | 0/24 | 55.950 | 2.340 | 12.93 |

终点误差按每条候选双臂较大项计算，包含所有有位姿数据的候选。两条 A 和一条 C 在原生自适应加密达到上限时仍未满足空间步长门，保留为失败且无终点误差。因此误差分母依次为 70、72、71、72。严格通过同时要求 5 mm、1°、净空、关节、驱动和传播门。任务耗时包括三个顺序候选、初始化与独立验收。

三组有优化的方法每条候选执行 12 次梯度和 12 次局部度量刷新。物理代价调用上限统一为 36，A、B、C 实际范围为 24–32、24–28、24–30。三组扩散的初噪声与 32 个去噪节点一致，C 的优化起点与 D 的输出 72/72 逐元素相同。可行见证轨迹与公开任务隔离。 [逐候选原始结果](../artifacts/ffgd/paper_test24/benchmark_v1/comparison.json)

| 分层 | A 完整 | B 五次优化 | C 后精化 | D 纯扩散 |
|---|---:|---:|---:|---:|
| 常规、宽净空 | 11/18 | 12/18 | 10/18 | 0/18 |
| 常规、紧净空 | 10/18 | 9/18 | 11/18 | 0/18 |
| 短时、宽净空 | 13/18 | 9/18 | 12/18 | 0/18 |
| 短时、紧净空 | 8/18 | 9/18 | 7/18 | 0/18 |
| 非直达见证子集 | 17/36 | 13/36 | 17/36 | 0/36 |
| 直达见证子集 | 25/36 | 26/36 | 23/36 | 0/36 |

紧净空证书最小净空为 3.63–4.68 mm。非直达的筛选基于相同真实关节端点的合成直达参考，紧净空任务验证直接参考经过障碍，宽净空任务检查其目标位置差超过 6 mm。短时层的时长为 4.5–5.5 s，证书加速度为限值的 2.6%–10.0%。

## 两项收益的检验

| 主要比较 | 候选通过率配对差 | 任务整簇 95% 区间 | Holm 校正后 p |
|---|---:|---:|---:|
| 学习先验，C 减 B | +1.39 个百分点 | −9.72 至 +12.50 个百分点 | 1.000 |
| 去噪内精化，A 减 C | +2.78 个百分点 | −2.78 至 +8.33 个百分点 | 1.000 |

两项预定通过率优势均未建立。固定三个候选时，C 相对 B 多通过三个任务，A 相对 C 多通过一个任务，可以作为后续验证线索。开启物理精化的 A 相对 D 提高 58.3 个百分点，整簇区间为 +41.7 至 +75.0，包含额外的物理计算。相同 60 s 下 A、B、C 的候选通过数为 24、28、27，120 s 时为 41、39、40。通用提速与通用先验收益仍待证据。 [完整统计](../artifacts/ffgd/paper_test24/benchmark_v1/analysis.json) · [预算曲线](figures/test24_budget_curves.pdf) · [独立评审](review-traces/experiment-result-to-claim/2026-12-01_run03/response.md)

独立复核发现首解时间的优劣计数方向错误。已修正时间越短越好的计数方向，并保留原分析版本，逐字段确认主要通过率、差值、区间和曲线数值一致。 [审计](../artifacts/ffgd/paper_test24/benchmark_v1/completion_audit.json)

## 训练集决定

现阶段维持 1,024 个独立端点族的训练规模。纯扩散只有 3/72 进入 20 mm、3.5° 的近似包络，短时为 0/36。追加只读诊断用相同的公开标称端点计算未经优化的五次轨迹。固定基座逆解的末端位置残差中位数为 6.76 mm，按自由漂浮传播后为 58.20 mm。纯扩散的相应位置误差为 55.95 mm，裸生成的终端关节相对标称终点的最大分量偏差中位数仅 0.00548 rad。差距首先出现在标称终点与实际自由漂浮位姿的对应关系。 [先验诊断数据](../artifacts/ffgd/paper_test24/benchmark_v1/prior_diagnostic.json)

先在新开发集比较能考虑基座运动的公开终点提示，并在相同训练规模下补足短时和非直达覆盖。只有近似命中率的改善能转化为严格通过率或达标时间改善时，再做规模学习曲线。该诊断来自当前套件的事后分析，后续结论使用新冻结独立任务验证。

## 复现

从仓库根目录使用锁定依赖的 Python 3.10 环境运行。

```text
python scripts/ffgd_compare_joint_pairs.py --config configs/ffgd/unified/joint_pair_paper_test24.json --holdout artifacts/ffgd/paper_test24/frozen_v1/holdout_manifest.json --output artifacts/ffgd/paper_test24/reproduction
```

对于已归档原批跑，用下列命令重现经过时间计数修正的分析。

```text
python scripts/ffgd_analyze_joint_pair_test.py --comparison artifacts/ffgd/paper_test24/benchmark_v1/comparison.json --output artifacts/ffgd/paper_test24/benchmark_v1/analysis_reproduction.json --frozen-analysis-source artifacts/ffgd/paper_test24/benchmark_v1/frozen_analysis_v1.py
```
