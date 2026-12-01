# FFGD 论文实验追踪

2026-12-01。协议见 [实验计划](EXPERIMENT_PLAN.md)。

| 编号 | 阶段 | 任务 | 数据 | 主要产出 | 优先级 | 状态 |
|---|---|---|---|---|---|---|
| R000 | 现有证据 | 扩散的物理引导开关，六条入选候选执行重放 | 6 个已观察任务 × 2 种子 | 0/12 与 12/12 严格通过，6/6 入选执行通过 | 已完成 | DONE |
| R001 | P0 | 接通两组基线，核对端点编码、DDIM、物理预算和墙钟 | 6 个已观察任务 × 2 种子 × 4 组 | 完整 12/12、五次优化 12/12、后精化 11/12、裸生成 0/12 | 必做 | DONE |
| R002 | P0 | 用轨迹对测量自由漂浮路径依赖并校准压力工况 | 同关节端点不同曲线，另含高耦合开发例 | 既有 VAL 的 1,024 条替代轨迹中 161 条超过 5 mm，压力开发例待补 | 必做 | PARTIAL |
| R003 | P1 | 冻结测试任务，跑四组同预算对照 | 独立测试，24 任务 × 3 种子 | 完整 42/72、五次优化 39/72、后精化 40/72、裸生成 0/72，两项主要增益假设均待证 | 必做 | DONE |
| R004 | P2 | 在原生力矩仿真复核正式计划 | 测试集预定子集 | 实际误差、净空、饱和及重放 | 必做 | TODO |
| R005 | P2 | 单模态或耦合消融 | 对应主表后待验证主张 | 必要的归因证据 | 条件项 | TODO |
| R006 | P2 | 刚性臂捕获与连续体七航点 | 固定应用场景 | 应用结果与图示 | 扩展项 | TODO |

R000 原始数据见 [工程验收](../artifacts/ffgd/joint_pair_scope/engineering_summary.json) 和 [配对审计](../artifacts/ffgd/joint_pair_scope/paired_audit.json)。R001 数字与复验见 [六任务同预算报告](EXPERIMENT_RESULTS_JOINT_PAIR_DEV.md)。

R003 见 [冻结协议](EXPERIMENT_TEST24_PROTOCOL.md)、[24 个测试任务](../artifacts/ffgd/paper_test24/frozen_v1/holdout_manifest.json) 和 [四组同预算结果](EXPERIMENT_RESULTS_JOINT_PAIR_TEST24.md)。
