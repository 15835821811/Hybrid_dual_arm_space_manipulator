# FFGD 工程证据与研究结论核验

核验日期为 2026 年 11 月 30 日。独立评审给出 `claim_supported=partial`、`confidence=high`、`paper_claim_audit=unavailable`，研究路线为 `supplement`。三类指定 DEV 工况的工程闭环已实测。泛化、学习先验的独立收益和相对基线优势需要受控比较，论文措辞仍为暂定。 [独立审阅记录](paper/review-traces/experiment-result-to-claim/2026-11-30_run01/response.md)

## 净空与执行

| 工况 | 原生整机最小净空 | 最近几何对 | 时刻 |
|---|---:|---|---:|
| 6.25 s 双臂避障 | 2.047 mm | 连续臂 `link_21` 与障碍 0 | 2.543 s |
| 30 s 静止七航点 | 1.843 mm | 刚臂 `end_link` 与卫星 | 29.006 s |
| 5 s 移动追踪 | 8.466 mm | 刚臂腕部与末端自碰撞对 | 4.363 s |

七航点的连续臂最小净空为 3.768 mm，发生在 1.630 s 的 `link_28` 与障碍 2。整机最差几何对到终点时的净空为 32.018 mm。三类任务的共同初态整机净空为 8.541 mm，最近对是刚臂腕部与末端。包含初态的全程 10 mm 硬门在现有初态下不可行。记录的净空来自 0.5 ms 原生离散网格。 [原生距离见证](artifacts/ffgd/reproduction/follow-up-20261130/geometry_witnesses.json)

`costs.py` 的 2 mm 是碰撞引导软裕度，独立验收和原生执行的有符号净空阈值是 0 mm。现有数据可定位两条路径的瓶颈。2 mm 软裕度与时序、样条表示容量的各自作用需要配对实验。历史 5 s 避障曾在相同空间目标、初态与障碍下得到 6.935 mm，规划版本、时序和噪声与冻结工况存在差异。历史 V6-lite 的 24.995 mm 是 500 Hz 连续体对目标的最小值，14.996 mm 是整机四倍细分最小值。正式比较需要统一工况、几何对与评估网格。 [引导代价](ffgd/costs.py) · [数值剖面](configs/ffgd/numerical_profile_v1.json) · [历史避障记录](docs/ffgd/MASTER.md) · [V6-lite 历史验证](README.md)

控制器为自由漂浮逆动力学力矩前馈加关节 PD，输入为规划关节参考和原生关节状态。三条轨迹各抽查四个控制时刻，67 路原始力矩和施加力矩均与记录逐项一致，最大差 0 N·m。三个全量日志中的外加广义力和外加空间力为零。原生仿真对完整初态及记录输入的重放最大状态差为 0。机器人子树线、角动量残差分别由独立门核查，三个工况的最大残差为 6.65e−4 kg·m/s 和 7.58e−4 kg·m²/s。 [实际执行](ffgd/execution.py) · [力矩抽样见证](artifacts/ffgd/reproduction/follow-up-20261130/torque_witnesses.json) · [执行验收](ffgd/execution_acceptance.py)

单独把规划中保存的低频约化预测与对应原生执行对齐，三个工况在 66、71、66 个预测采样时刻的最大末端位置差分别为 0.292、1.416、0.171 mm。30 s 工况的基座最大位置差为 0.076 mm，最大姿态差为 0.043°。这一对照同时包含预测积分离散与执行跟踪的贡献。 [约化预测对原生执行](artifacts/ffgd/reproduction/follow-up-20261130/prediction_witnesses.json)

## 引导与规划预算

M4 每对使用相同源码、检查点、输入、初始噪声和 36 次网络调用，每侧只采一个候选。无引导 0/3 通过，有引导 2/3 通过。引导候选额外计算物理代价 72–78 次，耗时约 97–142 s，无引导侧约 10 s。

| M4 工况 | 无引导到有引导 | 有引导判定 |
|---|---|---|
| 普通避障 | 最大位置误差 161.87 → 0.89 mm，净空 8.53 → 6.00 mm | 通过 |
| 构造碰撞反例 | 净空 −30.32 → +6.02 mm | 通过 |
| 短时驱动压力 | 名义峰值力矩/上限 2.097 → 0.594 | 加速度和任务门拒绝 |

构造反例的球体根据已观察到的无引导路径布置。三组是 DEV 机制检验，时间成本取自对应规划单元的墙钟。 [M4 配对原始索引](artifacts/ffgd/m4_comparison/comparison.json) · [工程工作记录](docs/ffgd/MASTER.md)

| M5 工况 | 配置／生成／通过候选数 | 实际网络调用 | 物理代价调用 | 规划进程墙钟 |
|---|---:|---:|---:|---:|
| 避障 | 1／1／1 | 48 | 130 | 215.47 s |
| 静止七航点 | 1／1／1 | 48 | 126 | 715.15 s |
| 移动追踪 | 1／1／1 | 48 | 120 | 101.34 s |

墙钟包含进程准备和规划内验收。M5 三个数来自发布的单次成功运行。相同移动追踪输入、源码与计算合同下，已记录的两个开发种子为 1/2 通过，81229 的目标相对位置误差 5.1505 mm 超过 5 mm 门。该拒绝与其他历史拒绝保留在原记录。 [M5 三类原始运行索引](artifacts/ffgd/m5_scope/final_application_summary.json) · [移动种子 81229](artifacts/ffgd/runs/20261130T102930_planning_607e01/planning_result.json)

## 冻结包补充复现

从原 ZIP 解包并新建 Windows CPU 虚拟环境，锁定 Python 3.10.19、PyTorch 2.6.0 和 MuJoCo 3.3.2，核对全部 200 个冻结文件。两项补跑都通过规划、独立只读验收、原生执行和独立重放。

| 工况 | 干净环境原生步数 | 候选哈希匹配 M5 | 重放最大状态差 |
|---|---:|---|---:|
| 6.25 s 避障，原 M6 | 12,500 | 一致 | 0 |
| 30 s 静止七航点，本次 | 60,000 | 一致 | 0 |
| 5 s 移动追踪，本次 | 10,000 | 一致 | 0 |

本次两项复现的完整初态、原生状态序列、施加关节力矩及记录的外力数组与归档 M5 逐字节一致，位姿误差、移动追踪区间误差、净空、峰值力矩和动量残差也逐项一致。三项均为固定工况、固定种子复现。 [追加复现汇总与原始运行路径](artifacts/ffgd/reproduction/follow-up-20261130/clean_followup_summary.json) · [原 M6 复现证据](artifacts/ffgd/reproduction/clean_acceptance.json)

## 下一项研究实验

先在避障和七航点上比较 2 mm 与 5 mm 的软引导裕度。固定 24 个控制点、场景、时序、检查点、配对种子和采样预算，沿用冻结物理验收，并记录实际整机和连续臂净空、5 mm 达标率、姿态误差、力矩、物理计算量和全部拒绝项。现有铰链项以软裕度为归一化分母，识别阈值本身的效应时另固定分母。随后在留出工况上做引导开关、碰撞分项和学习先验对照。V6-lite 和传统规划器采用同任务、同原生验收，报告等墙钟预算下的结果。

## 2026-12-01　重构后点到点结果与论文主张

`claim_supported=partial`，`confidence=high`，`routing=supplement`。现有 6 个独立静止到静止任务各配对 2 个种子，固定模型、初噪声和 32 次 DDIM。开启物理引导后严格通过 12/12，无引导 0/12。位置误差中位数从 11.79 降至 3.23 mm，引导后最大姿态误差 0.66°。6 个入选计划均通过原生力矩仿真和独立重放。 [工程结果](artifacts/ffgd/joint_pair_scope/engineering_summary.json) · [配对审计](artifacts/ffgd/joint_pair_scope/paired_audit.json)

目前可写的主张是，在已测的近目标合成仿真任务上，给定标称关节终点与世界系位姿目标，去噪内耦合引导将近似轨迹精化到了既定任务和物理阈值。下一步在独立任务上比较五次插值加同物理优化、同模型扩散后精化和完整 FFGD。当前两项收益均待评估。本判定为论文措辞的暂定依据。 [独立评审](paper/review-traces/experiment-result-to-claim/2026-12-01_run01/handoff.md) · [论文实验方案](paper/EXPERIMENT_PLAN.md)


## 2026-12-01　六任务同预算基线对照

`claim_supported=partial`，`confidence=high`，`routing=supplement`。六个开发任务各测两个候选。去噪内引导 12/12、五次插值物理优化 12/12、扩散后精化 11/12、裸扩散 0/12。三组使用物理精化的方法在任务层均为 6/6。唯一基线碰撞拒绝对应到去噪内方法的同噪声合格候选。试验支持这批任务的物理精化效果，学习先验的独立优势待独立压力任务测量。当前没有扩训练样本量的直接证据。 [报告](paper/EXPERIMENT_RESULTS_JOINT_PAIR_DEV.md) · [独立评审](paper/review-traces/experiment-result-to-claim/2026-12-01_run02/handoff.md)


## 2026-12-01　24 个冻结测试任务

同批 72 个候选中，完整、五次优化、扩散后精化、纯扩散分别严格通过 42、39、40、0。C 减 B 的候选通过率差为 +1.39 个百分点，A 减 C 为 +2.78 个百分点，两项 95% 任务整簇区间均跨零。物理精化在本套任务上的效果成立。公开标称终点在自由漂浮传播中的偏差与纯扩散误差量级相近，当前维持训练规模并优先核验标称目标构造。 [Test24 报告](paper/EXPERIMENT_RESULTS_JOINT_PAIR_TEST24.md) · [独立评审](paper/review-traces/experiment-result-to-claim/2026-12-01_run03/handoff.md)

## 2026-12-02　FFGD-V2 Test96 正式规划判定

两项预注册优势均为 **no / high**。冻结结果覆盖 96 个任务和 1,728 条候选请求。学习初值后优化 B4 与非学习多模态初值 B2 相差 −20.14 个百分点，95% 区间 [−26.04, −13.89]。去噪内 B5 与扩散后优化 B4 各为 172/288，差值区间 [−3.125, +3.125] 个百分点。17 条未完成硬验收仍列在全请求分母。 [注册报告](artifacts/ffgd/v2/reports/test96.md) · [独立评审与论文交接](paper/review-traces/experiment-result-to-claim/2026-12-02_run01/handoff.md)

同噪声末端诊断中，282 对有双侧测量，216 对进入严格位姿包络，172 对通过所有门。预算子集显示 B5 在 12、24 更新档分别通过 32/48 和 24/48 条候选。论文保留配对末端修正和固定协议下的规划结果，全文论断待提交稿审计。按原登记继续尝试 385 条入选计划、独立重放和应用。 [末端配对](artifacts/ffgd/v2/logs/test96_paired_terminal_correction.json) · [预算复核](artifacts/ffgd/v2/logs/t54_independent_budget_readback.json)

## 2026-12-02　Test96 原生执行和独立重放

独立评审给出 **yes / high**，支持冻结无接触仿真中的执行与重放能力。385 条入选轨迹均完成原生积分、通过末端门并独立全长重放。350 条同一轨迹还通过全部执行门。35 条执行失败中，34 条触发动量门，1 条触发实际加速度门。B5 完整链为 77/96 个任务，入选后的执行通过为 77/85。两个预注册规划优势维持原判定。全文论断审计待提交稿完成后进行。 [重放报告](artifacts/ffgd/v2/executions/test96/replay_report.json) · [独立评审与论文交接](paper/review-traces/experiment-result-to-claim/2026-12-02_run02/handoff.md)
