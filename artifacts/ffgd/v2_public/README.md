# FFGD-V2 发布快照

FFGD-V2 为自由漂浮刚柔双臂生成联合轨迹。训练数据为同一公开任务保留多条可行运动，采样循环内用自由漂浮动力学、末端世界系位姿、净空和执行器约束精化候选。独立数值验收通过的候选才可进入力矩仿真。

## Test96 结果

96 个冻结任务各使用 3 个配对种子，六种方法共登记 1,728 个候选请求。裸扩散有 5/288 个候选进入近似位姿范围。去噪内引导有 172/288 个候选通过严格规划验收，覆盖 85/96 个任务。对应的非学习多模态初值方法通过 230/288，扩散后精化通过 172/288，两项预注册优势均未达到。

385 条入选计划均完成独立全长重放，350 条同时通过原生执行验收。去噪内方法完成 77 条从规划、原生执行到重放均通过的仿真链。刚柔双臂协同示例通过完整验收。刚性臂接近和连续体七航点示例的候选均未通过规划验收。实验范围为无接触仿真。

- [正式规划统计](test96_planning.json) · [规划审计](test96_planning_audit.json) · [同噪声末端诊断](test96_terminal_pairs.json) · [预算读回](test96_budget_readback.json)
- [执行与重放统计](test96_replay.json) · [独立读回](test96_native_readback.json) · [协同仿真视频](cooperative_native_motion.mp4)
- [23 页论文草稿](FFGD_V2_Draft.pdf) · [LaTeX 源码](../../../paper/main.tex)

## 模型与公开输入

- [主模型 EMA 检查点](model/best.pt) · [检查点身份与 SHA-256](model/best.identity.json)
- [96 项 Test96 公开输入](test96_public_tasks.zip)。压缩包内含公开任务、初始状态以及记录配对种子和各文件 SHA-256 的 `manifest.json`。
- [复现入口](../../../docs/ffgd/V2_CAMPAIGN.md) · [实测 Python 依赖版本](runtime_requirements.txt)

[完成状态](../../../status.md) 中的原始收据路径对应本地实验归档。完整训练数据、离线见证、逐候选运行记录及全长原生状态序列保存在该归档中。运行已冻结的 `--resume` 流程需要原归档。使用 TeX Live 和 `latexmk` 可从检出文件编译论文。在仓库根目录运行 `cd paper`，再执行 `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`。
