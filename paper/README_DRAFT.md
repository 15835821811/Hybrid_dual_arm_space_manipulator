# FFGD 英文论文初稿

本目录交付论文框架、完整英文初稿、可编译 LaTeX、原始结果生成的图表和评审记录。正文使用 AA-D-26-00323 的 Elsevier `preprint,12pt` 版式，左右边距 1.5 cm、上下边距 2 cm。作者栏暂为 Anonymous authors。

论文题目：**FFGD: Multimodal Motion Priors with Physics-Guided Diffusion for Free-Floating Hybrid Dual-Arm Robots**。

## 阅读入口

- `FFGD_English_Draft.pdf`：完整英文初稿，含摘要、7 节正文、附录及 10 篇参考文献。
- `PAPER_PLAN.md`：问题定义、贡献与证据对应表、章节蓝图、图表计划和论文交付顺序。
- `main.tex`：LaTeX 主入口；`drafts/` 是逐节完整 Markdown，`sections/` 是对应 LaTeX。
- `figures/`：4 张矢量图及 PNG 预览、3 张结果/配置表、算法框和数据来源记录。
- `review-traces/paper-plan/` 与 `review-traces/paper-write/`：框架和完整初稿评审及修改说明。

## 以最终论文为基准的下一步

| 顺序 | 工作 | 对应论文产出 | 完成标准 |
|---|---|---|---|
| 1 | 完成已经启动的 TEST24 四方法对照 | 独立测试主表、分层成功率、首解时间图 | 24 任务 × 3 种子 × 4 方法的预定分母完整；使用冻结的配对分析 |
| 2 | 原生执行与重放测试集预定子集 | 正式测试的实际末端误差、净空、力矩图 | 计划身份与执行一致；记录每次执行及失败 |
| 3 | 按主结果补一个决定性消融 | 解释核心机制的归因图/表 | 若主张多模态训练收益，做等预算单模态与五模态对比；若主张耦合收益，做明确的耦合消融 |
| 4 | 同一规划器完成捕获定位与七航点应用 | 两个应用小节、空间轨迹与执行图 | 只改变公开任务输入，保留统一规划与执行链 |
| 5 | 冻结正文、图表、引用与交付包 | 最终论文与可复现附件 | 每个结论对应完整实验；作者、单位等信息由实际作者补齐 |

目前已完成的六任务实验构成初稿的实证部分：完整 FFGD 12/12、解析初始化优化 12/12、扩散后精化 11/12、纯扩散 0/12。六条入选 FFGD 轨迹均完成原生力矩执行与重放。TEST24 的独立主结果在其完整分析产出后替换正文主对照范围；现有六任务保留为机制分析。数据扩量由纯生成的覆盖情况决定，可按 1,024 → 4,096 → 16,384 端点族逐级比较。

## 两篇参考与模板的使用

`PccDiffuser` 用于多解整路径生成、连续体任务表达和去噪运动学引导的讨论。`Manuscript R1-clean.pdf` 是 Zhang 等人的 actuator-aware diffusion 论文，用于同端点多路径数据构造和多空间引导的讨论。当前方法的重点是全轨迹动量耦合、可修正的名义终点及物理更新在去噪状态间的传递。

Zhang 等人的正式出版元数据为 *Robotics and Autonomous Systems*, 207, 105754，期刊卷期年份为 **2027**，DOI 为 `10.1016/j.robot.2026.105754`。该信息已经按出版社和 Crossref 核验，参考文献中的年份依正式卷期。

AA-D-26-00323 仅提供 LaTeX 排版配置。其研究内容、作者信息、资金声明和结果没有进入本稿。`sources/` 保存参考文献元数据、输入来源身份和核验记录。

## 编译和更新

在本目录执行：

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

修改 `drafts/*.md` 后，用 Python 执行 `build_manuscript.py`，再运行上述编译命令。该转换器保留文稿中的数学公式和引用，生成逐节 TeX 与参考文献。图表可在原仓库根目录执行 `python paper/build_figures.py` 重建；需要原始 `artifacts/ffgd/` 结果及 NumPy、Matplotlib。源文件包已经包含全部图表 PDF，直接编译不需要重跑实验或重新绘图。

`experiment_configs/` 保存本稿使用的配置副本，其资产/权重路径仍按原项目解析。`figures/provenance.json` 给出数据文件及哈希。`check_draft.py` 同样在原仓库中运行，以比对原始实验记录。PDF 检查、引用一致性和评审修订见 `DRAFT_QA.md`。
