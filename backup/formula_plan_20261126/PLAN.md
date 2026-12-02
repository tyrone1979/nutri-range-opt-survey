---
name: SWEVO 投稿计划
overview: 冲 SWEVO：4019 仍 8:2 划分；因算力硬约束，公式标签在分层子样上跑（非 3215×R=5 全量）。可解释公式+基线+SHAP；holdout/同族/异域分报。已停不可行的全量标签方案。
todos:
  - id: fix-count
    content: ever_hit/final_hit 已统一，训练标签沿用
    status: completed
  - id: theory-inversion
    content: 倒置等保留 Discussion 机制旁证（非主选择器）
    status: completed
  - id: algo-four-families
    content: 四类表已写入 algo_four_families.json
    status: completed
  - id: positioning
    content: 写死 EC 主张与相关工作锚点（实例选择/景观/MOEA 机制族，非套壳 ML）
    status: pending
  - id: baselines
    content: baselines.json 已预注册（majority/best_rep/rule_m_band）
    status: completed
  - id: split-4019
    content: split_4019.json 已写（3215/804）
    status: completed
  - id: features
    content: features.json 已预注册
    status: completed
  - id: label-protocol
    content: label_protocol.json 已预注册
    status: completed
  - id: label-pool
    content: 预注册分层标签池：train_fit=800 R=5；holdout_eval=200 R=30；写入 label_pool.json
    status: completed
  - id: train-runs
    content: 冒烟40×4×R=3→label_pool train800×4×R=5→holdout200×4×R=30
    status: in_progress
  - id: fit-formula
    content: train 上多项 logistic/稀疏线性；只在 train CV 调参
    status: pending
  - id: shap-explain
    content: GBDT+SHAP（summary/dependence/实例）；与公式系数对照；SHAP 不用 test 调叙事
    status: pending
  - id: eval-holdout
    content: 食物 20%：公式 vs 基线准确率+校准+CI
    status: pending
  - id: eval-same-family
    content: 同族未训算法迁移；判别规则预注册
    status: pending
  - id: eval-transfer
    content: Spotify/车辆/背包；箱子规则预注册
    status: pending
  - id: stats
    content: 三层分报；McNemar/bootstrap CI；禁止 test 调公式
    status: pending
  - id: selector-predict
    content: choose_algorithm=公式预测；基线同入口可开关
    status: pending
  - id: freeze
    content: 冻结划分/特征/标签协议/公式/基线/SHAP
    status: pending
  - id: write
    content: 重写 main.tex；article-check
    status: pending
  - id: hard-constraint
    content: 可选附录：软/硬约束开关作特征或对照
    status: pending
  - id: w-sensitivity
    content: 可选附录：w 敏感性
    status: pending
isProject: false
---

# SWEVO 投稿计划（公式选择 + SHAP + 基线）

## 期刊与一句话主张

- 目标刊：*Swarm and Evolutionary Computation*（SCIE + EI，IF 9.6，JCR Q1）。
- **主张**：在真实饮食箱子上，用**跑前可算特征**拟合可解释公式，预测四类进化/构造机制中哪一类更优；SHAP 解释驱动因素；在食物 holdout、同族算法、异域子集问题上验证，并相对选择基线显示增益。
- **EC 定位（必写进 Introduction）**：贡献是**面向约束组合/子集选择的实例级 MOEA 机制选择**，不是通用表格上的黑盒分类。四类对应支配前沿 / 参考分解 / 可行偏向模因 / 构造修复；倒置与软罚理论仅作 Discussion 机制对照。

## 够投 SWEVO 的硬条件（本计划已纳入）

| 条件 | 计划落点 |
|------|----------|
| EC 机制叙事 | 四类族 + 可选倒置旁证；相关工作锚 AS / landscape / MOEA |
| ≥3 选择基线 | 恒选多数类、恒选 train 最强代表、简单规则（m 或带宽阈值） |
| 预注册 | 划分、特征、标签 lex、R、基线、异域箱子规则 |
| 主验证 R=30 | holdout 与异域主表 |
| SHAP 服务公式 | summary + dependence + 实例；对照系数；不用 test 改公式 |
| 旧数据边界 | E1–E3 等不进 4019 主训练标签 |

## 四类算法（已冻结文件）

见 [results/prereg/algo_four_families.json](results/prereg/algo_four_families.json)。

| 类 | 机制 | 训练代表 | 同族迁移 |
|----|------|----------|----------|
| A | 支配/指标前沿 | NSGA2 | **SPEA2、SMSEMOA**（不要 NSGA3；AGEMOEA 文中可提不跑） |
| B | 参考/分解 | RVEA | MOEAD |
| C | 可行偏向/模因 | MA | CTAEA |
| D | 构造基线 | RandomRepair | **Greedy**（Random 不跑） |

- **BMOEA、ACMO-Diet、AGEMOEA**：文中可提，不跑实验。  
- **A 类**：去掉 NSGA3；保留 SPEA2；AGEMOEA/SMSEMOA 二选一保留 **SMSEMOA**。  
- **D 类**：Random/Greedy 只留 **Greedy**。

## 标签协议（预注册，待写入 `label_protocol.json`）

- 每个 train/holdout 实例跑四类代表，预算 1e5 eval。
- 每算法重复均值：`ever_hit`、`final_hit`、`final_fsc`（或 ratio）。
- **最优类（主标签）**：四代表上按字典序最大化 `(ever_hit, final_hit, final_fsc)`；若仍平局 → 预注册打破（优先类 C，否则类编号稳定序 A<B<C<D 中已并列者取列在前的… **冻结时写死一条**）。
- 辅标签（附录）：各类 ever_hit 概率回归。

## 数据划分（已定）

- 4019 target，`L<U`，`k∈[5,30]`。
- **8:2（不用 7:3）** → 已写 [results/prereg/split_4019.json](results/prereg/split_4019.json)（train 3215 / test 804）。
- 拟合与调参**仅用 train 侧标签池**；test 侧标签池只评一次。

## 算力急停与标签池（2026-11-24，不利于投稿则已改计划）

按 E1 全量 NHANES 中位 runtime≈50–120s/run 估算：

| 方案 | runs | ~20 workers |
|------|------|-------------|
| train 3215×4×R=5 | 64300 | **~100h+** → **不可行** |
| holdout 804×4×R=30 | 96480 | **~160h+** → **不可行** |
| **train_fit 800×4×R=5** | 16000 | ~25–35h → 可行 |
| **holdout_eval 200×4×R=30** | 24000 | ~35–45h → 可行 |
| 冒烟 40×4×R=3 | 480 | ~1h → 先行 |

**已定**：4019 划分仍作总体；**打标签只在分层子样** `label_pool.json`：

- `train_fit_idx`：从 train 再分层抽 **800**（种子写死）  
- `holdout_eval_idx`：从 test 再分层抽 **200**  
- 文中写清：选择器在「标注池」上训练/测试，4019 为候选总体与特征分布来源  

同族/异域另用小套件（预注册格数，建议每域 ≤30 实例），避免再爆算力。

## 特征 / 标签 / 基线（已落盘）

- [results/prereg/features.json](results/prereg/features.json)  
- [results/prereg/label_protocol.json](results/prereg/label_protocol.json)  
- [results/prereg/baselines.json](results/prereg/baselines.json)（majority / best_rep / rule_m_band）

## 拟合与 SHAP

- **主模型**：多项 logistic / 稀疏线性。  
- **SHAP**：同特征 GBDT；在 train_fit 上算；对照公式系数。  
- 禁止用 holdout/异域改公式主形式。

## 验证三层（分开报）

1. **holdout_eval 200**，R=30：公式 vs 三基线 + CI  
2. **同族**：SPEA2/SMSEMOA、MOEAD、CTAEA、Greedy（小套件）  
3. **异域**：Spotify / 车辆 / 背包（≤30 实例/域，规则预注册）  

## 重复数 R

| 阶段 | R |
|------|---|
| 冒烟 40 | 3 |
| train_fit 800 | 5 |
| holdout_eval 200 / 异域主表 | 30 |

## 下一步（按序）

1. 写 `label_pool.json`（800/200 分层）  
2. 实现 `run_family_labels.py`；冒烟 40×4×R=3  
3. train_fit → 公式+基线 → SHAP  
4. holdout_eval / 同族 / 异域 → 统计 → 写稿  

## 不做的事

- **不对 3215 train 或 804 test 做全量×R 标签**（算力上无法支撑投稿周期）  
- 7:3；证书全量慢搜主线；无基线只报公式准确率  
- 旧 12-target 冒充主训练；L=U / c·μ；看 test 改公式  
- **不跑** NSGA3、AGEMOEA、BMOEA、ACMO-Diet、Random  
