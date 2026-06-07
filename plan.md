# 查询规模估算大作业完整落地计划

## Summary
- 目标：冲 Kaggle 分数，同时保证实验可复现、报告好解释。
- 核心路线：解析 SQL 查询结构，构造统计与结构特征，预测 `log1p(Cardinality)`，主力使用 LightGBM/XGBoost，最后做多 seed/多模型 log-space ensemble。
- 验证策略：主验证使用按 `log1p(Cardinality)` 分箱的 `StratifiedKFold`；压力验证使用按 query template 的 `GroupKFold`，用于检测模板记忆和模板外泛化风险。

## Project Structure
- 建议目录：
```text
src/
  build_features.py
  run_experiment.py
  ensemble.py
  make_submission.py
  metrics.py
  parsing.py
  validation.py
configs/
features/
outputs/
submissions/
reports/
```
- 特征缓存按版本管理：
```text
features/
  v001_base/
    train.parquet
    test.parquet
    feature_manifest.json
  v002_stats/
    train.parquet
    test.parquet
    feature_manifest.json
```
- `build_features.py` 负责 SQL 解析、特征构造和落盘。
- `run_experiment.py` 只读取已缓存特征，不重复解析 SQL。
- 每个 `feature_manifest.json` 保存特征版本、输入文件 hash、特征列名、缺失处理、是否使用标签、生成时间和代码版本摘要。

## Implementation Plan
- 数据解析：
  - 解析 `Tables`、`Join Conditions`、`Predicates`。
  - 生成表别名、join 边、谓词三元组、query template。
  - 读取 `column_min_max_vals.csv`，代码中将其 `cardinality` 重命名为 `col_total_count`，避免和目标 `Cardinality` 混淆；`num_unique_values` 作为 NDV 使用。
- 特征工程：
  - `v001_base`：表数、join 数、predicate 数、操作符计数、单表/多表标记、表/列/join/predicate 出现特征。
  - `v002_stats`：加入列统计特征，包括 `col_total_count`、NDV、min/max、谓词值归一化、等值/范围选择率估计。
  - 后续版本：加入 query template 频次、join 图签名、粗略基数估计、交叉特征和安全的 target encoding。
  - 只基于输入字段的频次/计数编码可以在 train/test 合并后统一计算，但不得使用测试标签，且必须保证 train/test 处理一致。
- 验证与训练：
  - 主验证：按 `log1p(Cardinality)` 分箱做 `StratifiedKFold`，用于模型排序和调参。
  - 压力验证：按 query template 做 `GroupKFold`，作为模板外风险探针。
  - 训练目标统一为 `log1p(Cardinality)`，预测后用 `expm1` 还原。
  - 本地 Q-error 使用官方公式 `max(pred / true, true / pred)`；预测值先裁剪到 `>= 1`，不使用 `+1` 版本。
- 模型顺序：
  - 先搭端到端流水线和 sklearn baseline。
  - 再训练 LightGBM 基线。
  - 然后迭代 SQL/统计特征版本。
  - 最后做 Optuna 调参和 ensemble。
- 调参与集成：
  - 每个稳定特征版本最多做 30-80 次 Optuna trials，只基于本地 CV，不根据 Public LB 调参。
  - 保留多个强配置和多个 seed。
  - 对不同 seed、不同模型、不同稳定特征版本的 log 空间预测做平均或加权平均。
  - 生成 submission 前统一处理 `NaN/inf/<=0`，裁剪到 `>= 1` 并转为正整数。

## Experiment Discipline
- 每个 run 自动保存：`config.yaml`、`metrics.json`、`oof.csv`、`test_pred.csv`、`submission.csv`、`feature_importance.csv`、`feature_columns.json`、`folds.csv`、`env.json`、`notes.md`。
- 任何使用目标标签 `Cardinality` 的 target encoding 必须在 CV fold 内生成。
- Optuna 只基于本地 CV；Public LB 只用于少量稳定性确认，不能反向指导调参。
- 若主验证和 GroupKFold 冲突，优先选择主验证强、GroupKFold 不崩、Public LB 少量确认稳定的方案。
- Kaggle 每天只提交少量候选，记录 run_id、CV、GroupKFold、LB 分数和配置说明。

## Test Plan
- 解析检查：空 join、单表查询、多谓词查询、三表 join 都能正确解析。
- 特征检查：train/test 特征列一致，无 NaN/inf，所有模型输入为数值型。
- 指标检查：用手工样例验证官方 Q-error，确认预测裁剪逻辑正确。
- 泄漏检查：target encoding 只在 fold 内拟合，验证 fold 和 test 只能 transform。
- 提交检查：`submission.csv` 只有 `Id,Cardinality` 两列，5,000 行，顺序与 `sample_submission.csv` 一致。
- 复现检查：任一实验可通过保存的 config、folds、seed、feature columns 和依赖版本重新生成指标一致的结果。

## Report Plan
- 报告内容：任务理解、数据解析、特征设计、验证策略、模型与调参、实验结果、误差分析。
- GroupKFold 在报告中解释为“压力验证”，不是最终分数估计。
- 误差分析重点看高 Q-error 样本：超大基数、低基数、罕见模板、复杂 join、多谓词组合。
- AI 工具使用说明单独列出，说明用于代码辅助、实验组织、结果检查和人工复核。

## Assumptions
- 允许安装 LightGBM、XGBoost、Optuna。
- Kaggle 提交由人手动确认，不做自动提交。
- 最终压缩包包含实验报告、源码、最佳 Kaggle submission，以及必要运行说明。
在 make_submission.py 或提交逻辑里明确：
pred_log = np.nan_to_num(pred_log, nan=0.0, neginf=0.0, posinf=np.log1p(max_train_cardinality))
pred = np.expm1(pred_log)
pred = np.clip(pred, 1, None)
pred = np.rint(pred).astype(int)
也就是不只处理 pred <= 0，还要处理 pred_log 的 NaN/inf。

在 feature_manifest.json 里加 data_shape 和 target_summary，例如 train/test 行数、标签 min/max/median。这对报告和排查“读错文件/列错位”很有用。
其他没问题。
执行时建议顺序是：

先建 PROJECT_CONTEXT.md 和目录结构。
写 parsing.py、metrics.py、validation.py。
写 build_features.py 生成 v001_base。
用 sklearn baseline 跑通 run_experiment.py。
再上 LightGBM/XGBoost 和后续特征版本。