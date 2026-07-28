# Predicting Student Health Risk

这是 Kaggle Playground Series S6E7 的三分类任务，目标是根据学生的生活习惯和健康相关特征，预测：

- `at-risk`
- `fit`
- `unhealthy`

比赛评价指标是 **balanced accuracy**，也就是三类 recall 的平均值。因此，这个任务不能只追普通 accuracy。由于训练集中 `at-risk` 占比约 86%，如果模型只偏向多数类，普通准确率可能很高，但 balanced accuracy 会很差。

## 数据说明

数据位于 `data/` 目录：

- `data/train.csv`：训练集，包含 `health_condition` 标签
- `data/test.csv`：测试集，不包含标签
- `data/sample_submission.csv`：提交格式示例

主要特征包括：

- 数值特征：`sleep_duration`、`heart_rate`、`bmi`、`calorie_expenditure`、`step_count`、`exercise_duration`、`water_intake`
- 类别特征：`diet_type`、`stress_level`、`sleep_quality`、`physical_activity_level`、`smoking_alcohol`、`gender`

数据存在缺失值，并且类别分布明显不均衡。

## 文件说明

### 原始说明

- `instructions.md`

  赛题原始说明，包含评价指标和提交文件格式。

### 我们自己的主流程

- `code.ipynb`

  最早的实验 notebook。主要内容包括数据读取、缺失值处理、特征工程、CatBoost baseline、诊断分析、权重实验和参数实验。

- `student_health_risk_catboost.py`

  `code.ipynb` 中 CatBoost 主流程整理成的脚本版本。使用 CatBoost、5-fold CV、class weight，最后生成 `submission.csv`。

### HGBC + TargetEncoder 路线

- `hgbc_target_encoding_prior_correction.ipynb`

  新开的 notebook，用于尝试 `HistGradientBoostingClassifier + TargetEncoder + prior correction` 路线。

- `hgbc_target_encoding_prior_correction.py`

  上面 notebook 的脚本版。核心是：

  - 使用 `HistGradientBoostingClassifier`
  - 对数值列做 multiclass `TargetEncoder`
  - 添加少量类别交互特征
  - 不使用 class weight
  - 预测阶段用类别先验做 prior correction

- `hgbc_target_encoding_alpha_search.py`

  在 HGBC 路线基础上加入 `alpha` 搜索。普通 prior correction 是：

  ```python
  proba / class_prior
  ```

  这个版本扩展为：

  ```python
  proba / (class_prior ** alpha)
  ```

  然后在 OOF 上搜索最优 `alpha`，最后用最佳 `alpha` 生成 `submission.csv`。这个版本实际提交后比 CatBoost 有提升。

- `hgbc_target_encoding_final_optimization.py`

  基于 HGBC + alpha search 的最后优化尝试版。主要改动：

  - 增加 seed 数量
  - 更细的 alpha 搜索
  - 增加更多类别交互
  - train/test 联合类别编码，避免类别编码错位
  - 输出 `alpha_search_results.csv` 和 `submission.csv`

### 最终融合尝试

- `prior_corrected_model_blend_final.py`

  最后一版“碰碰运气”的融合脚本。思路是训练多个不使用 class weight 的模型，让它们都输出原始概率，然后在 OOF 上搜索融合权重和 `alpha`。

  包含模型：

  - HGBC + TargetEncoder
  - unweighted LightGBM
  - unweighted CatBoost

  最终会输出：

  - `submission.csv`
  - `blend_search_results.csv`

  如果时间不够，可以在文件顶部设置：

  ```python
  USE_CATBOOST = False
  ```

  这样只跑 HGBC + LightGBM 融合。

### 参考/外部 notebook

- `predicting-student-health-risk-public-lb-0-95.ipynb`

  公开 notebook，主要启发是 HGBC + TargetEncoder + prior correction。它证明了不一定要靠 class weight，也可以通过预测阶段修正决策边界来优化 balanced accuracy。

- `predicting-student-health-risk-0-95968.ipynb`

  公开 notebook，重点思路是 unweighted LightGBM / CatBoost 概率输出，再做 prior correction 和概率融合。

- `student-health-signal-engine.ipynb`

  公开 notebook，但它不是纯训练模型，而是读取多个高分 submission，做多数投票和少量高置信样本修正。它更像 submission 仲裁/融合，不是完整可复现的单模型训练方案。

- `student_health_risk_public_ensemble.py`

  一个 submission 集成脚本。它读取多个已有高分提交，做多数投票，并手动 override 一批测试集 id。这个文件依赖外部 submission，不是从 train.csv 训练模型。

## 方法演进

### 1. CatBoost baseline

一开始根据数据类型选择了 CatBoost，因为它适合：

- 表格数据
- 类别特征
- 缺失值
- 类别不均衡问题

我们做了：

- 数值列中位数填充
- 缺失指示器
- 类别列填充 `Missing`
- 一些健康行为相关的交互特征
- CatBoost class weight
- 5-fold Stratified CV

CatBoost 取得了约 `0.9495` 的 Kaggle 分数，是一个不错的 baseline。

### 2. 权重和参数实验

因为 balanced accuracy 关注三类 recall，我们尝试调整 class weight。结果发现：

- 减轻少数类权重会提高 `at-risk` recall
- 但会明显降低 `fit` 和 `unhealthy` recall
- 总体 balanced accuracy 下降

因此，CatBoost 的逆频率 class weight 基本是合理的。

随后尝试了少量参数，例如 `depth=7/8/9`、`l2_leaf_reg`、`learning_rate` 等，但提升很小，说明单纯继续调 CatBoost 的收益有限。

### 3. prior correction 思路

后面参考公开 notebook，发现一个更重要的思路：

不要在训练阶段强行使用 class weight，而是让模型学习自然分布下的概率，然后在预测阶段根据 balanced accuracy 的目标修正决策边界。

核心公式：

```python
pred = argmax(proba / class_prior)
```

进一步扩展为：

```python
pred = argmax(proba / (class_prior ** alpha))
```

这里的 `alpha` 控制先验修正强度。

这个思路在 HGBC + TargetEncoder 上效果明显，提交分数超过了 CatBoost。

### 4. HGBC + TargetEncoder

HGBC 路线的核心是：

- 对类别特征做编码
- 增加少量类别交互特征
- 对数值列做 multiclass TargetEncoder
- 使用 sklearn 的 `HistGradientBoostingClassifier`
- 多 seed 平均降低方差
- 最后做 prior correction 和 alpha search

这条路线的关键不是模型多复杂，而是它和比赛指标更匹配。

### 5. 最终融合思路

最后我们尝试把思路扩展到多模型：

```python
blend_proba = w1 * hgbc_proba + w2 * lgbm_proba + w3 * catboost_proba
pred = argmax(blend_proba / (class_prior ** alpha))
```

这样做的原因是：

- HGBC、LightGBM、CatBoost 的错误模式可能不同
- 不使用 class weight 时，概率更适合融合
- 在 OOF 上搜索权重和 alpha，可以避免完全靠手猜

## 最终思路总结

这个比赛最重要的不是模型堆得多复杂，而是理解评价指标。

因为指标是 balanced accuracy，所以核心问题是：

> 如何让三个类别的 recall 都尽量高？

一开始用 class weight 是自然选择，但后面发现更好的方向是：

1. 让模型学习自然分布下的概率
2. 不在训练阶段过度扭曲类别分布
3. 在预测阶段用 prior correction 调整决策边界
4. 用 OOF 搜索最合适的修正强度 `alpha`
5. 如果多个模型概率质量都不错，再做概率级融合

最终，`hgbc_target_encoding_alpha_search.py` 是比较稳的主力版本；`prior_corrected_model_blend_final.py` 是最后冲分的融合尝试版。