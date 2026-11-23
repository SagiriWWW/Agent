# 批量验收汇总报告

- 批次 ID: `baseline`
- 批次状态: 失败
- 验收目标: 兼容性验收
- 规则库: `rules.yaml`
- 数据集目录: `datasets`
- 完成进度: 1/1
- 通过: 0；需复核: 0；失败: 1
- 规则稳定性分析: `/batches/baseline/rule-analysis`
- 数据适配审查: `/batches/baseline/dataset-adaptation`
- 映射复核辅助: `/batches/baseline/schema-mapping-review`
- 人工复核意见: `/batches/baseline/review-decisions`
- 映射回归验证: `/batches/baseline/mapping-regression`
- 泛化门禁汇总: `/batches/baseline/generalization-readiness`

## 批量结论
- 当前批次已形成可复核结果，但仍存在需复核或失败数据集。

## 数据适配汇总
- 适配证据覆盖: 1/1 个已完成数据集。
- 可直接执行规则合计: 1；需映射确认: 0；不适用: 0；需复核/停用: 0。
- 数据集层面: 全部规则直接适配 1 个，存在映射确认 0 个，存在不适用规则 0 个。

## 数据集结果
- `flight.csv`: 失败；规则 1/1 可执行，命中 1 条，关联规则 2 条，Schema 复核项 0；适配 1/1 可直接执行，需映射 0，不适用 0；报告: `/runs/example`

## 规则稳定性线索
- `R001` 温度: 在 1 个数据集中进入命中 Top，最高命中率 50.0%。

## 后续复核建议
- 对高频命中规则检查阈值是否过宽，尤其是电池余量、电压和垂直速度类规则。
- 对需复核数据集先查看单次规则校验页，再决定是否调整规则库或数据口径。
- FP-growth 结果作为共现线索，不应替代专家规则结论。
