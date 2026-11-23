# 批量验收汇总报告

- 批次 ID: `baseline`
- 批次状态: 运行中
- 验收目标: 兼容性验收
- 规则库: `rules.yaml`
- 数据集目录: `datasets`
- 完成进度: 0/1
- 通过: 0；需复核: 0；失败: 0
- 规则稳定性分析: `/batches/baseline/rule-analysis`
- 数据适配审查: `/batches/baseline/dataset-adaptation`
- 映射复核辅助: `/batches/baseline/schema-mapping-review`
- 人工复核意见: `/batches/baseline/review-decisions`
- 映射回归验证: `/batches/baseline/mapping-regression`
- 泛化门禁汇总: `/batches/baseline/generalization-readiness`

## 批量结论
- 当前批次尚未产生数据集结果。

## 数据适配汇总
- 当前批次尚未产生数据适配结果。

## 数据集结果

## 规则稳定性线索
- 暂无可汇总的规则命中线索。

## 后续复核建议
- 对高频命中规则检查阈值是否过宽，尤其是电池余量、电压和垂直速度类规则。
- 对需复核数据集先查看单次规则校验页，再决定是否调整规则库或数据口径。
- FP-growth 结果作为共现线索，不应替代专家规则结论。
