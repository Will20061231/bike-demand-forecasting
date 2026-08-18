# 共享单车下一小时需求预测：项目计划

## 1. 选题结论

目标是在已知目标小时的日历信息、天气预报，以及截至上一小时的真实租车量时，预测该小时的总租车量，并给出 90% 预测区间。

选择本项目的原因：

1. 官方数据无需账号即可下载，规模小而完整，适合在普通电脑上复现。
2. 问题同时包含趋势、季节性、周期性、天气影响和序列依赖，能形成有意义的模型迭代。
3. 可采用严格的时间顺序评估，清楚展示随机切分导致的乐观偏差和标签泄漏风险。
4. 最终结果可以封装成 CLI 与 HTTP API，而不只是停留在 Notebook。

## 2. 数据与开放资源

- UCI 数据页：https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- 数据 DOI：https://doi.org/10.24432/C5W894
- 官方 ZIP：https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip
- 数据许可：CC BY 4.0
- scikit-learn 滞后特征官方示例：https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html
- scikit-learn 周期特征官方示例：https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
- HistGradientBoostingRegressor 文档：https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html
- FastAPI 手动部署指南：https://fastapi.tiangolo.com/deployment/manually/

本项目下载到的官方 ZIP SHA-256：

```text
B70182D0D0508E9ABBB79306CE5C0CEC34869000F8220175AC83D11DBE845401
```

UCI 网页当前显示 17,389 个实例，但下载归档中的 `hour.csv` 实际有 17,379 行。本项目以可校验的原始文件为准，并在审计报告中保留该差异。

## 3. 防泄漏约束

- `casual` 与 `registered` 永远不得进入模型，因为两者之和就是目标 `cnt`。
- 滞后特征必须按真实时间戳连接，不按“上一行”近似；原数据完整小时轴缺少 165 个小时。
- 任意目标派生特征必须至少滞后一小时。
- 最后 60 天只在模型选择和配置冻结后用于最终测试。
- 开发集采用 expanding-window 时间序列交叉验证，不允许随机打乱。

## 4. 实验阶梯

1. 数据合同、来源哈希、时间连续性和目标恒等式审计。
2. `lag_1`、`lag_24`、`lag_168` 与加权季节朴素基线。
3. 日历、周期、天气与安全滞后特征上的线性 Ridge 基线。
4. HistGradientBoosting 点预测模型与有限参数搜索。
5. 5% / 95% 分位数模型，构造 90% 预测区间。
6. 特征消融、分小时/工作日/天气误差、置换重要性和典型失败案例。
7. 保存模型、元数据、版本、测试预测与图表；实现 CLI 与 FastAPI。
8. 单元测试、重载一致性、接口冒烟测试和从零复现。

## 5. 验收口径

硬性要求：

- 所有测试通过，且存在专门的无未来信息测试。
- 最终测试 MAE 显著优于最强朴素基线，目标至少改善 20%。
- 所有预测非负；RMSLE 可计算；模型保存重载后预测一致。
- 预测区间给出覆盖率和平均宽度，不只展示好看的样例。
- 报告中的数字全部来自 `outputs/metrics.json` 等真实产物。
- 一条命令可完成数据下载、审计、训练、评估和报告产物生成。

主要指标为 MAE、RMSE、RMSLE 和 WAPE。目标可能接近零，因此不把 MAPE 作为主指标。

## 6. 适用范围

这是基于 2011–2012 年华盛顿 Capital Bikeshare 数据的教学与工程示范。当前小时天气在训练数据中是实测值；部署时应由同口径天气预报提供。模型不能直接声称适用于其他城市、价格体系或多年后的出行模式，除非重新采集数据、监控漂移并训练验证。
