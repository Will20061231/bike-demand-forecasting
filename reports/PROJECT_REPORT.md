# 共享单车下一小时需求预测项目报告

## 摘要

本项目围绕“提前一小时预测共享单车总需求”构建了一套从公开数据获取到本地 API 的完整机器学习系统。数据取自 UCI Bike Sharing Dataset，实际小时文件包含 17,379 个观测。项目首先审计了数据来源、时间连续性和目标恒等式，随后按完整小时轴生成日历、天气、精确时间滞后与滚动统计特征，并以严格时间顺序完成基线比较和模型选择。

最终点模型为正则化 Poisson HistGradientBoostingRegressor。时间后置 60 天迭代评估集共 1,436 个真实观测，MAE 为 23.487、RMSE 为 36.827、RMSLE 为 0.2860、R² 为 0.9551、WAPE 为 12.47%。相较最强季节朴素组合基线，MAE 降低 54.1%。独立训练的 5%/95% 分位数模型在开发集滚动折外样本上存在欠覆盖；conformal-style 经验校准后，名义 90% 区间在后置窗口上的覆盖率为 89.55%。校准不读取该窗口标签，但首轮窗口汇总表现曾反馈第二轮方法修订，因此这里不把它包装成从未观察过的确认性测试集。

除模型外，项目还交付了固定环境、数据哈希、命令行工具、FastAPI 服务、可信 artifact 校验、图表、逐小时预测、自动化测试和本报告。

## 1. 选题与目标

工作区已有动物品种识别和人体动作/表情匹配项目，因此本项目刻意选择不同的时间序列回归任务。共享单车需求同时受通勤周期、星期结构、季节、天气和近期需求状态影响，数据规模又足以在普通电脑上快速完成多轮实验，是一个兼具方法含量与工程可落地性的选择。

预测任务定义为：给定目标小时 \(t\) 的日历信息、同口径天气预报，以及截至 \(t-1\) 的真实租车量历史，估计总租车量 \(y_t\)，并给出一个名义覆盖率为 90% 的预测区间。

这是一小时滚动预测，不是一次性递归预测未来 24 小时。测试阶段后续小时使用已经发生并可观测的前一小时真实需求，符合在线滚动更新场景。

## 2. 数据来源与审计

### 2.1 来源

- 数据页：[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- DOI：[10.24432/C5W894](https://doi.org/10.24432/C5W894)
- 作者：Hadi Fanaee-T
- 许可：CC BY 4.0
- 官方 ZIP SHA-256：`b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`

UCI 网页当前写 17,389 个实例，但官方 ZIP 中 `hour.csv` 的实际行数为 17,379。项目不篡改这一差异，以可校验文件为准。

### 2.2 审计结果

| 项目 | 结果 |
|---|---:|
| 原始观测 | 17,379 |
| 时间范围 | 2011-01-01 00:00 至 2012-12-31 23:00 |
| 完整小时轴长度 | 17,544 |
| 缺失小时 | 165 |
| 最大连续缺失 | 36 小时 |
| 重复时间戳 | 0 |
| 原始空值 | 0 |
| 类别/归一化范围/非负计数违规 | 0 |
| `casual + registered != cnt` | 0 |

`cnt` 是目标总需求，而 `casual` 与 `registered` 的和恒等于 `cnt`。若将后两列作为输入，模型无需学习真实规律就能恢复标签，因此二者被列入硬编码禁用列。记录 ID `instant`、原始日期文本 `dteday` 和目标 `cnt` 同样不在模型输入允许名单中。

## 3. 方法

### 3.1 时间对齐与特征

原始数据缺少 165 个小时，不能把 DataFrame 的“上一行”当成“上一小时”。项目先构造从起点到终点的完整小时索引，再按精确时间戳生成：

- 日历：年、月、日、小时、星期、年内日、周末标记；
- 周期编码：小时、星期、年周期的正弦/余弦；
- 天气与运营：季节、节假日、工作日、天气等级、温度、体感温度、湿度、风速；
- 需求滞后：1、2、3、24、48、72、168 小时；
- 滚动统计：此前 24 和 168 小时的均值与标准差。

所有目标派生特征都先执行至少一小时的位移。插入的缺失小时不会伪造目标；HistGradientBoosting 原生处理缺失预测量，Ridge 的中位数填补则只在各训练折内部拟合。

### 3.2 评估协议

最后 60 个日历日被设为时间后置迭代评估集，范围是 2012-11-02 至 2012-12-31，共 1,436 个观测；此前 15,943 个观测构成开发集。当前运行中，后置窗口不参与参数拟合、候选排序或区间校准。不过，首轮观察到该窗口约 79% 的区间覆盖后，项目引入了第二轮经验校准，因此这 60 天不能视为“从未用于方法设计反馈”的确认性测试集。点预测指标仍是有价值的时间外评估，但应结合外层滚动回测或新时期外部数据再做确认。

开发集使用 4 折 timestamp-aware expanding-window。每折覆盖精确的 30 个日历日，训练与验证之间保留精确 1 小时 gap；因原始时间轴有缺口，各折实际观测数为 720、720、720、684。这样不会把删除缺失目标后的“720 行”错误地称为“720 小时”。

时间顺序设计遵循 scikit-learn 的[官方滞后特征示例](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html)：随机切分会把未来状态混入训练，从而产生过于乐观的预测评估。

### 3.3 候选方法

1. 单一滞后基线：上一小时、上一日同小时、上一周同小时。
2. 季节组合基线：固定权重组合 `lag_1`、`lag_24` 和 `lag_168`；若某个精确滞后因原始缺口不可用，则只在剩余可用项上重新归一权重。
3. Ridge：训练折内中位数填补、标准化和 L2 线性回归。
4. HistGradientBoostingRegressor：Poisson 损失，比较默认、300 轮、浅树和更强正则四种配置。

主选择指标是开发集 CV MAE。RMSE 更强调峰值错误，RMSLE 关注相对尺度，WAPE 便于总体业务解释。因需求可能很小，不采用会在接近零处失真的 MAPE 作为主指标。

### 3.4 预测区间

项目分别训练 5% 和 95% 分位数 HistGradientBoosting 模型。开发集滚动折外预测显示原始区间覆盖率为 80.31%，因此计算非一致性分数：

\[
s_i = \max(\hat q_{0.05,i}-y_i,\; y_i-\hat q_{0.95,i},\;0).
\]

在 2,844 个开发集折外样本上取有限样本修正的经验 90% 分位数，得到全局扩张量 10.921。最终下界减去该值、上界加上该值，并裁剪到非负范围。扩张被封装在 artifact 的端点预测器中，因此批量评估、CLI 和 API 使用完全一致的逻辑。

这里必须弱化保证：这些时间序列折外分数相互相关，且最终端点模型在全部开发数据上重新拟合；它既不是“固定模型 + 独立校准块”的标准 split conformal，也没有保留各折模型形成 CV+ 区间。因此本文称其为**时间 OOF conformal-style 经验校准**，只报告实测边际覆盖率，不声称分布无关或严格有限样本覆盖保证。

## 4. 结果

### 4.1 开发集模型选择

| CV 排名 | 候选 | CV MAE | CV MAE 标准差 |
|---:|---|---:|---:|
| 1 | HGB Poisson regularized | **29.566** | 2.563 |
| 2 | HGB Poisson base | 29.745 | 2.400 |
| 3 | HGB Poisson 300 iter | 29.760 | 2.373 |
| 4 | HGB Poisson shallow | 30.009 | 2.976 |
| 5 | Ridge α=0.1 | 51.658 | 4.207 |
| 8 | Seasonal naive blend | 55.089 | 6.295 |

当前运行的候选完全依据开发集 CV MAE 排序；后置窗口没有进入这个数值排序，但其首轮汇总结果曾影响后续区间方法迭代。

### 4.2 时间后置迭代评估集

| 指标 | 最终模型 | 最强朴素基线 | 相对改善 |
|---|---:|---:|---:|
| MAE | **23.4869** | 51.1721 | **54.10%** |
| RMSE | **36.8268** | 79.9406 | **53.93%** |
| RMSLE | **0.2860** | 0.5923 | **51.71%** |
| WAPE | **12.4735%** | 27.1766% | **54.10%** |
| R² | **0.9551** | 0.7883 | — |

![最后两周预测与区间](../outputs/figures/test_forecast.png)

### 4.3 区间质量

| 项目 | 数值 |
|---|---:|
| 名义覆盖率 | 90.00% |
| 原始开发集 OOF 覆盖率 | 80.31% |
| 校准后开发集 OOF 覆盖率 | 90.05% |
| 后置窗口经验覆盖率 | **89.55%** |
| 后置窗口平均宽度 | 115.26 |
| 后置窗口宽度中位数 | 97.29 |

总体经验覆盖率距离名义值约 0.45 个百分点，但条件覆盖并不均匀；高峰小时明显更弱，说明边际全局扩张不能保证每个小时子群的覆盖。这是后续采用冻结的连续校准块、分时段尺度归一化或在线自适应校准的明确方向，不能再利用同一后置窗口反复调宽。

![分小时区间覆盖率](../outputs/figures/interval_coverage.png)

## 5. 解释与误差分析

置换重要性显示，上一小时需求是最关键变量；将其打乱会使 MAE 增加约 105.6。随后是小时周期、原始小时、工作日、上一周同小时、上一日同小时。天气等级和温度有增益，但明显弱于近期状态与通勤周期。

![置换重要性](../outputs/figures/permutation_importance.png)

误差具有明显异方差：低需求时绝对误差集中，高需求时残差范围扩大。后置窗口 MAE 最高的时段是 17 时（59.58）、8 时（50.85）和 18 时（43.98），与通勤峰值吻合。模型总体拟合良好，但对峰值上升速度和特殊日事件仍可能低估。

![残差诊断](../outputs/figures/residual_diagnostics.png)

### 5.1 冻结后的消融与缺失输入压测

为避免再次用后置窗口调参，以下实验被明确标记为 `frozen_post_selection_diagnostics`：主模型和特征方案不再据此回选，消融模型只在开发集重训，后置窗口只用于诊断。

| 诊断 | MAE | 相对完整模型变化 |
|---|---:|---:|
| 完整 32 特征 | 23.487 | — |
| 去除 1/2/3 小时近期滞后后重训 | 33.680 | +43.4% |
| 去除全部历史特征后重训 | 37.044 | +57.7% |
| 冻结模型输入中仅 `lag_1` 置空 | 155.909 | +563.8% |
| 冻结模型全部历史输入置空 | 169.909 | +623.4% |
| 冻结模型全部天气输入置空 | 30.370 | +29.3% |

这证明模型的核心不是天气，而是及时、正确对齐的近期需求历史。API 因此要求请求至少包含 `t-1` 观测，不再对全部历史缺失的明显 OOD 输入静默返回 200。

去除天气并重新训练的诊断模型 MAE 低 3.4%，但 RMSLE 高 2.2%。这是查看后置窗口后的混合信号，不能据此回头替换已选模型；同时，当前评估使用目标小时实测天气，属于 oracle-weather 近似，真实天气预报误差需要另行评估。

![消融与缺失输入鲁棒性](../outputs/figures/ablation_robustness.png)

## 6. 工程实现与验证

交付内容包括：

- 数据下载、固定 SHA-256、先校验后落盘和防路径穿越的安全解压；
- 批量训练与在线推理共用特征代码，避免 training-serving skew；
- 包含 schema、严格特征签名、三个模型、配置、版本、范围、指标、数据哈希和源码 manifest 哈希的 joblib artifact；
- `download`、`audit`、`train`、`predict`、`serve` CLI；
- FastAPI `/health` 和 `/predict`；
- 时间戳、天气范围、历史唯一性、未来历史拒绝和 `t-1` 必需观测等 Pydantic 校验；
- 数据合同、显式时间缺口、类别/范围、无未来信息、日历时间切分、训练输出、CLI、artifact 重载及真实 32 特征 API 贯通测试。

最终共 59 项测试通过。Artifact 重载两次的预测完全一致；同一真实输入通过直接 Python 调用和 API 得到逐值相同的 `lower/point/upper`。健康检查会拒绝特征签名、目标或预测 horizon 不兼容的 artifact。joblib 基于 pickle，只允许加载可信文件。

最终 artifact SHA-256 为 `6a77c70732e7a102b5040ae957898a85e86fd4563b8766dd09a5264a5c2d7178`；训练时的源码/测试/配置联合 manifest SHA-256 为 `c81236ed8ed023d556bb64524c935a93d516d5d677b2c3f4c63217fb2a0f7c7a`。`run_summary.json` 使用相对产物路径，便于移动整个项目目录。

## 7. 迭代记录

1. **原型**：确认精确时间戳特征和 HGB 路线可把 MAE 从约 51 降至约 22–24。
2. **第一版管线**：完整 CV、图表、artifact 和 API 跑通，但错误地为了 Ridge 的完整输入删除了所有含缺失预测量的行，后置窗口只剩 1,361 行；原始 90% 区间覆盖率也仅约 79%。
3. **第二版管线**：只删除缺失目标，保留全部 1,436 个后置观测；HGB 原生处理缺失，Ridge 在训练折内填补；朴素基线按可用精确滞后公平评估；首轮后置窗口覆盖反馈促使加入开发集时序折外经验校准。由于这构成 test-feedback，后置窗口被重新定性为迭代评估集。
4. **审查版管线**：把交叉验证从按行切分改为真实日历窗，明确 OOF conformal-style 方法没有标准有限样本保证，加入评估披露、artifact 语义签名、`t-1` API 硬门槛、源码 manifest、共同支持集基线和训练/CLI/真实 artifact 测试。当前后置窗口经验覆盖率为 89.55%，未再根据该值反向调宽。

这份记录保留了失败和修正，而不是只展示最后一个分数。

## 8. 局限性与部署建议

1. 数据来自 2011–2012 年华盛顿，存在明显城市、年代和运营制度域偏移。
2. 当前小时天气在历史数据中是实测值；真实部署只能使用发布时可获得的天气预报，预报误差会传递到需求预测。
3. 测试是假设历史需求会按小时及时回传的滚动预测；若历史长期中断，性能会下降。
4. 后置窗口边际经验覆盖率为 89.55%，且不代表每个小时、天气或工作日子群都达到同等覆盖。
5. 数据没有价格、站点容量、活动、地铁故障等变量，无法解释所有尖峰。
6. API 是本地示范服务，未包含认证、限流、监控、灰度发布和自动重训。

生产化建议监控 MAE/WAPE、区间覆盖、预测区间宽度、缺失历史比例和输入分布漂移；出现持续漂移时，用近期同城数据滚动重训，并预先注册新的连续时间确认集，避免再次用同一评估窗口迭代调参。

## 9. 复现与产物

核心命令：

```powershell
.\.venv\Scripts\python.exe -m bike_forecast train
.\.venv\Scripts\python.exe -m pytest -q
```

主要产物：

- `artifacts/bike_demand_forecast.joblib`
- `outputs/metrics.json`
- `outputs/leaderboard.csv`
- `outputs/cv_results.csv`
- `outputs/test_predictions.csv`
- `outputs/conformal_calibration.csv`
- `outputs/feature_importance.csv`
- `outputs/ablation_results.csv`
- `outputs/robustness_results.csv`
- `outputs/error_slices.csv`
- `outputs/analysis_summary.json`
- `outputs/data_audit.json`
- `outputs/environment.json`
- `outputs/source_manifest.json`
- `outputs/figures/*.png`

## 10. 参考资源

1. Fanaee-T, H. Bike Sharing Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
2. scikit-learn, [Lagged features for time series forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
3. scikit-learn, [Time-related feature engineering](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html).
4. scikit-learn, [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).
5. FastAPI, [Run a Server Manually](https://fastapi.tiangolo.com/deployment/manually/).
