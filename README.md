# 共享单车下一小时需求预测

一个可复现、无标签泄漏、可直接训练和部署的时间序列机器学习项目。模型使用 UCI Bike Sharing 数据，在已知目标小时的日历/天气信息和截至上一小时的真实租车量时，预测该小时总需求，并输出经开发集折外 conformal 校准的 90% 预测区间。

## 最终结果

时间后置评估窗口是最后 60 天（2012-11-02 至 2012-12-31，共 1,436 个真实小时观测）。当前运行的参数拟合、候选排序和区间校准只使用更早的开发数据；但首轮窗口汇总结果曾反馈第二轮方法修订，因此它是**迭代评估集**，不是从未观察过的确认性测试集。

| 指标 | 最终模型 | 最强朴素基线 | 改善 |
|---|---:|---:|---:|
| MAE | **23.487** | 51.172 | **54.1%** |
| RMSE | **36.827** | 79.941 | **53.9%** |
| RMSLE | **0.2860** | 0.5923 | **51.7%** |
| WAPE | **12.47%** | 27.18% | **54.1%** |
| R² | **0.9551** | 0.7883 | — |

名义 90% 预测区间在后置窗口的经验覆盖率为 **89.55%**，平均宽度为 **115.26**。原始分位数区间在 2,844 个开发集滚动折外样本上的覆盖率为 80.31%；conformal-style 经验校准仅使用这些开发样本得到 10.921 的扩张量。由于时间样本相关且最终端点模型会在全部开发集重拟合，这不是带标准有限样本保证的 split conformal/CV+。

完整分析见 [项目报告](reports/PROJECT_REPORT.md)。所有数字的机器可读真源是 [outputs/metrics.json](outputs/metrics.json)。

## 快速复现

在 Windows PowerShell 中：

```powershell
git clone https://github.com/Will20061231/bike-demand-forecasting.git
cd bike-demand-forecasting
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m bike_forecast train
.\.venv\Scripts\python.exe -m pytest -q
```

`train` 会自动下载并校验 UCI ZIP、进行安全解压、审计数据、构造无泄漏特征、执行时间序列交叉验证、训练点预测与区间模型，并生成模型、表格和图。已经下载的数据会复用。

常用命令：

```powershell
# 只下载数据
.\.venv\Scripts\python.exe -m bike_forecast download

# 数据审计
.\.venv\Scripts\python.exe -m bike_forecast audit

# 快速冒烟训练
.\.venv\Scripts\python.exe -m bike_forecast train --quick

# 启动本地 API
.\.venv\Scripts\python.exe -m bike_forecast serve --host 127.0.0.1 --port 8000
```

## 推理

请求中的时间必须是华盛顿本地数据口径下的无时区整点；天气字段沿用 UCI 的归一化范围。`history` 只允许包含预测时刻之前的观测，并且**必须包含 `timestamp - 1h`**；建议同时提供最近 168 小时。历史缺口会保留为缺失值，不会用错误时刻的数据补齐。

```json
{
  "timestamp": "2013-01-01T00:00:00",
  "season": 1,
  "holiday": 1,
  "workingday": 0,
  "weathersit": 1,
  "temp": 0.26,
  "atemp": 0.27,
  "hum": 0.56,
  "windspeed": 0.13,
  "history": [
    {"timestamp": "2012-12-31T23:00:00", "count": 49}
  ]
}
```

调用 API：

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/predict `
  -ContentType application/json `
  -InFile .\request.json
```

也可以直接调用 CLI：

```powershell
.\.venv\Scripts\python.exe -m bike_forecast predict --input .\request.json
```

模型文件是 pickle-backed joblib，只能加载本项目自产或其他可信来源的文件。

## 消融与鲁棒性结论

- 在开发集重训、后置窗口仅作诊断的消融中，移除 1/2/3 小时近期滞后使 MAE 增加 43.4%，移除全部历史特征使 MAE 增加 57.7%。
- 对冻结模型直接制造输入缺失时，`lag_1` 缺失使 MAE 增加 563.8%，全部历史缺失使 MAE 增加 623.4%，天气全缺失使 MAE 增加 29.3%。
- “重训后去掉天气”的 MAE 反而低 3.4%，但 RMSLE 高 2.2%；这是看过后置窗口后的诊断，不能据此回头改选最终模型。

详情见 [ablation_results.csv](outputs/ablation_results.csv)、[robustness_results.csv](outputs/robustness_results.csv) 与下图。

![消融与缺失输入鲁棒性](outputs/figures/ablation_robustness.png)

## 防泄漏设计

- `casual + registered == cnt`，因此 `casual` 和 `registered` 被硬编码禁止进入特征。
- 原始文件的完整小时轴缺 165 个小时；lag 按真实时间戳对齐，不按“上一行”近似。
- 所有目标派生特征至少 `shift(1)`，滚动窗口止于预测时刻前一小时。
- 最后 60 天不参与数值拟合或当前运行的自动候选排序，但其首轮汇总表现曾反馈后续方法修订，报告对此显式披露。
- 开发集采用 4 折按真实时间戳定义的 expanding-window；每折恰为 30 个日历日，gap 恰为 1 小时，不把“观测行数”冒充小时数。
- 测试期按滚动的一小时预测解释：预测时刻 `t` 时，`t-1` 及更早的真实需求已经可用。

## 项目结构

```text
bike-demand-forecasting/
├─ configs/default.json               # 固定训练配置
├─ data/                              # 来源说明与 UCI 原始数据
├─ src/bike_forecast/
│  ├─ data.py                         # 下载、安全解压、数据审计
│  ├─ features.py                     # 批量/在线一致的无泄漏特征
│  ├─ models.py                       # 基线、Ridge、HGB、区间包装器
│  ├─ train.py                        # 时间 CV、训练、conformal、产物落盘
│  ├─ inference.py                    # artifact 校验与单次预测
│  ├─ api.py                          # FastAPI /health 与 /predict
│  └─ cli.py                          # download/audit/train/predict/serve
├─ tests/                             # 数据、泄漏、模型、重载、API 测试
├─ artifacts/                         # 最终 joblib 模型与模型卡
├─ outputs/                           # 指标、逐小时预测、诊断表与图
└─ reports/PROJECT_REPORT.md          # 完整中文报告
```

## 数据来源与许可

数据来自 [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)，DOI 为 [10.24432/C5W894](https://doi.org/10.24432/C5W894)，许可为 CC BY 4.0。官方网页当前显示 17,389 个实例，但实际下载归档的 `hour.csv` 是 17,379 行；项目以 SHA-256 为 `b70182d0…e845401` 的实际归档为准并保留审计记录。

## 适用边界

模型基于 2011–2012 年华盛顿 Capital Bikeshare 数据，不能直接宣称适用于其他城市或今天的出行模式。在线使用还依赖同口径的小时级天气预报和及时回传的历史租车量；冻结模型压测中，仅缺失 `lag_1` 就使 MAE 增加 563.8%，因此 API 已拒绝没有上一小时观测的请求。高峰时段误差与条件覆盖率仍明显弱于总体指标，生产部署前应使用近期本地数据重训并持续监控漂移。
