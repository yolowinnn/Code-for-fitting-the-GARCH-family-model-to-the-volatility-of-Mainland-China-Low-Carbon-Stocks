# Investor sentiment and volatility in China’s low-carbon equities

**Does social media sentiment add predictive information once a volatility model already accounts for realized variance?** This study compares eight GARCH specifications on the DT50 low-carbon equity index in mainland China. Mixed-data sampling (MIDAS) lets the model use indicators observed at different frequencies.

[Read the paper in Chinese](Final%20Report/附件：论文《基于GARCH-MIDAS族的混频投资者情绪对股市波动影响》+.pdf) · [Run the baseline](example.py) · [Explore the eight model outputs](Data/Prediction%20Results%20Data/) · [View the figures](Empirical%20Evidence/)

**Jiawei Li (李嘉伟), first author** · Wang Xiang · Jiang Tian-ai  
Undergraduate research, School of Mathematics, Southwest Jiaotong University, 2022–2023

## Start with the baseline

Run these commands from the repository root in a Python environment. The [pinned packages](requirements.txt) target Python 3.13.

```bash
python -m pip install -r requirements.txt
python example.py
```

[The example](example.py) fits a GARCH(1,1) model to daily DT50 returns. It uses the first 1,883 of 2,691 observations for estimation and the remaining 808 for evaluation. It prints parameter estimates, standard errors, information criteria, and mean squared errors against squared returns.

The baseline measures persistence with $\alpha+\beta$. The archived example gives **0.9969**, so a volatility shock decays slowly in this fit. The full model comparison requires the additional Python scripts and MATLAB routines below.

<details>
<summary>Reference estimates, units, and reproduction notes</summary>

The original project recorded this baseline output.

```text
         result    stderr        stat   p_value
mu     0.019482  0.011264    1.729545  0.041938
omega  0.001681  0.000719    2.337060  0.009770
alpha  0.052311  0.007405    7.063942  0.000000
beta   0.944567  0.007154  132.028078  0.000000
```

The input uses $r_t=100\log_{10}(P_t/P_{t-1})$. To express volatility in percentage points of natural-log returns, multiply by $\ln(10)$. The example’s implied volatility of 0.734 model units corresponds to about 1.69% daily, or 26.8% with square-root-of-252 annualization.

In [GARCH.py](Code/Forecasting%20Model%20Code/Code%20for%20Six%20GARCH%20Family%20Models/GARCH.py), the printed `p_value` uses a single Student-t tail evaluated at the absolute statistic. The output labeled `HQ` uses the BIC formula.

The original estimates used Python 3.7. The project’s September 2026 reproduction notes record runs of all six main scripts on Python 3.13. They describe interior solutions for GARCH and GARCH-MIDAS, but report α = 0.100, β = 0.800, and θ₂ = −5.0 at the bounds for GARCH-MIDAS+RV+X. For RGARCH-MIDAS, α was close to zero (about 0.000067) with a much larger standard error. The source of these differences remains unresolved. Check starting values, bounds, and optimizer versions when comparing estimates with the paper.

</details>

## Model design

The [six main Python scripts](Code/Forecasting%20Model%20Code/Code%20for%20Six%20GARCH%20Family%20Models/) implement their likelihoods directly. The baseline and full model use SciPy’s SLSQP optimizer and a numerical Hessian from statsmodels to estimate standard errors.

| Model | Main input or component | Script |
| --- | --- | --- |
| GARCH | Lagged shocks and conditional variance | `GARCH.py` |
| Realized GARCH | A realized measure of volatility | `RGARCH.py` |
| GARCH-MIDAS | A long-run component built from lower-frequency data | `GARCH-MIDAS.py` |
| Realized GARCH-MIDAS | Realized measure and long-run component | `RGARCH_MIDAS.py` |
| GARCH-MIDAS+RV+X | Realized variance (RV) and an external indicator (X) | `GARCH-MIDAS+RV+X.py` |
| Realized GARCH-MIDAS+RV+X | Realized measure and separate lag weights for RV and X | `RGARCH-MIDAS+RV+X.py` |

The [sentiment experiment](Data/NDDT_instant/) also includes `GARCH-MIDAS+X.py` and `RGARCH-MIDAS+X.py`. In the full specification, `period1` and `period2` control the two lag windows. Both default to 12, with independent weighting parameters.

**Choose the input series deliberately.** The [main full-model script](Code/Forecasting%20Model%20Code/Code%20for%20Six%20GARCH%20Family%20Models/RGARCH-MIDAS+RV+X.py) defaults to `EPU.csv`. The [sentiment version](Data/NDDT_instant/RGARCH-MIDAS+RV+X.py) reads `nddt_lowf.csv` and the `sentiment_index` column of `s_index.csv` relative to its working directory. Run that version from `Data/NDDT_instant/` in a working copy because it writes to the archived output paths.

## Forecast evaluation

The [MATLAB routines](Code/Out-of-Sample%20Testing%20Code/) compare forecast errors and the direction of changes in volatility. The scripts expect inputs in the MATLAB workspace.

- `MCS_test.m` takes actual values in `a` and forecast columns in `b`. The Model Confidence Set (MCS) compares models under QLIKE, MSE, MAE, HMSE, and HMAE.
- `Roos2cw.m` takes a matrix named `data` with actual values first, the benchmark second, then competing forecasts. It computes out-of-sample R² and a Clark–West adjustment. The study uses a historical-mean benchmark.
- `directional_test_fordiff_PT.m` implements the Pesaran–Timmermann test for directional accuracy. The source credits Yaojie Zhang.

**Timing matters for interpretation.** The full-model scripts use the current period’s squared residual, `res[t]`, when computing `variance[t]`. A forecast made before that return is observed cannot use it. Check the timing of the returns and indicators before treating the archived comparisons as one-step-ahead forecasts.

<details>
<summary>Results reported in the original project notes</summary>

The original notes list the following directional results for changes in volatility. The two comparison models each omit one component present in the full model.

| Specification | Directional accuracy | PT statistic | Reported p-value |
| --- | ---: | ---: | ---: |
| RGARCH-MIDAS+X | 71.8% | 11.838 | <0.001 |
| GARCH-MIDAS+RV+X | 72.0% | 11.709 | <0.001 |
| RGARCH-MIDAS+RV+X | 75.0% | 13.165 | <0.001 |

The original MCS excerpt lists six of the eight specifications. Each pair gives the reported range and squared-statistic p-values. The notes give a single value for the last row.

| Specification | HMSE | HMAE |
| --- | ---: | ---: |
| GARCH | 0.215 / 0.124 | 0.194 / 0.096 |
| RGARCH | 0.215 / 0.096 | 0.194 / 0.081 |
| GARCH-MIDAS | 0.215 / 0.112 | 0.194 / 0.093 |
| RGARCH-MIDAS | 0.205 / 0.088 | 0.194 / 0.076 |
| GARCH-MIDAS+X | 0.215 / 0.236 | 0.194 / 0.125 |
| RGARCH-MIDAS+RV+X | 1.000 | 1.000 |

At the study’s 10% cutoff, several models remain in the confidence set. An MCS p-value of 1 alone cannot establish that one model outperforms all others. The [archived workbooks](Empirical%20Evidence/Out-of-Sample%20Testing/) cover a four-model comparison. The tables above preserve the separate figures recorded in the original README.

The [final report and supporting materials](Final%20Report/) cover parameter estimates, alternative forecast windows, and realized measures. The study focuses on a single index, a single sentiment source, and a limited sample period.

</details>

## 中文摘要

《基于 GARCH-MIDAS 族的混频投资者情绪对股市波动影响》以中国内地低碳指数 DT50 为对象，研究在模型已纳入已实现方差后，社交媒体情绪能否为波动率预测提供额外信息。项目比较八种模型，使用 Python 估计参数，用 MATLAB 分析预测误差和波动率变化方向。

可先运行根目录下的 `example.py` 查看基准模型。复核情绪指标时，请使用 `Data/NDDT_instant/` 中的版本，并核对各期数据在预测时点是否已经可用。上方折叠表格保留了原项目记录的结果，适用范围限于该样本。

[数据与指标说明](Data/Stock%20Price%20and%20Indicator%20Data/) · [结题材料](Final%20Report/) · [项目记录](Photos%20of%20the%20Project%20Execution%20Process/) · [@yolowinnn](https://github.com/yolowinnn)
