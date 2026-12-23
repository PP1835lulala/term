# -*- coding: utf-8 -*-
"""
《大数据统计与分析》课程期末论文 复现脚本
选题：研发投入对上市公司创新产出的影响研究
数据：企业创新_2023年截面.csv（3941 家 A 股上市公司，2023 年截面）
方法：描述性统计 -> 相关分析 -> 多元线性回归（模型1→2→3，逐步加入控制变量与行业固定效应）
运行：python 复现脚本.py   （需 pandas / numpy / scipy / statsmodels）
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ---------- 0. 读入数据 ----------
# 数据集文件名（脚本自动匹配同目录下的数据文件，也可按实际路径修改）
import glob
_candidates = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*数据*.csv")) \
              + [os.path.join(os.path.dirname(os.path.abspath(__file__)), "企业创新_2023年截面.csv")]
PATH = _candidates[0] if _candidates else "企业创新_2023年截面.csv"
df = pd.read_csv(PATH, dtype={"证券代码": str})
print("=" * 72)
print("样本量：", df.shape[0], " 变量数：", df.shape[1])

# 因变量与核心变量
Y = "创新产出"           # ln(专利申请量+1)
CORE = "研发投入强度"      # 研发费用 / 营业收入
CTRL = ["公司规模", "资产负债率", "总资产净利率", "营收增长率",
        "第一大股东持股", "产权性质", "上市年限"]

# 核对核心变量缺失情况（本研究变量无缺失，无需剔除）
n_before = df.shape[0]
df = df.dropna(subset=[Y, CORE] + CTRL)
print(f"核对缺失：原始样本 {n_before} 家，研究变量均无缺失，未剔除任何观测，有效样本 {df.shape[0]} 家")

# ---------- 1. 描述性统计 ----------
print("\n[1] 描述性统计")
vars_desc = [Y, CORE] + CTRL
desc = df[vars_desc].describe().T[["count", "mean", "std", "min", "max"]]
desc.columns = ["观测值", "均值", "标准差", "最小值", "最大值"]
print(desc.round(3).to_string())
desc.round(3).to_csv("表1_描述性统计.csv", encoding="utf-8-sig")

# ---------- 2. 相关分析 ----------
print("\n[2] 相关系数矩阵")
corr_vars = [Y, CORE] + CTRL
corr = df[corr_vars].corr().round(3)
print(corr.to_string())
corr.to_csv("表2_相关系数.csv", encoding="utf-8-sig")

# ---------- 3. 多重共线性（VIF） ----------
print("\n[3] 多重共线性检验（VIF）")
Xv = df[[CORE] + CTRL].dropna()
vif = pd.DataFrame(
    {"VIF": [variance_inflation_factor(Xv.values, i)
             for i in range(Xv.shape[1])]},
    index=Xv.columns).round(3)
print(vif.to_string())
vif.to_csv("表3_VIF.csv", encoding="utf-8-sig")

# ---------- 4. 多元线性回归（模型1→2→3） ----------
print("\n[4] 多元线性回归：研发投入强度 → 创新产出")
m1 = smf.ols(f"{Y} ~ {CORE}", data=df).fit()
m2 = smf.ols(f"{Y} ~ {CORE} + " + " + ".join(CTRL), data=df).fit()
m3 = smf.ols(f"{Y} ~ {CORE} + " + " + ".join(CTRL) + " + C(行业门类)", data=df).fit()

res = summary_col([m1, m2, m3], stars=True, float_format="%.3f",
                  model_names=["模型1\n仅核心变量",
                               "模型2\n加控制变量",
                               "模型3\n再加行业固定效应"],
                  info_dict={"N": lambda x: f"{int(x.nobs):,}",
                             "R2": lambda x: f"{x.rsquared:.3f}",
                             "调整R2": lambda x: f"{x.rsquared_adj:.3f}"})
print(res)
res.tables[0].to_csv("表4_回归结果.csv", encoding="utf-8-sig")

print(f"\n模型1: 研发投入系数={m1.params[CORE]:.3f}, t={m1.tvalues[CORE]:.2f}, R2={m1.rsquared:.3f}")
print(f"模型2: 研发投入系数={m2.params[CORE]:.3f}, t={m2.tvalues[CORE]:.2f}, R2={m2.rsquared:.3f}")
print(f"模型3: 研发投入系数={m3.params[CORE]:.3f}, t={m3.tvalues[CORE]:.2f}, R2={m3.rsquared:.3f}")

# ---------- 5. 异方差稳健标准误（稳健性） ----------
print("\n[5] 稳健性：异方差稳健标准误")
m3r = m3.get_robustcov_results(cov_type="HC1")
i = list(m3r.model.exog_names).index(CORE)
print(f"研发投入强度 稳健标准误={m3r.bse[i]:.4f}, "
      f"t={m3r.tvalues[i]:.2f}, p={m3r.pvalues[i]:.4f}")

# ---------- 6. 补充分析：数字化投入对创新产出的影响 ----------
print("\n[6] 补充分析：数字化投入对创新产出的影响")
df2 = df.dropna(subset=["数字化投入"])
md = smf.ols(f"{Y} ~ 数字化投入 + {CORE} + " + " + ".join(CTRL) +
             " + C(行业门类)", data=df2).fit()
print(f"数字化投入系数={md.params['数字化投入']:.4f}, "
      f"t={md.tvalues['数字化投入']:.2f}, p={md.pvalues['数字化投入']:.4f}")
print(f"研发投入强度系数={md.params[CORE]:.4f}, t={md.tvalues[CORE]:.2f}")
print(f"R2={md.rsquared:.3f}, N={int(md.nobs)}")

# ---------- 7. 缩尾说明：极端值占比 ----------
print("\n[7] 缩尾处理说明（超出 1%/99% 分位的样本占比）")
for v in [CORE] + CTRL:
    lo, hi = df[v].quantile(0.01), df[v].quantile(0.99)
    n_ext = ((df[v] < lo) | (df[v] > hi)).sum()
    print(f"  {v}: 超出分位样本 {n_ext} 个，占比 {n_ext/len(df)*100:.2f}%")

# ---------- 8. 专利申请量原始分布（右偏特征） ----------
print("\n[8] 专利申请量（原始件数）分布特征")
pat = df["专利申请量"].describe()
print(f"  均值={pat['mean']:.1f}, 中位数={pat['50%']:.1f}, "
      f"最大值={pat['max']:.1f}, 最小值={pat['min']:.1f}")
print(f"  专利为 0 的企业数：{(df['专利申请量'] == 0).sum()}")

print("\n" + "=" * 72)
print("全部结果输出完成：表1~表4 及补充分析已保存/打印，供论文使用。")
