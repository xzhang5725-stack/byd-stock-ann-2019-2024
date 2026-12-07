# -*- coding: utf-8 -*-
"""
比亚迪股票预测 · v3 外部信息版（2021-2026.12.4）
定位：反证实验——检验"引入外部信息能否突破准确率天花板"。结论：不能。

外部特征：
1. 上证指数日收益 / 5日收益
2. 新能源车指数（399976）日收益 / 5日收益
3. 比亚迪相对大盘的 5 日超额收益
4. 比亚迪相对新能源车板块的 5 日超额收益
5. 沪股通成交总额（北向资金活跃度代理）的 5 日变化率

重要说明：北向资金日频净买入额自 2024-08-19 起停止披露（交易所政策），
因此用 DEAL_AMT（沪股通成交总额）作为"外资活跃度"代理，覆盖全区间。
本脚本不声称使用"北向净流入"。

实测结论（5 折滚动验证，与 v1/v2 同口径）：
  仅内部 7 特征：MLP 0.547 / RF 0.544
  内部+外部 14 特征：MLP 0.514 / RF 0.534（不升反降）
  拆分消融：大盘、新能源车、相对强弱、北向活跃度单独加入均无实质提升。
这印证了短期股价方向的不可预测性——增量信息并未转化为可用的预测信号。
"""

import csv
import json
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SRC = 'E:/大三上/大三上/22金融学四班张馨元数据挖掘期末报告/byd（2021-2026.12.4）.csv'
IDX_DIR = 'D:/WorkBuddyData/2026-12-07-15-40-06/byd_data/'
NORTH_FILE = 'D:/WorkBuddyData/2026-12-07-15-40-06/north_all.json'
HORIZON = 5
COST = 0.002
SPLITS = 5


def ema(s, d):
    o = s.copy()
    for i in range(len(s)):
        if i >= d:
            o[i] = ((d - 1) * o[i - 1] + 2 * s[i]) / (d + 1)
    return o


def adjust(close, threshold=-0.30):
    a = close.astype(float).copy()
    r = a[1:] / a[:-1] - 1
    for i in np.where(r < -0.3)[0]:
        t = i + 1
        a[:t] *= a[t] / a[t - 1]
    return a


def normalize_date(s):
    s = str(s).strip().replace('-', '/')
    parts = s.split('/')
    if len(parts) == 3:
        return '%s/%02d/%02d' % (parts[0], int(parts[1]), int(parts[2]))
    return s


# ===== 读取 BYD 数据 =====
rows = list(csv.reader(open(SRC, encoding='utf-8-sig')))[1:]
byd_dates = [normalize_date(r[0]) for r in rows]
byd_close = adjust(np.array([float(r[4]) for r in rows]))
byd_vol = np.array([float(r[5]) for r in rows])
date_to_i = {d: i for i, d in enumerate(byd_dates)}
n = len(byd_close)
print('BYD 样本:', n, byd_dates[0], '~', byd_dates[-1])


# ===== 读取外部指数并对齐 =====
def load_index(path, code):
    arr = json.load(open(path, encoding='utf-8'))
    out = {}
    for row in arr:
        d = normalize_date(row[0])
        if d in date_to_i:
            out[d] = float(row[2])  # 收盘价
    series = np.full(n, np.nan)
    for d, val in out.items():
        series[date_to_i[d]] = val
    print(code, '对齐成功:', int(np.sum(~np.isnan(series))))
    return series


sh = load_index(IDX_DIR + 'sh_index.json', '上证')
ev = load_index(IDX_DIR + 'ev_index.json', '新能源车')

north_rows = json.load(open(NORTH_FILE, encoding='utf-8'))
deal = {}
for x in north_rows:
    d = normalize_date(x.get('TRADE_DATE', '')[:10])
    if d in date_to_i and x.get('DEAL_AMT') is not None:
        deal[d] = float(x['DEAL_AMT'])
north_series = np.full(n, np.nan)
for d, val in deal.items():
    north_series[date_to_i[d]] = val
print('沪股通成交额对齐:', int(np.sum(~np.isnan(north_series))))


def fill(arr):
    out = arr.copy()
    last = np.nan
    for i in range(len(out)):
        if np.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    return out


sh, ev, north_series = fill(sh), fill(ev), fill(north_series)


# ===== 构造特征 =====
def pct(series, lag):
    out = np.zeros(n)
    for t in range(lag, n):
        if series[t - lag] != 0:
            out[t] = (series[t] - series[t - lag]) / series[t - lag] * 100
    return out


sh1, sh5 = pct(sh, 1), pct(sh, 5)
ev1, ev5 = pct(ev, 1), pct(ev, 5)
byd5 = pct(byd_close, 5)
excess_sh = byd5 - sh5
excess_ev = byd5 - ev5
north5 = pct(north_series, 5)

e15 = ema(byd_close, 15)
daily = np.zeros(n)
daily[1:] = byd_close[1:] / byd_close[:-1] - 1
base_cols = []
for lag in (3, 5, 10, 20):
    base_cols.append(pct(byd_close, lag))
bias = np.zeros(n)
for t in range(n):
    bias[t] = (byd_close[t] - e15[t]) / e15[t] * 100 if e15[t] else 0
vol5 = np.zeros(n)
for t in range(n):
    vol5[t] = np.std(daily[max(0, t - 4):t + 1]) * 100
vr = np.zeros(n)
for t in range(5, n):
    vr[t] = byd_vol[t] / byd_vol[t - 5:t].mean() - 1 \
        if byd_vol[t - 5:t].mean() > 0 else 0
base_cols += [bias, vol5, vr]
X_base = np.column_stack(base_cols)
X_ext = np.column_stack([sh1, sh5, ev1, ev5, excess_sh, excess_ev, north5])
X_all = np.column_stack([X_base, X_ext])

y = np.full(n, -1, dtype=int)
for t in range(60, n - HORIZON):
    y[t] = 1 if byd_close[t + HORIZON] / byd_close[t] - 1 > 0 else 0
valid = np.where(y >= 0)[0]
tscv = TimeSeriesSplit(n_splits=SPLITS)

models = {
    'MLP': lambda: Pipeline([('s', StandardScaler()),
                             ('m', MLPClassifier(hidden_layer_sizes=(32,),
                                                 activation='relu', alpha=1e-3,
                                                 max_iter=800, random_state=33))]),
    '随机森林': lambda: RandomForestClassifier(n_estimators=200, max_depth=5,
                                          min_samples_leaf=20, random_state=33,
                                          n_jobs=-1),
}

print('\n===== 外部特征效果对比（5 折滚动验证） =====')
results = {}
for label, Xsrc in [('仅内部特征(7)', X_base), ('内部+外部(14)', X_all)]:
    for name, make in models.items():
        pred = np.full(len(valid), -1)
        prob = np.full(len(valid), np.nan)
        for tr, te in tscv.split(Xsrc[valid]):
            m = make()
            m.fit(Xsrc[valid][tr], y[valid][tr])
            pred[te] = m.predict(Xsrc[valid][te])
            prob[te] = m.predict_proba(Xsrc[valid][te])[:, 1]
        cov = np.where(pred >= 0)[0]
        acc = accuracy_score(y[valid][cov], pred[cov])
        conf = np.abs(prob[cov] - 0.5)
        order = np.argsort(-conf)
        k = int(len(cov) * 0.1)
        acc10 = accuracy_score(y[valid][cov][order[:k]],
                               (prob[cov][order[:k]] >= 0.5).astype(int))
        results[(label, name)] = (acc, acc10, pred, prob)
        print('%-14s %-6s 全样本 %.3f | 前10%%高置信度 %.3f'
              % (label, name, acc, acc10))

# 保存关键结果
best_key = max(results, key=lambda k: results[k][1])
print('\n最佳组合:', best_key, '前10%%准确率 %.3f' % results[best_key][1])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
labels = ['仅内部(7)', '内部+外部(14)']
for gi, label in enumerate(['仅内部特征(7)', '内部+外部(14)']):
    for mi, name in enumerate(models):
        acc, acc10, _, _ = results[(label, name)]
        axes[0].bar(gi * 2 + mi, acc, color=['#4C78A8', '#F58518'][mi])
        axes[0].text(gi * 2 + mi, acc + 0.005, '%.3f' % acc,
                     ha='center', fontsize=9)
        axes[1].bar(gi * 2 + mi, acc10, color=['#4C78A8', '#F58518'][mi])
        axes[1].text(gi * 2 + mi, acc10 + 0.005, '%.3f' % acc10,
                     ha='center', fontsize=9)
axes[0].set_xticks([0, 1, 2, 3])
axes[0].set_xticklabels(['MLP', 'RF', 'MLP', 'RF'])
axes[0].set_ylabel('准确率')
axes[0].set_title('全样本准确率')
axes[0].set_ylim(0.45, 0.75)
axes[1].set_xticks([0, 1, 2, 3])
axes[1].set_xticklabels(['MLP', 'RF', 'MLP', 'RF'])
axes[1].set_ylabel('准确率')
axes[1].set_title('前10%高置信度准确率')
axes[1].set_ylim(0.45, 0.75)
fig.suptitle('内部特征 vs 加入大盘/新能源车/北向活跃度')
plt.tight_layout()
plt.savefig('byd_v3_result.png', dpi=300, bbox_inches='tight')
plt.close()

lines = [
    'BYD v3 external-feature experiment (2021-2026.12.4)',
    'External features: SSE index, NEV index 399976, excess return vs market/NEV,',
    'northbound turnover (DEAL_AMT) as activity proxy.',
    'NOTE: daily northbound NET inflow was discontinued after 2024-08-19 by exchanges.',
    '',
]
for label in ['仅内部特征(7)', '内部+外部(14)']:
    for name in models:
        a, a10, _, _ = results[(label, name)]
        lines.append('%s %s: full=%.4f top10%%=%.4f' % (label, name, a, a10))
lines += [
    '',
    'Best top10%% accuracy: %.4f (%s)' % (results[best_key][1], best_key),
]
open('byd_v3_metrics.txt', 'w', encoding='utf-8').write('\n'.join(lines))
print('已输出 byd_v3_result.png 与 byd_v3_metrics.txt')
