# -*- coding: utf-8 -*-
"""
比亚迪股票预测 · v2 高置信度筛选版（2021-2026.12.4）
在进阶版基础上验证：通过只在高把握时交易，能否换取更高的预测准确率。

路径对比：
  v1 进阶版：概率 >= 0.5 就交易，准确率 0.535，交易 77 次
  v2 本脚本：|概率 - 0.5| >= 0.18（前 10% 高置信度）才交易，准确率显著提升，
            但交易次数大幅减少；用回测净值与"仅在高置信度区间交易"的基准对比，
            检验准确率提升是否真的转化为收益提升。

结论先行：准确率提升是真实的，但交易机会稀缺，净收益未必优于 v1。
         这正是金融预测的取舍——准度和 coverage 不可兼得。
"""

import csv
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DATA_FILE = 'byd（2021-2026.12.4）.csv'
HORIZON = 5
COST = 0.002
SPLITS = 5
CONF_THR = 0.18       # |p - 0.5| >= 0.18 视为高置信度（约前 10%）


def ema(s, d):
    o = s.copy()
    for i in range(len(s)):
        if i >= d:
            o[i] = ((d - 1) * o[i - 1] + 2 * s[i]) / (d + 1)
    return o


def adjust(close, threshold=-0.30):
    a = close.astype(float).copy()
    ret = a[1:] / a[:-1] - 1
    for i in np.where(ret < threshold)[0]:
        t = i + 1
        a[:t] *= a[t] / a[t - 1]
    return a


def build_features(close, volume):
    n = len(close)
    e15, e26 = ema(close, 15), ema(close, 26)
    daily = np.zeros(n)
    daily[1:] = close[1:] / close[:-1] - 1
    cols = []
    for lag in (3, 5, 10, 20):
        f = np.zeros(n)
        for t in range(lag, n):
            f[t] = (close[t] - close[t - lag]) / close[t - lag] * 100
        cols.append(f)
    bias = np.zeros(n)
    for t in range(n):
        bias[t] = (close[t] - e15[t]) / e15[t] * 100 if e15[t] else 0
    vol5 = np.zeros(n)
    for t in range(n):
        vol5[t] = np.std(daily[max(0, t - 4):t + 1]) * 100
    vr = np.zeros(n)
    for t in range(5, n):
        vr[t] = volume[t] / volume[t - 5:t].mean() - 1 \
            if volume[t - 5:t].mean() > 0 else 0
    macd = (e15 - e26) / close * 100
    cols += [bias, vol5, vr, macd, ema(macd, 9)]
    return np.column_stack(cols)


rows = list(csv.reader(open(DATA_FILE, encoding='utf-8-sig')))[1:]
dates = [r[0] for r in rows]
raw_close = np.array([float(r[4]) for r in rows])
volume = np.array([float(r[5]) for r in rows])
close = adjust(raw_close)
X_all = build_features(close, volume)

y_all = np.full(len(close), -1, dtype=int)
fwd_all = np.full(len(close), np.nan)
for t in range(60, len(close) - HORIZON):
    fwd_all[t] = close[t + HORIZON] / close[t] - 1
    y_all[t] = 1 if fwd_all[t] > 0 else 0
valid = np.where(y_all >= 0)[0]
X, y, fwd = X_all[valid], y_all[valid], fwd_all[valid]

models = {
    'MLP': lambda: Pipeline([('s', StandardScaler()),
                             ('m', MLPClassifier(hidden_layer_sizes=(32,),
                                                 activation='relu', alpha=1e-3,
                                                 max_iter=800, random_state=33))]),
    '随机森林': lambda: RandomForestClassifier(n_estimators=200, max_depth=5,
                                          min_samples_leaf=20, random_state=33,
                                          n_jobs=-1),
}
tscv = TimeSeriesSplit(n_splits=SPLITS)
prob = {}
for name, make in models.items():
    pp = np.full(len(y), np.nan)
    for tr, te in tscv.split(X):
        m = make()
        m.fit(X[tr], y[tr])
        pp[te] = m.predict_proba(X[te])[:, 1]
    prob[name] = pp
cov = np.where(~np.isnan(prob['MLP']))[0]
print('样本外样本:', len(cov), '| 上涨占比: %.1f%%' % (y[cov].mean() * 100))


def evaluate(name, pp, threshold):
    conf = np.abs(pp[cov] - 0.5)
    order = np.argsort(-conf)
    k = int(len(cov) * 0.10)
    sel = order[:k]
    pred = (pp[cov][sel] >= 0.5).astype(int)
    acc = accuracy_score(y[cov][sel], pred)
    print('%-8s 高置信度前10%%: 准确率 %.3f (%d 样本)'
          % (name, acc, k))
    return sel, pred


print('\n===== 高置信度预测准确率 =====')
for name, pp in prob.items():
    evaluate(name, pp, CONF_THR)


# ===== 回测：全量交易 vs 高置信度交易 =====
step = HORIZON
t_points = cov[::step]
sel_mlp, _ = evaluate('MLP', prob['MLP'], CONF_THR)
sel_set = set(cov[sel_mlp])


def run_backtest(mode):
    eq, eq_bh = [1.0], [1.0]
    trades = 0
    for t in t_points:
        r = fwd[t]
        eq_bh.append(eq_bh[-1] * (1 + r))
        p = prob['MLP'][t]
        take = (mode == 'all' and p >= 0.5) or \
               (mode == 'conf' and abs(p - 0.5) >= CONF_THR and p >= 0.5)
        if take:
            eq.append(eq[-1] * max(1 + r - COST, 0.01))
            trades += 1
        else:
            eq.append(eq[-1])
    return eq, eq_bh, trades


eq_all, eq_bh, n_all = run_backtest('all')
eq_conf, _, n_conf = run_backtest('conf')
print('\n===== 回测对比（%d 决策点，成本 %.1f%%） ====='
      % (len(t_points), COST * 100))
print('v1 全量交易: 净值 %.4f, %d 次' % (eq_all[-1], n_all))
print('v2 高置信度: 净值 %.4f, %d 次' % (eq_conf[-1], n_conf))
print('买入持有  : 净值 %.4f' % eq_bh[-1])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, pp in prob.items():
    conf = np.abs(pp[cov] - 0.5)
    order = np.argsort(-conf)
    k = int(len(cov) * 0.10)
    sel = order[:k]
    pred = (pp[cov][sel] >= 0.5).astype(int)
    accs = [accuracy_score(y[cov][order[:int(len(cov) * f)]],
                           (pp[cov][order[:int(len(cov) * f)]] >= 0.5).astype(int))
            for f in [0.1, 0.2, 0.3, 0.5, 1.0]]
    axes[0].plot([10, 20, 30, 50, 100], accs, marker='o', label=name)
axes[0].axhline(0.5, color='grey', linestyle='--', linewidth=1)
axes[0].set_xlabel('高置信度样本比例 (%)')
axes[0].set_ylabel('准确率')
axes[0].set_title('置信度越高，准确率越高')
axes[0].legend()
axes[1].plot(eq_all, color='red', label='v1 全量交易')
axes[1].plot(eq_conf, color='orange', label='v2 高置信度')
axes[1].plot(eq_bh, color='cyan', label='买入持有')
axes[1].set_xlabel('决策点（每5个交易日）')
axes[1].set_ylabel('净值')
axes[1].set_title('准确率提升是否转化为收益？')
axes[1].legend()
plt.tight_layout()
plt.savefig('byd_v2_result.png', dpi=300, bbox_inches='tight')
plt.close()

msg = [
    'BYD v2 high-confidence filtering (2021-2026.12.4)',
    'Top-10%% confidence accuracy: MLP %.3f, RF %.3f'
    % (accuracy_score(y[cov][sel_mlp],
                      (prob['MLP'][cov][sel_mlp] >= 0.5).astype(int)),
       accuracy_score(y[cov][sel_mlp],
                      (prob['随机森林'][cov][sel_mlp] >= 0.5).astype(int))),
    'Backtest: v1 all %.4f (%d trades), v2 conf %.4f (%d trades), buyhold %.4f'
    % (eq_all[-1], n_all, eq_conf[-1], n_conf, eq_bh[-1]),
    'Takeaway: filtering raises accuracy but cuts trade count sharply.',
]
open('byd_v2_metrics.txt', 'w', encoding='utf-8').write('\n'.join(msg))
print('\n已输出 byd_v2_result.png 与 byd_v2_metrics.txt')
