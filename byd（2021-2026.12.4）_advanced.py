# -*- coding: utf-8 -*-
"""
比亚迪股票预测 · 进阶版（2021-2026.12.4）
方法升级：时间序列滚动验证 + 涨跌二分类 + 概率择时 + 含交易成本的策略回测

与原版的区别：
1. 原版：随机切分 + 回归预测收益率 + 只看 MSE/MAE；存在前视偏差，误差无法对应交易决策。
2. 进阶版：
   - TimeSeriesSplit 滚动切分，训练永远在测试之前，杜绝信息穿越；
   - 目标改为"未来 5 个交易日收益是否为正"的二分类，直接对应"买/不买"；
   - 用概率输出驱动择时：只在上涨概率 >= 0.5 时入场，其余时间空仓；
   - 还原 2025-07-29 除权跳空，避免把除权误学成暴跌；
   - 用样本外（out-of-fold）预测做回测，计入双边成本，并与随机择时基准对比。

数据文件：byd（2021-2026.12.4）.csv
输出：byd_advanced_result.png、byd_advanced_metrics.txt
"""

import csv

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DATA_FILE = 'byd（2021-2026.12.4）.csv'
HORIZON = 5
COST = 0.002
SPLITS = 5
THRESHOLD = 0.5


# ===== 第1步：读取数据并还原除权跳空 =====
def load_close(path):
    rows = list(csv.reader(open(path, encoding='utf-8-sig')))
    body = rows[1:]
    dates = [r[0] for r in body]
    close = np.array([float(r[4]) for r in body])
    volume = np.array([float(r[5]) for r in body])
    return dates, close, volume


def adjust_splits(close, threshold=-0.30):
    adj = close.astype(float).copy()
    ret = adj[1:] / adj[:-1] - 1
    events = []
    for i in np.where(ret < threshold)[0]:
        t = i + 1
        factor = adj[t] / adj[t - 1]
        adj[:t] *= factor
        events.append((t, factor))
    return adj, events


# ===== 第2步：构造只使用 t 时刻及之前信息的特征 =====
def ema(series, days):
    out = series.copy()
    for i in range(len(series)):
        if i >= days:
            out[i] = ((days - 1) * out[i - 1] + 2 * series[i]) / (days + 1)
    return out


def build_features(close, volume):
    n = len(close)
    e15 = ema(close, 15)
    daily = np.zeros(n)
    daily[1:] = close[1:] / close[:-1] - 1
    X = np.zeros((n, 7))
    for t in range(n):
        if t >= 5:
            X[t, 0] = (close[t] - close[t - 5]) / close[t - 5] * 100
        if t >= 10:
            X[t, 1] = (close[t] - close[t - 10]) / close[t - 10] * 100
        if t >= 20:
            X[t, 2] = (close[t] - close[t - 20]) / close[t - 20] * 100
        X[t, 3] = (close[t] - e15[t]) / e15[t] * 100 if e15[t] != 0 else 0.0
        lo = max(0, t - 4)
        X[t, 4] = np.std(daily[lo:t + 1]) * 100
        if t >= 5 and volume[t - 5:t].mean() > 0:
            X[t, 5] = volume[t] / volume[t - 5:t].mean() - 1
        if t >= 20:
            X[t, 6] = (close[t] - close[t - 3]) / close[t - 3] * 100
    return X


dates, raw_close, volume = load_close(DATA_FILE)
close, events = adjust_splits(raw_close)
print('样本数:', len(close), '| 除权还原:',
      [(dates[t], round(f, 4)) for t, f in events])

X_all = build_features(close, volume)
fwd_ret = np.full(len(close), np.nan)
y_all = np.full(len(close), -1, dtype=int)
for t in range(20, len(close) - HORIZON):
    fwd_ret[t] = close[t + HORIZON] / close[t] - 1
    y_all[t] = 1 if fwd_ret[t] > 0 else 0

valid = np.where(y_all >= 0)[0]
X, y, fwd = X_all[valid], y_all[valid], fwd_ret[valid]
print('有效样本:', len(X), '| 上涨占比: %.1f%%' % (y.mean() * 100))


# ===== 第3步：滚动窗口验证（训练在前，测试在后） =====
models = {
    'MLP 神经网络': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', MLPClassifier(hidden_layer_sizes=(32,), activation='relu',
                              solver='adam', alpha=1e-3, max_iter=1200,
                              random_state=33))]),
    '逻辑回归': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=33))]),
    '基准（永远看涨）': DummyClassifier(strategy='constant', constant=1),
}

tscv = TimeSeriesSplit(n_splits=SPLITS)
pred = {name: np.full(len(y), -1, dtype=int) for name in models}
prob = {name: np.full(len(y), np.nan) for name in models}
for fold, (tr, te) in enumerate(tscv.split(X), 1):
    for name, model in models.items():
        m = Pipeline(model.steps) if isinstance(model, Pipeline) else model
        m.fit(X[tr], y[tr])
        pred[name][te] = m.predict(X[te])
        prob[name][te] = m.predict_proba(X[te])[:, 1]
    print('第 %d 折: 训练 %d, 测试 %d, 测试区间 %s ~ %s'
          % (fold, len(tr), len(te), dates[valid[te[0]]], dates[valid[te[-1]]]))

covered = np.where(pred['MLP 神经网络'] >= 0)[0]
results = {}
for name in models:
    yt = y[covered]
    p = pred[name][covered]
    results[name] = {
        'accuracy': accuracy_score(yt, p),
        'precision': precision_score(yt, p, zero_division=0),
        'recall': recall_score(yt, p, zero_division=0),
        'f1': f1_score(yt, p, zero_division=0),
        'cm': confusion_matrix(yt, p, labels=[0, 1]),
    }

print('\n===== 样本外分类结果（%d 个样本） =====' % len(covered))
for name, r in results.items():
    print('%-16s 准确率 %.4f | 精确率 %.4f | 召回率 %.4f | F1 %.4f'
          % (name, r['accuracy'], r['precision'], r['recall'], r['f1']))


# ===== 第4步：含交易成本的策略回测 =====
# 每 HORIZON 日一个决策点，避免持仓窗口重叠；
# 只在上涨概率 >= 阈值时入场，否则空仓（收益 0）。
step = HORIZON
t_points = covered[::step]
pos_in_covered = {t: i for i, t in enumerate(covered)}


def backtest(prob_array, threshold):
    eq, eq_bh = [1.0], [1.0]
    trades = wins = 0
    for t in t_points:
        r = fwd[t]
        eq_bh.append(eq_bh[-1] * (1 + r))
        if prob_array[t] >= threshold:
            eq.append(eq[-1] * max(1 + r - COST, 0.01))
            trades += 1
            wins += 1 if r > COST else 0
        else:
            eq.append(eq[-1])
    return eq, eq_bh, trades, wins


eq_mlp, eq_bh, trades_mlp, wins_mlp = backtest(prob['MLP 神经网络'], THRESHOLD)
eq_lr, _, trades_lr, wins_lr = backtest(prob['逻辑回归'], THRESHOLD)

# 随机择时基准：在相同决策点上随机选取与 MLP 相同比例的节点入场
rng = np.random.default_rng(42)
ratio = trades_mlp / len(t_points)
random_equities = []
for _ in range(20):
    mask = rng.random(len(t_points)) < ratio
    eq = 1.0
    for j, t in enumerate(t_points):
        if mask[j]:
            eq *= max(1 + fwd[t] - COST, 0.01)
    random_equities.append(eq)

print('\n===== 回测（%d 个决策点，双边成本 %.1f%%，概率阈值 %.2f） ====='
      % (len(t_points), COST * 100, THRESHOLD))
print('MLP 策略期末净值: %.4f | 逻辑回归: %.4f | 买入持有: %.4f'
      % (eq_mlp[-1], eq_lr[-1], eq_bh[-1]))
print('随机择时净值均值: %.4f (区间 %.4f ~ %.4f)'
      % (np.mean(random_equities), np.min(random_equities), np.max(random_equities)))
print('MLP 实际交易 %d 次 | 盈利 %d 次 | 单次胜率 %.1f%%'
      % (trades_mlp, wins_mlp,
         (wins_mlp / trades_mlp * 100) if trades_mlp else 0))


# ===== 第5步：输出图表与指标 =====
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

names = list(results.keys())
accs = [results[n]['accuracy'] for n in names]
bars = axes[0].bar(range(len(names)), accs,
                   color=['#4C78A8', '#F58518', '#BAB0AC'])
axes[0].axhline(0.5, color='grey', linestyle='--', linewidth=1)
axes[0].set_xticks(range(len(names)))
axes[0].set_xticklabels(names, fontsize=9)
axes[0].set_ylabel('准确率')
axes[0].set_ylim(0, 0.75)
axes[0].set_title('样本外分类准确率（时间序列滚动验证）')
for b, a in zip(bars, accs):
    axes[0].text(b.get_x() + b.get_width() / 2, a + 0.01, '%.3f' % a,
                 ha='center', fontsize=9)

axes[1].plot(range(len(eq_mlp)), eq_mlp, color='red',
             label='MLP 择时策略（含成本）')
axes[1].plot(range(len(eq_lr)), eq_lr, color='orange',
             label='逻辑回归择时策略')
axes[1].plot(range(len(eq_bh)), eq_bh, color='cyan', label='买入并持有')
axes[1].set_xlabel('决策点（每 5 个交易日）')
axes[1].set_ylabel('净值（初始 = 1.0）')
axes[1].set_title('样本外策略回测')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('byd_advanced_result.png', dpi=300, bbox_inches='tight')
plt.close()

cm = results['MLP 神经网络']['cm']
lines = [
    'BYD advanced model metrics (2021-2026.12.4)',
    'Validation: TimeSeriesSplit(n_splits=%d); target = positive 5-day forward return'
    % SPLITS,
    'Valid samples: %d; positive ratio: %.2f%%; round-trip cost: %.2f%%; '
    'probability threshold: %.2f'
    % (len(y), y.mean() * 100, COST * 100, THRESHOLD),
    '',
]
for name, r in results.items():
    lines.append('%s: accuracy=%.4f, precision=%.4f, recall=%.4f, F1=%.4f'
                 % (name, r['accuracy'], r['precision'], r['recall'], r['f1']))
lines += [
    '',
    'MLP confusion matrix [rows=actual 0/1, cols=predicted 0/1]:',
    str(cm.tolist()),
    '',
    'Backtest (%d decision points):' % len(t_points),
    '  MLP strategy final equity = %.4f (%d trades, win rate %.2f%%)'
    % (eq_mlp[-1], trades_mlp, wins_mlp / trades_mlp * 100 if trades_mlp else 0),
    '  Logistic regression final equity = %.4f (%d trades)'
    % (eq_lr[-1], trades_lr),
    '  Buy and hold final equity = %.4f' % eq_bh[-1],
    '  Random timing benchmark equity = %.4f avg (min %.4f, max %.4f)'
    % (np.mean(random_equities), np.min(random_equities), np.max(random_equities)),
    'Caveat: results are walk-forward out-of-fold, not true future trading; '
    'sample size is limited.',
]
open('byd_advanced_metrics.txt', 'w', encoding='utf-8').write('\n'.join(lines))
print('\n已输出 byd_advanced_result.png 与 byd_advanced_metrics.txt')
