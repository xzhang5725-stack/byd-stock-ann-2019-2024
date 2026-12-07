# -*- coding: utf-8 -*-
"""
基于人工神经网络的比亚迪股票收益预测 —— 2021-2026.12.4 数据更新版
数据文件：byd（2021-2026.12.4）.csv

代码来源：与 byd（2019-2024）.py 完全相同的 ANN 流程（RDP 多周期收益率 +
EMA 特征 + MLPRegressor）。唯一改动：将原代码中按 1448 条收盘价写死的切片
终点改为按数据量 N 动态计算，使同一套代码可适配任意长度的数据。

原代码切片终点与新公式对照（N 为收盘价条数，原数据 N=1448）：
    RDP5   [14:1441] -> [14 : N-7]
    RDP10  [9:1436]  -> [9  : N-12]
    RDP15  [4:1431]  -> [4  : N-17]
    EMA15  [20:1447] -> [20 : N-1]
    RDP    [15:1442] -> [15 : N-6]
    RDP20  不切片      -> 长度 N-21
所有特征与目标的最终长度均对齐为 N-21。
"""

# ===== 第1步：读取处理数据 =====
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv

f1 = csv.reader(open('byd（2021-2026.12.4）.csv', encoding='utf-8-sig'))
closeprice = [column[4] for column in f1]
del closeprice[0]
p = list(map(float, closeprice))
N = len(p)
print('收盘价样本数 N =', N)

# ===== 第2步：计算RDP和EMA =====
RDP5 = []
for i in range(len(p)):
    if i > 5:
        RDP5.append((p[i] - p[i-5]) / p[i-5] * 100)
RDP5 = RDP5[14:N-7]

RDP10 = []
for i in range(len(p)):
    if i > 10:
        RDP10.append((p[i-5] - p[i-10]) / p[i-10] * 100)
RDP10 = RDP10[9:N-12]

RDP15 = []
for i in range(len(p)):
    if i > 15:
        RDP15.append((p[i-10] - p[i-15]) / p[i-15] * 100)
RDP15 = RDP15[4:N-17]

RDP20 = []
for i in range(len(p)):
    if i > 20:
        RDP20.append((p[i-15] - p[i-20]) / p[i-20] * 100)

def get_EMA(cps, days):
    emas = cps.copy()
    for i in range(len(cps)):
        if i < 15:
            emas[i] = cps[i]
        if i >= 15:
            emas[i] = ((days-1) * emas[i-1] + 2 * cps[i]) / (days + 1)
    return emas

EMA = get_EMA(p, 15)
EMA15 = [p[i] - EMA[i] for i in range(len(p))]
EMA15 = EMA15[20:N-1]

p1 = get_EMA(p, 3)
RDP = []
for i in range(len(p1)):
    if i < len(p1) - 5:
        RDP.append((p1[i+5] - p1[i]) / p1[i] * 100)
RDP = RDP[15:N-6]

print('对齐后各特征长度:', len(RDP5), len(RDP10), len(RDP15), len(RDP20), len(EMA15), len(RDP))

# ===== 第3步：分割数据集 =====
data = pd.DataFrame()
data['RDP5'] = np.array(RDP5)
data['RDP10'] = np.array(RDP10)
data['RDP15'] = np.array(RDP15)
data['RDP20'] = np.array(RDP20)
data['EMA15'] = np.array(EMA15)
target = y = np.array(RDP)
X_train, X_test, y_train, y_test = train_test_split(data, target, random_state=33, test_size=0.1)
print('训练集个数:', len(X_train), '测试集个数:', len(X_test))
print('测试集目标前5项:', y_test[0:5])

# ===== 第4步：使用回归模型 =====
MLPlr = MLPRegressor(activation='logistic', learning_rate='invscaling', max_iter=365)
MLPlr.fit(X_train, y_train)
MLPlr_y_predict = MLPlr.predict(X_test)
mse = mean_squared_error(y_test, MLPlr_y_predict)
mae = mean_absolute_error(y_test, MLPlr_y_predict)
print('The MSE of MLP is: %.4f' % mse)
print('The MAE of MLP is: %.4f' % mae)

# ===== 第5步：可视化图表展示 =====
point = []
for i in range(len(X_test)):
    a = 1 + i
    point.append(a)
plt.figure(figsize=(10, 5))
plt.plot(point, MLPlr_y_predict, color='red', linestyle="-", label='Predicted values (MLP)')
plt.plot(point, y_test, color='cyan', linestyle="-", label='Actual values')
plt.xlabel('Test Data Points')
plt.ylabel('Normalized Target Value')
plt.legend()
plt.savefig('ANN_stock_2021_2026.png', dpi=300, bbox_inches='tight')
plt.show()
