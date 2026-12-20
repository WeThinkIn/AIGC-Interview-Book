# 1854. 人口最多的年份

[力扣中国站原题](https://leetcode.cn/problems/maximum-population-year/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

给定各人的出生年与死亡年，求在世人数最多的最早年份。

## 按出生和死亡年份做差分

在出生年加一，死亡年减一。按时间顺序累加年度变化量，只在人数严格超过历史最大值时更新年份。

## 为什么成立

每个人的贡献从出生年开始，到死亡年前一年结束，差分的前缀和正好是当年人口。相同人数时保持旧年份保证最早。

## Python 3 实现

```python
class Solution:
    def maximumPopulation(self, logs):
        delta = [0] * 101
        for l, r in logs:
            delta[l - 1950] += 1
            delta[r - 1950] -= 1
        best = cur = 0
        for i, x in enumerate(delta):
            cur += x
            if cur > best:
                year, best = i + 1950, cur
        return year
```

时间为 O(n+Y)，Y 为年份范围，辅助空间为 O(Y)。

## 边界与验证

死亡当年不计入人口。同年出生和死亡带来的变动可先合并。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 计数 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
