# 1883. 准时抵达会议现场的最小跳过休息次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-skips-to-arrive-at-meeting-on-time/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

各段之间默认休息到下一整点，求在会议前抵达所需跳过休息的最少次数。

## 用路程单位精确记录休息后的最早到达时间

把时间统一乘以速度，整点对应速度的整数倍。对每段维护使用不同跳过次数的最短耗时，选择正常等待向上取整或消耗一次跳过并直接前进。

## 为什么成立

固定跳过次数时，更早到达总不会使后续更差。每次段间休息只有两种选择，取较小者即为最早到达时间，最后按跳过次数升序找首个可行状态。

## Python 3 实现

```python
class Solution:
    def minSkips(self, dist, speed, hoursBefore):
        deadline = speed * hoursBefore
        if sum(dist) > deadline:
            return -1
        n = len(dist)
        dp = [0] + [deadline + 1] * (n - 1)
        for i in range(n - 1):
            d = dist[i]
            for j in range(i + 1, -1, -1):
                wait = (dp[j] + d + speed - 1) // speed * speed
                dp[j] = min(wait, dp[j - 1] + d) if j else wait
        return next(j for j, t in enumerate(dp) if t + dist[-1] <= deadline)
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

终点没有休息。若全程不停也超时，直接返回负一。整数运算能避免恰好整点时的浮点误差。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
