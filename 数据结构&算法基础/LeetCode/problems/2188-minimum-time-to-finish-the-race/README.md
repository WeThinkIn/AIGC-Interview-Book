# 2188. 完成比赛的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-finish-the-race/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

同一轮胎连续跑圈耗时按倍率增加，换胎需要固定时间，求完成指定圈数的最短总时间。

## 剪去不划算的连续圈数后按换胎点分段

预处理同一条轮胎连续使用 j 圈的最低累计用时。当单圈已不快于换胎加最快首圈时停止。再枚举最后一段长度，用此前最短总时间、换胎费和末段耗时转移。

## 为什么成立

从单圈耗时达到阈值起，旧胎此后的每一圈都至少和换胎加最快首圈一样慢。把这一段余下的圈次逐圈换成最快新胎不会增加费用，因而只用保留的段长就能构成最优解。枚举最后一次换胎的位置可覆盖全部这类方案。

## Python 3 实现

```python
class Solution:
    def minimumFinishTime(self, tires, changeTime, numLaps):
        inf = float("inf")
        best = [inf] * (numLaps + 1)
        bound = min(t[0] for t in tires) + changeTime
        length = 0
        for lap, ratio in tires:
            s = i = 0
            while lap < bound and i < numLaps:
                s += lap
                i += 1
                if s < best[i]:
                    best[i] = s
                lap *= ratio
            length = max(length, i)
        dp = [-changeTime] + [inf] * numLaps
        for i in range(1, numLaps + 1):
            dp[i] = changeTime + min(
                dp[i - j] + best[j] for j in range(1, min(i, length) + 1)
            )
        return dp[-1]
```

时间为 O((m + n)L)，m 为轮胎种数，n 为圈数，L 为保留的最长连续圈数，辅助空间为 O(n)。

## 边界与验证

第一段不应支付换胎费，所以令空前缀费用为换胎费的相反数。倍率至少为二，可用段长只有对数级。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
