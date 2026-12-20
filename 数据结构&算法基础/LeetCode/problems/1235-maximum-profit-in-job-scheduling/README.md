# 1235. 规划兼职工作

[力扣中国站原题](https://leetcode.cn/problems/maximum-profit-in-job-scheduling/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

从有起止时间和报酬的若干工作中选出互不重叠的一组，求最大总报酬。

## 按结束时间保留利润刷新点

按结束时间排序，只保存累计最优收益上升时的结束时间与收益。尝试选取当前工作时，二分查找开始时刻之前已结束的最后一个记录。

## 为什么成立

任何包含当前工作的可行计划，前一段都必须不晚于当前开始时间结束。没有提升最优收益的记录可被更早且收益不低的计划替代，因此略去也不影响后续决策。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def jobScheduling(self, startTime, endTime, profit):
        jobs = sorted(zip(endTime, startTime, profit))
        ends = [0]
        dp = [0]
        for end, start, gain in jobs:
            value = dp[bisect_right(ends, start) - 1] + gain
            if value > dp[-1]:
                ends.append(end)
                dp.append(value)
        return dp[-1]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

工作结束瞬间可以开始下一项。相同结束时刻若有多次提升，右二分会选取最后一项。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
