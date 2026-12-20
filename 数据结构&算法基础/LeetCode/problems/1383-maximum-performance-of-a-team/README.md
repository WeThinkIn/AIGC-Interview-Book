# 1383. 最大的团队表现值

[力扣中国站原题](https://leetcode.cn/problems/maximum-performance-of-a-team/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

挑选至多 k 名工程师，最大化速度总和与最低效率的乘积。

## 按效率下限扫描并维护最快的 k 人

按效率从高到低扫描，用小根堆维护当前可选人员中最大的 k 个速度，并在每次加入后用当前效率计算候选值。

## 为什么成立

对于最优团队的最低效率，扫描完该效率组时必已见到所有队员。此时堆的速度和不会更小，且堆中成员的实际最低效率至少为当前值。每个候选都不会高估某个可行团队。

## Python 3 实现

```python
from heapq import heappush, heappushpop


class Solution:
    def maxPerformance(self, n, speed, efficiency, k):
        speeds = []
        total = best = 0
        for e, x in sorted(zip(efficiency, speed), reverse=True):
            if len(speeds) < k:
                heappush(speeds, x)
                total += x
            else:
                total += x - heappushpop(speeds, x)
            best = max(best, total * e)
        return best % 1000000007
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

必须先比较真实乘积，最后再取模。人数不足 k 时所有速度为正，选完即可。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
