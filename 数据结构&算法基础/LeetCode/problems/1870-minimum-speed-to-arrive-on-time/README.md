# 1870. 准时到达的列车最小时速

[力扣中国站原题](https://leetcode.cn/problems/minimum-speed-to-arrive-on-time/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

前一趟列车到达后，下一趟只能在整点发车，求在给定时限内抵达的最小整数速度。

## 用百分之一小时作单位二分最低整数时速

前 n−1 段把行驶时间向上取整。最后一段直接用剩余时间乘速度比较距离，将时限转换成整百分之一小时，避免小数误差。

## 为什么成立

提高速度不会增加任一段的行驶和等待总时长，故可行性随速度单调。每段至多十万距离，速度达到一千万时前段各占一小时，末段至多百分之一小时，足以覆盖可能的最紧可行时限。

## Python 3 实现

```python
class Solution:
    def minSpeedOnTime(self, dist, hour):
        budget = round(hour * 100)
        if budget <= 100 * (len(dist) - 1):
            return -1

        def ok(v):
            whole = sum((dist[i] + v - 1) // v for i in range(len(dist) - 1))
            return (budget - 100 * whole) * v >= 100 * dist[-1]

        lo, hi = 1, 10**7
        while lo < hi:
            v = (lo + hi) // 2
            if ok(v):
                hi = v
            else:
                lo = v + 1
        return lo
```

时间为 O(n log V)，V=10⁷，辅助空间为 O(1)。

## 边界与验证

若总时限不超过 n−1 小时，就没有正时间留给末段。最后一段到达后无需再等到整点。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
