# 2528. 最大化城市的最小电量

[力扣中国站原题](https://leetcode.cn/problems/maximize-the-minimum-powered-city/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每个电站覆盖一定半径内的城市，允许增加指定数量的电站，求能实现的最大全局最低电量。

## 二分最低电量，用差分记录新增电站覆盖的终点

用前缀和计算各城初始电量。二分最低要求，从左往右检查，某城不足时就在仍能覆盖它的最右位置补齐缺口，并记录这些电站在后续哪一格失效。

## 为什么成立

处理到当前城时缺少的电量必须补上。新电站尽量放在右边不会破坏已满足的左侧城市，对后续覆盖范围也最远，所以贪心使用量最小。要求越高越难实现，可以二分。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def maxPower(self, stations, r, k):
        n = len(stations)
        prefix = list(accumulate(stations, initial=0))
        power = [prefix[min(n, i + r + 1)] - prefix[max(0, i - r)] for i in range(n)]

        def feasible(goal):
            expire = [0] * n
            added = used = 0
            for i, x in enumerate(power):
                added -= expire[i]
                deficit = goal - x - added
                if deficit > 0:
                    used += deficit
                    if used > k:
                        return False
                    added += deficit
                    end = i + 2 * r + 1
                    if end < n:
                        expire[end] += deficit
            return True

        lo = min(power)
        hi = lo + k
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if feasible(middle):
                lo = middle
            else:
                hi = middle - 1
        return lo
```

时间为 O(n log(k+2))，辅助空间为 O(n)。

## 边界与验证

最右位置若超出城市范围，就按最后一城放置，覆盖一直保留到数组末尾。半径为零时每批新增量只作用于当前格。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 队列 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
