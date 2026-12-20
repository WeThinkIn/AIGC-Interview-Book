# 2594. 修车的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-repair-cars/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

多个工人同时修车，耗时是等级乘修车数的平方，求全部修完的最短时间。

## 合并同等级工人，二分最早完工时间

按等级统计人数。给定时长，先整除等级再取整数平方根即是单人产能，乘人数后累加。二分首次能修完全部车辆的时刻。

## 为什么成立

各工人独立工作，给定时限内最大可修数量就是各自产能之和。该总量随时间单调不减，因此首次达标的时刻就是最优解。

## Python 3 实现

```python
from collections import Counter
from math import isqrt


class Solution:
    def repairCars(self, ranks, cars):
        freq = Counter(ranks)
        lo, hi = 0, min(freq) * cars * cars
        while lo < hi:
            mid = (lo + hi) // 2
            done = 0
            for rank, cnt in freq.items():
                done += cnt * isqrt(mid // rank)
                if done >= cars:
                    break
            if done >= cars:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n+u log T)，u 为等级数，T 为单个最快工人的总工时，辅助空间为 O(u)。

## 边界与验证

用整数平方根规避临界点的浮点误差。最快工人独自完成所需的时间可作上界。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
