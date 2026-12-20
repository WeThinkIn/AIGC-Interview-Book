# 1675. 数组的最小偏移量

[力扣中国站原题](https://leetcode.cn/problems/minimize-deviation-in-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

偶数可减半、奇数可翻倍，求所有可达数组中最大值与最小值的最小差。

## 从各数的可达最大值开始逐步降低堆顶

先把所有奇数翻倍，让每个数处在可达最大值。用大根堆维护当前最大项，只要能减半就降低它，记录过程中最小极差。

## 为什么成立

每个数的其余可达值都沿减半链排列。最大值不变时降低其他元素只可能让最小值更低，想进一步改善极差必须先降低当前最大值。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def minimumDeviation(self, nums):
        heap = [-x if x % 2 == 0 else -2 * x for x in nums]
        heapify(heap)
        low = -max(heap)
        best = -heap[0] - low
        while heap[0] % 2 == 0:
            v = -heap[0] // 2
            heapreplace(heap, -v)
            if v < low:
                low = v
            best = min(best, -heap[0] - low)
        return best
```

时间为 O(n log U log n)，U 为原最大值，辅助空间为 O(n)。

## 边界与验证

如果最大项已是奇数，它不能再降低，此时停止。每次减半可能产生新的最小项。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 有序集合 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
