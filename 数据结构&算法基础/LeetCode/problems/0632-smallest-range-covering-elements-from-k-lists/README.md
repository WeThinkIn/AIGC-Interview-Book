# 632. 最小区间

[力扣中国站原题](https://leetcode.cn/problems/smallest-range-covering-elements-from-k-lists/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/smallest-range-covering-elements-from-k-lists/submissions/764150197/)已核对 95/95 个用例。运行时间 203 ms，击败 **92.03%**，内存 41.3 MB，击败 82.47%。 [查看同语言对比](../../官方判题.md)

求至少包含每个有序列表中一个数的最短闭区间。

## 维护每个有序列表的当前候选

每个列表贡献一个候选，最小堆维护左端点，另存当前最大值。每次只推进提供最小值的那个列表。

## 为什么成立

最小值不变时，向后推进其他列表只会保持或增加最大值，不可能得到更短区间。故可以安全地先替换最小值，直至对应列表耗尽。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def smallestRange(self, nums):
        heap = [(row[0], i, 0) for i, row in enumerate(nums)]
        heapify(heap)
        high = max(row[0] for row in nums)
        left, right = heap[0][0], high
        while True:
            x, i, j = heap[0]
            if high - x < right - left:
                left, right = x, high
            if left == right or j + 1 == len(nums[i]):
                break
            y = nums[i][j + 1]
            high = max(high, y)
            heapreplace(heap, (y, i, j + 1))
        return [left, right]
```

时间为 O(N log(k+1))，N 为元素总数，k 为列表数，辅助空间为 O(k)。

## 边界与验证

左端点单调不减，所以同长时保留最早遇到的区间即可得到更小的左端点。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
