# 154. 寻找旋转排序数组中的最小值 II

[力扣中国站原题](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array-ii/submissions/764038555/)已核对 194/194 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 86.22%。 [查看同语言对比](../../官方判题.md)

从由非降数组旋转得到的序列中找出最小元素，允许重复值。

## 比较中点与右端点，重复时只收缩一格

中点较大时最小值一定落在其右侧，中点较小时保留左侧和中点。若与右端值相同，则只排除右端的一个副本。

## 为什么成立

无论中点与右端点的大小关系如何，缩短后的区间都保留至少一份最小值。相等时中点已经保存了与右端相同的值，删除右端安全。

## Python 3 实现

```python
class Solution:
    def findMin(self, stock):
        lo, hi = 0, len(stock) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if stock[mid] < stock[hi]:
                hi = mid
            elif stock[mid] > stock[hi]:
                lo = mid + 1
            else:
                hi -= 1
        return stock[lo]
```

时间为 无重复时 O(log n)，最坏 O(n)，辅助空间为 O(1)。

## 边界与验证

含大量相同值时可能无法一次排除半段，因此最坏时间为线性。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
