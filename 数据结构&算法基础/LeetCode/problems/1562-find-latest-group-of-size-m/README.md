# 1562. 查找大小为 M 的最新分组

[力扣中国站原题](https://leetcode.cn/problems/find-latest-group-of-size-m/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

按给定次序将零翻成一，求仍然存在长度恰为 m 的极大连续一段的最后步数。

## 在目标连续段消失前记录时间

只维护每段左右端点的段长。新点会把两侧已有段合在一起，如果任一侧原长为 m，就记录这次合并前的时刻。

## 为什么成立

零位置的非零邻居必是已有连续段的端点，因此更新只需读取两端。除 m 等于总长外，任何目标段最终都会被扩张或合并，最后一次消失前就是最后存在的时刻。

## Python 3 实现

```python
class Solution:
    def findLatestStep(self, arr, m):
        n = len(arr)
        if n == m:
            return n
        sizes = [0] * (n + 2)
        last = -1
        for i, x in enumerate(arr):
            a, b = sizes[x - 1], sizes[x + 1]
            if a == m or b == m:
                last = i
            sizes[x - a] = sizes[x + b] = a + b + 1
        return last
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

循环下标从零开始，恰好等于当前翻转前已完成的步数。m 等于总长时目标段在最后一步形成且不会消失。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
