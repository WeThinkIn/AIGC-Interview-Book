# 378. 有序矩阵中第 K 小的元素

[力扣中国站原题](https://leetcode.cn/problems/kth-smallest-element-in-a-sorted-matrix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/kth-smallest-element-in-a-sorted-matrix/submissions/764046517/)已核对 87/87 个用例。运行时间 0 ms，击败 **100.00%**，内存 22.4 MB，击败 99.49%。 [查看同语言对比](../../官方判题.md)

在行列均非降序的方阵中找到按重复次数计数的第 k 小值。

## 值域二分与阶梯计数

二分候选值。从右上角起，每行向左退到最后一个不大于候选值的位置，把这一段的数量加到总数中。

## 为什么成立

列也有序，因此下一行的有效右边界只会左移，整轮计数仅走线性步数。累计数量首次达到 k 的最小整数恰为第 k 小值。

## Python 3 实现

```python
class Solution:
    def kthSmallest(self, matrix, k):
        n = len(matrix)
        lo, hi = matrix[0][0], matrix[-1][-1]
        while lo < hi:
            mid = (lo + hi) // 2
            j = n - 1
            count = 0
            for row in matrix:
                while j >= 0 and row[j] > mid:
                    j -= 1
                count += j + 1
            if count >= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n log(V+1))，V 为最大值与最小值之差，辅助空间为 O(1)。

## 边界与验证

计数等于 k 时仍要保留中点并继续向左收缩，防止中点恰好处在两个矩阵取值之间。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
