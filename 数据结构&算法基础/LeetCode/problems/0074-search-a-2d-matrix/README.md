# 74. 搜索二维矩阵

[中国站原题](https://leetcode.cn/problems/search-a-2d-matrix/) · 二分查找 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764029636/)已核对 133/133 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 82.55%。 [查看同语言对比](../../官方判题.md)

每行有序且下一行首元素大于上一行末元素，判断矩阵中是否包含目标。

## 把矩阵看成虚拟有序数组

对区间 [0,mn) 做二分，不实际展开矩阵。虚拟下标 mid 通过整除列数和取余还原为行列坐标。

## 为什么成立

行内有序和行间严格分离同时成立，行优先读出的序列整体有序。二分结束时第一个不小于目标的位置是唯一可能的命中点。

## Python 3

```python
class Solution:
    def searchMatrix(self, matrix, target):
        n = len(matrix[0])
        lo, hi = 0, len(matrix) * n
        while lo < hi:
            mid = (lo + hi) // 2
            if matrix[mid // n][mid % n] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo < len(matrix) * n and matrix[lo // n][lo % n] == target
```

时间为 O(log(mn))，辅助空间为 O(1)。

## 边界与验证

边界可能等于 mn，访问矩阵前应先判越界。只有行列分别有序时应采用第 240 题的排除法。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 搜索插入位置](../0035-search-insert-position/README.md) · [下一题 · 在排序数组中查找元素的第一个和最后一个位置](../0034-find-first-and-last-position-of-element-in-sorted-array/README.md)
