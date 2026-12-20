# 240. 搜索二维矩阵 II

[中国站原题](https://leetcode.cn/problems/search-a-2d-matrix-ii/) · 矩阵 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764032625/)已核对 130/130 个用例。运行时间 153 ms，击败 **41.86%**，内存 25.1 MB，击败 75.23%。 [查看同语言对比](../../官方判题.md)

矩阵各行从左到右递增，各列从上到下递增，判断目标是否存在。

## 从右上角逐行或逐列排除

从右上角开始。当前值过小时，它左侧整行都更小，向下移动。当前值过大时，它下方整列都更大，向左移动。

## 为什么成立

每次比较至少排除当前候选矩形的一整行或一整列，且被排除区域中不可能有目标。最多向下 m 次、向左 n 次。

## Python 3

```python
class Solution:
    def searchMatrix(self, matrix: list[list[int]], target: int) -> bool:
        i, j = 0, len(matrix[0]) - 1
        while i < len(matrix) and j >= 0:
            x = matrix[i][j]
            if x == target:
                return True
            if x < target:
                i += 1
            else:
                j -= 1
        return False
```

时间为 O(m+n)，辅助空间为 O(1)。

## 对照实现 · 按行二分并缩小可选列范围

逐行做二分搜索。当前行首个大于目标的元素所在列以及更右的所有列，下一行都不再需要检查。

每行二分前确认尚未排除的末项不小于目标，所以插入点一定在有效下标范围内。按列递增可安全缩短后续搜索区间。

时间为 O(m log(n+1))，辅助空间为 O(1)。m 表示行数，n 表示列数。单行搜索可调用内建二分，接近正方形时阶梯搜索的渐近上界更好。

```python
from bisect import bisect_left


class Solution:
    def searchMatrix(self, matrix, target):
        end = len(matrix[0])
        for row in matrix:
            if row[0] > target:
                break
            if row[end - 1] < target:
                continue
            end = bisect_left(row, target, 0, end)
            if row[end] == target:
                return True
            if not end:
                break
        return False
```

## 边界与验证

与第 74 题不同，相邻行的数值范围可以重叠。直接展开成一维数组未必有序。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 旋转图像](../0048-rotate-image/README.md) · [下一题 · 相交链表](../0160-intersection-of-two-linked-lists/README.md)
