# LCR 121. 寻找目标值 - 二维数组

[力扣中国站原题](https://leetcode.cn/problems/er-wei-shu-zu-zhong-de-cha-zhao-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

矩阵各行从左到右递增，各列从上到下递增，判断目标是否存在。

## 从右上角逐行或逐列排除

从右上角开始。当前值过小时，它左侧整行都更小，向下移动。当前值过大时，它下方整列都更大，向左移动。

## 为什么成立

每次比较至少排除当前候选矩形的一整行或一整列，且被排除区域中不可能有目标。最多向下 m 次、向左 n 次。

## Python 3 实现

```python
class Solution:
    def findTargetIn2DPlants(self, matrix: list[list[int]], target: int) -> bool:
        if not matrix:
            return False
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

## 边界与验证

与第 74 题不同，相邻行的数值范围可以重叠。直接展开成一维数组未必有序。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 分治 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
