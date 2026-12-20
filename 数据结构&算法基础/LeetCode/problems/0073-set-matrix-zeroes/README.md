# 73. 矩阵置零

[中国站原题](https://leetcode.cn/problems/set-matrix-zeroes/) · 矩阵 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764027627/)已核对 215/215 个用例。运行时间 6 ms，击败 **62.03%**，内存 20.5 MB，击败 45.77%。 [查看同语言对比](../../官方判题.md)

把原矩阵中含有零的每行、每列都原地置零。

## 借用首行和首列记录清零标记

先分别记下首行和首列最初是否有零。再扫描内部区域，把发现的零投影到对应行首和列首。根据标记处理内部，最后处理首行和首列。

## 为什么成立

标记阶段只写边界，未处理的内部格仍保留原值。清零阶段只读标记，不会把新产生的零继续扩散。首行首列的独立标记消除了左上角的二义性。

## Python 3

```python
class Solution:
    def setZeroes(self, matrix: list[list[int]]) -> None:
        first_row = 0 in matrix[0]
        first_col = any(row[0] == 0 for row in matrix)
        rows, cols = len(matrix), len(matrix[0])
        for i in range(1, rows):
            for j in range(1, cols):
                if matrix[i][j] == 0:
                    matrix[i][0] = matrix[0][j] = 0
        for i in range(1, rows):
            for j in range(1, cols):
                if matrix[i][0] == 0 or matrix[0][j] == 0:
                    matrix[i][j] = 0
        if first_row:
            for j in range(cols):
                matrix[0][j] = 0
        if first_col:
            for row in matrix:
                row[0] = 0
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

单行矩阵或单列矩阵也要保留最初的标记。如果边扫描边把整行清零，可能误清整张矩阵。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 缺失的第一个正数](../0041-first-missing-positive/README.md) · [下一题 · 螺旋矩阵](../0054-spiral-matrix/README.md)
