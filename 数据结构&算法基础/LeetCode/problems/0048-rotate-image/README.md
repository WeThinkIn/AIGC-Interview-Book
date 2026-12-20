# 48. 旋转图像

[中国站原题](https://leetcode.cn/problems/rotate-image/) · 矩阵 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/rotate-image/submissions/764027716/)已核对 21/21 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 84.95%。 [查看同语言对比](../../官方判题.md)

把 n 阶方阵原地顺时针旋转 90 度。

## 先上下翻转，再对主对角线转置

先把行序倒置，再交换主对角线下方每个元素与其对称位置的元素。每对只交换一次。

## 为什么成立

原坐标 (i,j) 首先变成 (n−1−i,j)，再转置为 (j,n−1−i)，恰好是顺时针旋转的目标坐标。

## Python 3

```python
class Solution:
    def rotate(self, matrix: list[list[int]]) -> None:
        matrix.reverse()
        for i in range(len(matrix)):
            for j in range(i):
                matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
```

时间为 O(n²)，辅助空间为 O(1)。

## 边界与验证

如果先转置再上下翻转，得到逆时针旋转。主对角线无需交换，遍历整个方阵会把每对位置换回去。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 螺旋矩阵](../0054-spiral-matrix/README.md) · [下一题 · 搜索二维矩阵 II](../0240-search-a-2d-matrix-ii/README.md)
