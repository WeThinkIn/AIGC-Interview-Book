# 304. 二维区域和检索 - 矩阵不可变

[力扣中国站原题](https://leetcode.cn/problems/range-sum-query-2d-immutable/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/range-sum-query-2d-immutable/submissions/764040497/)已核对 22/22 个用例。运行时间 81 ms，击败 **98.12%**，内存 33.2 MB，击败 36.93%。 [查看同语言对比](../../官方判题.md)

给定不再改动的矩阵，多次计算指定闭矩形内的数值总和。

## 二维前缀和配合四角容斥

额外保留一行一列零。构建时把当前行的前缀和加到上一行的同列前缀。查询时取右下角的大矩形，减去上方和左方两条带。

## 为什么成立

上方与左方的交叠部分被减去了两次，需要加回一次。四个前缀的组合恰好让指定矩形内的每个位置保留一次。

## Python 3 实现

```python
class NumMatrix:
    def __init__(self, matrix):
        cols = len(matrix[0]) if matrix else 0
        self.sums = [[0] * (cols + 1)]
        for row in matrix:
            line = [0]
            running = 0
            prev = self.sums[-1]
            for j, x in enumerate(row, 1):
                running += x
                line.append(running + prev[j])
            self.sums.append(line)

    def sumRegion(self, row1, col1, row2, col2):
        a = self.sums[row1]
        b = self.sums[row2 + 1]
        return b[col2 + 1] - b[col1] - a[col2 + 1] + a[col1]
```

时间为 预处理 O(mn)，每次查询 O(1)，辅助空间为 O(mn)。

## 边界与验证

右下角的行号、列号都要加一。单格和从首行首列开始的查询可以使用相同公式。

本地通过 1 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
