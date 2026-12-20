# 85. 最大矩形

[力扣中国站原题](https://leetcode.cn/problems/maximal-rectangle/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/maximal-rectangle/submissions/764035689/)已核对 76/76 个用例。运行时间 28 ms，击败 **98.15%**，内存 24.1 MB，击败 95.37%。 [查看同语言对比](../../官方判题.md)

求二进制矩阵中只包含字符 1 的最大矩形面积。

## 逐行把全一矩形转成柱状图

为每列维护截至当前行向上的连续 1 高度。每读一行，用单调栈在这一排高度中找最大矩形。末尾添一根零高柱，使仍未结算的正高度出栈。

## 为什么成立

每个全一矩形都以某一行为底边。固定底边后，一段列区间允许的最大高度等于区间最矮柱。遇到更矮的右边界时出栈即可结算对应宽度；等高柱中最左的一根最终会得到完整宽度。

## Python 3 实现

```python
class Solution:
    def maximalRectangle(self, matrix: list[list[str]]) -> int:
        cols = len(matrix[0])
        heights = [0] * (cols + 1)
        best = 0
        for row in matrix:
            stack = [-1]
            for j in range(cols + 1):
                if j < cols:
                    heights[j] = heights[j] + 1 if row[j] == "1" else 0
                while heights[stack[-1]] > heights[j]:
                    h = heights[stack.pop()]
                    area = h * (j - stack[-1] - 1)
                    if area > best:
                        best = area
                stack.append(j)
        return best
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

栈底 −1 同时表示左侧虚拟边界，所索引的末尾高度始终为零。格子存放的是字符，不能与整数 1 比较。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
