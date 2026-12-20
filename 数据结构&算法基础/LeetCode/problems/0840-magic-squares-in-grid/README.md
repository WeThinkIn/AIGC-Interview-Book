# 840. 矩阵中的幻方

[力扣中国站原题](https://leetcode.cn/problems/magic-squares-in-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找出网格中所有由一到九组成的三阶幻方。

## 用中心五和八条线的和筛选

枚举左上角，先排除中心不为五的窗口，再验证九个值恰好覆盖一到九，最后检查三行、三列及两条对角线。

## 为什么成立

九数总和是四十五，每行和必须为十五。经过中心的四条线合计六十，除中心外各出现一次，中心重复三次，所以中心必为五。余下的八条等式直接给出充分条件。

## Python 3 实现

```python
class Solution:
    def numMagicSquaresInside(self, grid):
        answer = 0
        for i in range(len(grid) - 2):
            for j in range(len(grid[0]) - 2):
                if grid[i + 1][j + 1] != 5:
                    continue
                a, b, c = grid[i][j : j + 3]
                d, e, f = grid[i + 1][j : j + 3]
                g, h, t = grid[i + 2][j : j + 3]
                if {a, b, c, d, e, f, g, h, t} != set(range(1, 10)):
                    continue
                if (
                    a + b + c
                    == d + e + f
                    == g + h + t
                    == a + d + g
                    == b + e + h
                    == c + f + t
                    == a + e + t
                    == c + e + g
                    == 15
                ):
                    answer += 1
        return answer
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

只有行列和相等还不够，重复数值或超出一到九都必须排除。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
