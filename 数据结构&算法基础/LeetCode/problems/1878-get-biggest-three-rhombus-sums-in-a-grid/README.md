# 1878. 矩阵中最大的三个菱形和

[力扣中国站原题](https://leetcode.cn/problems/get-biggest-three-rhombus-sums-in-a-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求网格中所有菱形边界和里最大的三个不同值，单个格子也算一种菱形。

## 用两组斜线前缀和常数时间求菱形周长和

分别沿左上到右下、右上到左下建立累积和。固定顶点和半径，用四个斜线段差得到边界和，维护最多三个不同的大值。

## 为什么成立

每条斜线差都含下端点而不含上端点，四边相加会漏掉顶点并多算一次底点，补顶减底即使每个边界格恰好一次。枚举所有合法半径即可覆盖全部菱形。

## Python 3 实现

```python
class Solution:
    def getBiggestThree(self, grid):
        m, n = len(grid), len(grid[0])
        dr = [[0] * (n + 2) for _ in range(m + 1)]
        dl = [[0] * (n + 2) for _ in range(m + 1)]
        top = set()
        for i, row in enumerate(grid, 1):
            for j, x in enumerate(row, 1):
                dr[i][j] = x + dr[i - 1][j - 1]
                dl[i][j] = x + dl[i - 1][j + 1]
                top.add(x)
                if len(top) > 3:
                    top.remove(min(top))
        for i in range(1, m - 1):
            for j in range(2, n):
                for r in range(1, min((m - i) // 2, j - 1, n - j) + 1):
                    mid = i + r
                    bottom = mid + r
                    score = dr[mid][j + r] - dr[i][j] + dl[mid][j - r] - dl[i][j]
                    score += (
                        dr[bottom][j] - dr[mid][j - r] + dl[bottom][j] - dl[mid][j + r]
                    )
                    score += grid[i - 1][j - 1] - grid[bottom - 1][j - 1]
                    top.add(score)
                    if len(top) > 3:
                        top.remove(min(top))
        return sorted(top, reverse=True)
```

时间为 O(mn·min(m,n))，辅助空间为 O(mn)。

## 边界与验证

半径零的格子单独加入。只有不足三个不同的和时全部返回，按降序排列。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
