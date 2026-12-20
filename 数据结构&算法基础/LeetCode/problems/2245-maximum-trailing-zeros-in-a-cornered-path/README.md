# 2245. 转角路径的乘积中最多能有几个尾随零

[力扣中国站原题](https://leetcode.cn/problems/maximum-trailing-zeros-in-a-cornered-path/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

网格路径最多转一次直角，求路径上所有数的乘积最多有多少个十进制尾零。

## 枚举拐点并累计四个方向上的二、五因子

预处理每个取值中二和五的指数，先求列总量，再逐行扫描。水平两段包括拐点，竖直两段不包括它，组合四种转向并取二与五总数的较小值。

## 为什么成立

扩展到网格边界只会增加或维持因子数量，不会降低尾零数。故总有一条最优路径的两臂都到达边缘。枚举拐点与方向即可覆盖它，每一对二和五恰好形成一个十。

## Python 3 实现

```python
class Solution:
    def maxTrailingZeros(self, grid):
        m, n = len(grid), len(grid[0])
        factors = [(0, 0)] * 1001
        for x in range(1, 1001):
            a = (x & -x).bit_length() - 1
            b = 1 + factors[x // 5][1] if x % 5 == 0 else 0
            factors[x] = (a, b)
        col2 = [0] * n
        col5 = [0] * n
        for row in grid:
            for j, x in enumerate(row):
                a, b = factors[x]
                col2[j] += a
                col5[j] += b
        up2 = [0] * n
        up5 = [0] * n
        best = 0
        for row in grid:
            right2 = right5 = 0
            for x in row:
                a, b = factors[x]
                right2 += a
                right5 += b
            left2 = left5 = 0
            for j, x in enumerate(row):
                a, b = factors[x]
                u, v = up2[j], up5[j]
                d, e = col2[j] - u - a, col5[j] - v - b
                left2 += a
                left5 += b
                best = max(
                    best,
                    min(u + left2, v + left5),
                    min(u + right2, v + right5),
                    min(d + left2, e + left5),
                    min(d + right2, e + right5),
                )
                right2 -= a
                right5 -= b
                up2[j] += a
                up5[j] += b
        return best
```

时间为 O(mn + U)，U 为格子值上界，辅助空间为 O(n + U)。

## 边界与验证

拐点只算一次。竖直或水平的一臂可以为空，单行单列也能得到正确结果。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
