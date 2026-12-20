# 1139. 最大的以 1 为边界的正方形

[力扣中国站原题](https://leetcode.cn/problems/largest-1-bordered-square/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

求四条边都由一组成的最大正方形面积，内部允许存在零。

## 用连续一的长度验证正方形四条边

为每个格子计算从它向左和向上延伸的连续一长度。以它为右下角时，两者较小值限定最大可能边长，只需再检查左边与上边。

## 为什么成立

四条边各自有至少边长个连续一，是合法正方形的充要条件。枚举所有右下角并排除不可能改善答案的边长，最大面积不会遗漏。

## Python 3 实现

```python
class Solution:
    def largest1BorderedSquare(self, grid):
        m, n = len(grid), len(grid[0])
        up = [[0] * n for _ in grid]
        left = [[0] * n for _ in grid]
        best = 0
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if not v:
                    continue
                up[i][j] = 1 + (up[i - 1][j] if i else 0)
                left[i][j] = 1 + (left[i][j - 1] if j else 0)
                side = min(up[i][j], left[i][j])
                while side > best:
                    if up[i][j - side + 1] >= side and left[i - side + 1][j] >= side:
                        best = side
                        break
                    side -= 1
        return best * best
```

时间为 O(mn·min(m,n))，辅助空间为 O(mn)。

## 边界与验证

全零时返回零。边长为一时四条边退化为同一个格子，仍然合法。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
