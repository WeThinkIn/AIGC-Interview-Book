# 1219. 黄金矿工

[力扣中国站原题](https://leetcode.cn/problems/path-with-maximum-gold/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

从任一正值格出发，只能走向相邻的含金格且不能重复经过，求可收集的最多黄金。

## 回溯枚举不重复经过金矿的路径

尝试每个合法起点，进入一个格子时暂时将其清零，递归选择相邻格的最大后续收益，再恢复原值。

## 为什么成立

清零恰好禁止本条路径再次经过已用格，恢复后其他路径仍能使用它。每条合法路线都由唯一的起点和后续选择序列确定。

## Python 3 实现

```python
class Solution:
    def getMaximumGold(self, grid):
        m, n = len(grid), len(grid[0])

        def dig(i, j):
            v = grid[i][j]
            grid[i][j] = 0
            best = 0
            for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= x < m and 0 <= y < n and grid[x][y]:
                    best = max(best, dig(x, y))
            grid[i][j] = v
            return best + v

        return max(
            (dig(i, j) for i in range(m) for j in range(n) if grid[i][j]), default=0
        )
```

时间为 O(mn+g·3ᵍ)，g 为有黄金的格数，辅助空间为 O(g)。

## 边界与验证

最多只有二十五个含金格。可以随时停下，完全无金时返回零。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
