# 2556. 二进制矩阵中翻转最多一次使路径不连通

[力扣中国站原题](https://leetcode.cn/problems/disconnect-path-in-a-binary-matrix-by-at-most-one-flip/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在只能向右或向下的二进制网格中，判断能否至多翻转一个非端点格让起终点断开。

## 双向筛选完整路径上的必经格

正向扫描删去起点到不了的格子，反向扫描再删去到不了终点的格子。按行号与列号之和统计剩余格子数。

## 为什么成立

每条完整路径在每条反对角线上恰好经过一格。若中间某层只剩一格，翻掉它即可。若每层都有多个可用格，任取一格都能找到经过同层另一格的完整路径。

## Python 3 实现

```python
class Solution:
    def isPossibleToCutPath(self, grid):
        m, n = len(grid), len(grid[0])
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if (
                    x
                    and (i or j)
                    and not ((i and grid[i - 1][j]) or (j and row[j - 1]))
                ):
                    row[j] = 0
        if not grid[-1][-1]:
            return True
        count = [0] * (m + n - 1)
        for i in range(m - 1, -1, -1):
            row = grid[i]
            for j in range(n - 1, -1, -1):
                if not row[j]:
                    continue
                if (
                    (i == m - 1 and j == n - 1)
                    or (i + 1 < m and grid[i + 1][j])
                    or (j + 1 < n and row[j + 1])
                ):
                    count[i + j] += 1
                else:
                    row[j] = 0
        return 1 in count[1:-1]
```

时间为 O(mn)，辅助空间为 O(m+n)。

## 边界与验证

原本不连通时无需操作。起终点所在层不参加判断。实现会在输入网格上清除无效格。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
