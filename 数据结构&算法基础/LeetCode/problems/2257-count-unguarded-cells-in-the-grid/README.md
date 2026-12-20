# 2257. 统计网格图中没有被保卫的格子数

[力扣中国站原题](https://leetcode.cn/problems/count-unguarded-cells-in-the-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

墙和其他守卫会遮挡视线，求网格中无人看守且没有被占用的格子数。

## 从守卫沿四个方向标记视线

先标出所有墙和守卫，再从每个守卫往四个方向扫描到最近阻挡。只在空格第一次变成受保护时减少未被保护的格子数。

## 为什么成立

一个格子每个方向至多被该方向最近的守卫看到，因而最多被四条视线经过。标记的并集恰好是至少一名守卫能够看到的所有空格。

## Python 3 实现

```python
class Solution:
    def countUnguarded(self, m, n, guards, walls):
        cells = [bytearray(n) for _ in range(m)]
        for r, c in guards:
            cells[r][c] = 2
        for r, c in walls:
            cells[r][c] = 2
        left = m * n - len(guards) - len(walls)
        for r, c in guards:
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                i, j = r + dr, c + dc
                while 0 <= i < m and 0 <= j < n and cells[i][j] != 2:
                    if cells[i][j] == 0:
                        cells[i][j] = 1
                        left -= 1
                    i += dr
                    j += dc
        return left
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

已受保护的格子不挡视线。墙和守卫都不属于需要统计的空格。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
