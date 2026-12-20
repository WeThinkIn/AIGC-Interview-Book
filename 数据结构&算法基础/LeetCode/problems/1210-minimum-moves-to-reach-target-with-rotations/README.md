# 1210. 穿过迷宫的最少移动次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-reach-target-with-rotations/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

长度为二的蛇允许右移、下移或按限定方向旋转，求从左上水平位置走到右下水平位置的最少步数。

## 将蛇尾坐标与朝向合为搜索状态

以蛇尾位置和水平或竖直朝向唯一表示占用格子。分层搜索所有平移与旋转，平移检查新占用格，旋转要求扫过的方块没有障碍。

## 为什么成立

一个合法状态的后续选择只取决于蛇尾与朝向。每个动作成本都是一步，按照距离逐层扩展，第一次到达指定终态时步数最少。

## Python 3 实现

```python
class Solution:
    def minimumMoves(self, grid):
        n = len(grid)
        start = (0, 0, 0)
        seen = {start}
        q = [start]
        dist = 0
        while q:
            nxt = []

            def add(x, y, d):
                state = (x, y, d)
                if state not in seen:
                    seen.add(state)
                    nxt.append(state)

            for x, y, d in q:
                if (x, y, d) == (n - 1, n - 2, 0):
                    return dist
                if d == 0:
                    if y + 2 < n and not grid[x][y + 2]:
                        add(x, y + 1, 0)
                    if x + 1 < n and not grid[x + 1][y] and not grid[x + 1][y + 1]:
                        add(x + 1, y, 0)
                        add(x, y, 1)
                else:
                    if x + 2 < n and not grid[x + 2][y]:
                        add(x + 1, y, 1)
                    if y + 1 < n and not grid[x][y + 1] and not grid[x + 1][y + 1]:
                        add(x, y + 1, 1)
                        add(x, y, 0)
            q = nxt
            dist += 1
        return -1
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

同一位置的两种朝向不能合并。判定旋转时要检查完整的二乘二区域，不能只检查转完后的目标格。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
