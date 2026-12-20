# 803. 打砖块

[力扣中国站原题](https://leetcode.cn/problems/bricks-falling-when-hit/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

连续敲掉指定位置的砖，分别统计每一步有多少其他砖因此失去到顶部的连接而掉落。

## 逆序补砖，只遍历新接到顶部的部分

先扣掉所有指定位置，把剩余网格中与顶行相连的砖标为稳定。逆序恢复时，只有新砖位于顶行或与稳定砖相邻才会触发搜索。记录这次新稳定的砖数减一。

## 为什么成立

正向断开连接的砖，恰好会在逆向补回关键位置时重新与顶部连通。逆向过程中稳定性只增不减，每块砖至多在一次搜索中被标记。q 是敲击次数。

## Python 3 实现

```python
class Solution:
    def hitBricks(self, grid, hits):
        m, n = len(grid), len(grid[0])
        board = [row[:] for row in grid]
        for i, j in hits:
            board[i][j] -= 1

        def attach(i, j):
            board[i][j] = 2
            stack = [(i, j)]
            count = 0
            while stack:
                x, y = stack.pop()
                count += 1
                for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= a < m and 0 <= b < n and board[a][b] == 1:
                        board[a][b] = 2
                        stack.append((a, b))
            return count

        for j in range(n):
            if board[0][j] == 1:
                attach(0, j)
        ans = [0] * len(hits)
        for k in range(len(hits) - 1, -1, -1):
            i, j = hits[k]
            board[i][j] += 1
            if board[i][j] != 1:
                continue
            if (
                i == 0
                or board[i - 1][j] == 2
                or (i + 1 < m and board[i + 1][j] == 2)
                or (j and board[i][j - 1] == 2)
                or (j + 1 < n and board[i][j + 1] == 2)
            ):
                ans[k] = attach(i, j) - 1
        return ans
```

时间为 O(mn+q)，辅助空间为 O(mn)。

## 边界与验证

空位置先减一，恢复时仍为零，因此不会凭空增加砖。补回的那块砖自身要扣除，题目只统计被它带落的其他砖。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
