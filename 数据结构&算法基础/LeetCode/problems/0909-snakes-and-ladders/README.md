# 909. 蛇梯棋

[力扣中国站原题](https://leetcode.cn/problems/snakes-and-ladders/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从编号一起步，每次掷出一到六并按规则至多传送一次，求到终点的最少次数。

## 将蛇形棋盘映射为等权图

从最下一行起交替改变读取方向，建立编号到传送终点的表。按掷骰次数从少到多访问可到达的位置。

## 为什么成立

每次掷骰和随后的传送合起来是一条等权边。广度优先搜索先找到的路径掷骰次数最少。

## Python 3 实现

```python
class Solution:
    def snakesAndLadders(self, board):
        n = len(board)
        cells = [0]
        for i, row in enumerate(reversed(board)):
            cells.extend(reversed(row) if i % 2 else row)
        end = n * n
        dist = [-1] * (end + 1)
        dist[1] = 0
        q = [1]
        for u in q:
            for landing in range(u + 1, min(end, u + 6) + 1):
                v = landing if cells[landing] < 0 else cells[landing]
                if v == end:
                    return dist[u] + 1
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return -1
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

不能在同一回合连跳。传送可能返回旧位置，记录到达距离可以避免环路。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
