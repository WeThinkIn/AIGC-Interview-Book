# 1263. 推箱子

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-move-a-box-to-their-target-location/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

玩家可自由行走但只能从箱子后面推动，求把箱子推到目标所需的最少次数。

## 先找玩家可达区域，再按推箱次数广度优先搜索

把箱子位置、上次推完后的玩家位置作为状态。把箱子当作障碍，先搜索玩家无需推动就能走到的区域，再枚举能从后方推动且前方空闲的方向。

## 为什么成立

一次推动后玩家必然位于箱子的原位置，故除初态外，每个箱子位置至多对应四种玩家位置。状态间每条边恰好代表一次推动，首次到达目标时所需次数最少。

## Python 3 实现

```python
class Solution:
    def minPushBox(self, grid):
        m, n = len(grid), len(grid[0])
        floor = set()
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                if c != "#":
                    floor.add((i, j))
                if c == "S":
                    player = i, j
                if c == "T":
                    goal = i, j
                if c == "B":
                    box = i, j
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
        q = [(box, player, 0)]
        seen = {(box, player)}
        for b, p, d in q:
            if b == goal:
                return d
            reach = {p}
            todo = [p]
            for i, j in todo:
                for x, y in directions:
                    v = (i + x, j + y)
                    if v != b and v in floor and v not in reach:
                        reach.add(v)
                        todo.append(v)
            i, j = b
            for x, y in directions:
                dest = i + x, j + y
                if dest in floor and (i - x, j - y) in reach and (dest, b) not in seen:
                    seen.add((dest, b))
                    q.append((dest, b, d + 1))
        return -1
```

时间为 O((mn)²)，辅助空间为 O(mn)。

## 边界与验证

仅检查箱子前方是否为空会漏掉玩家无法绕到后方的情况。队列耗尽仍未到达则返回负一。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
