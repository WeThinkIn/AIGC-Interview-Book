# 1728. 猫和老鼠 II

[力扣中国站原题](https://leetcode.cn/problems/cat-and-mouse-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

猫鼠交替在有墙网格上跳跃或停留，判断老鼠能否在一千步内先到食物并避开猫。

## 从食物反推老鼠能在限时内获胜的状态

预先列出双方各格的落点。把老鼠到达食物且未遇猫的状态放入队列，按步数反推。鼠回合只要存在一个已知必胜的后继即可，猫回合则要等所有落点都已证实对鼠有利。

## 为什么成立

每次移动都可反向枚举。按层处理时，鼠回合最先遇到的获胜后继给出最小步数，猫回合最后补齐的后继给出最坏步数。排除猫已获胜的前驱并在一千步停止扩展，队列恰好覆盖限时内鼠能保证获胜的状态。

## Python 3 实现

```python
from collections import deque


class Solution:
    def canMouseWin(self, grid, catJump, mouseJump):
        pos = {
            c: (i, j)
            for i, row in enumerate(grid)
            for j, c in enumerate(row)
            if c in "MCF"
        }
        cells = {
            (i, j): k
            for k, (i, j) in enumerate(
                (i, j)
                for i, row in enumerate(grid)
                for j, c in enumerate(row)
                if c != "#"
            )
        }

        def moves(jump):
            adj = []
            for i, j in cells:
                options = [cells[i, j]]
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    for step in range(1, jump + 1):
                        v = cells.get((i + step * di, j + step * dj))
                        if v is None:
                            break
                        options.append(v)
                adj.append(options)
            return adj

        mouse, cat = moves(mouseJump), moves(catJump)
        start = cells[pos["M"]], cells[pos["C"]], 0
        food = cells[pos["F"]]
        n = len(cells)
        pending = [[len(options) for options in cat] for _ in range(n)]
        q = deque()
        win = set()
        for c in range(n):
            if c != food:
                for turn in (0, 1):
                    win.add((food, c, turn))
                    q.append((food, c, turn, 0))
        while q:
            m, c, turn, d = q.popleft()
            if (m, c, turn) == start:
                return True
            if d == 1000:
                continue
            if turn:
                for p in mouse[m]:
                    if p != c and (p, c, 0) not in win:
                        win.add((p, c, 0))
                        q.append((p, c, 0, d + 1))
            else:
                for p in cat[c]:
                    if p == m or p == food or (m, p, 1) in win:
                        continue
                    pending[m][p] -= 1
                    if pending[m][p] == 0:
                        win.add((m, p, 1))
                        q.append((m, p, 1, d + 1))
        return False
```

时间为 O(V²D)，V 为可走格数，D 为每步最多选项数，辅助空间为 O(V²)。

## 边界与验证

原地等待也占一步。墙会阻断跳跃，老鼠可以越过猫，但落在猫所在格就输。循环拖延不能算老鼠获胜。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 记忆化 · 极小化极大

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
