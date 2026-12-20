# 913. 猫和老鼠

[力扣中国站原题](https://leetcode.cn/problems/cat-and-mouse/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

在无向图上，鼠先走并想进入洞，猫随后移动并试图抓住鼠，求双方最优时的胜负或平局。

## 从胜负已定的局面逆向传播

用鼠位置、猫位置和行动方描述状态。将鼠到洞和猫鼠相遇的状态入队。反向查找上一步，若能走到己方必胜局就标记胜利，若所有选择都已确定失败就标记失败。

## 为什么成立

只有存在获胜选择或所有选择均败时才确定前驱。传播终止后，未定状态没有直接获胜的走法，且总能选择另一个未定状态，因此双方可维持到重复局面。

## Python 3 实现

```python
from collections import deque


class Solution:
    def catMouseGame(self, graph):
        n = len(graph)
        win = [[[0, 0] for _ in graph] for _ in graph]
        remain = [
            [[len(graph[x]), len(graph[y]) - (0 in graph[y])] for y in range(n)]
            for x in range(n)
        ]
        q = deque()
        for y in range(1, n):
            for t in (0, 1):
                win[0][y][t] = 1
                win[y][y][t] = 2
                q.append((0, y, t))
                q.append((y, y, t))
        while q:
            x, y, t = q.popleft()
            who = win[x][y][t]
            prev = 1 - t
            if t == 1:
                parents = ((p, y) for p in graph[x])
            else:
                parents = ((x, p) for p in graph[y] if p)
            for a, b in parents:
                if win[a][b][prev]:
                    continue
                remain[a][b][prev] -= 1
                if who == prev + 1 or not remain[a][b][prev]:
                    win[a][b][prev] = who
                    q.append((a, b, prev))
        return win[1][2][0]
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

猫的位置不能为零，计算猫的合法走法及反推前驱都要排除洞。指定起点是鼠在一、猫在二、鼠先动。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 记忆化 · 极小化极大

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
