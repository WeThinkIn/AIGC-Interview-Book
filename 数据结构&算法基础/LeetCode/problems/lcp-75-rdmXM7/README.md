# LCP 75. 传送卷轴

[力扣中国站原题](https://leetcode.cn/problems/rdmXM7/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

守护者可以将走在空地上的人传送到任一合法镜像格。求在最坏传送时机下，到终点仍需移动的最少步数。

## 先算传送代价，再求路径上的最小最大值

从终点广度优先搜索，得到任一格被传送后需要的步数。每个空地的风险是两种合法镜像到终点距离的较大值。再从起点用最小堆扩展，使整条路径的最大风险尽可能小。

## 为什么成立

传送只会发生一次。给定一条传送前的路径，守护者只需选择其中代价最大的合法镜像。进入某格时新增的风险只与目的格有关，按风险从低到高出堆的第一个前驱已经给出它的最优代价。

## Python 3 实现

```python
from collections import deque
from heapq import heappush, heappop


class Solution:
    def challengeOfTheKeeper(self, maze):
        n = len(maze)
        w = n + 2
        board = "#" * w + "".join("#" + row + "#" for row in maze) + "#" * w
        start, end = board.index("S"), board.index("T")
        inf = w * w
        dist = [inf] * len(board)
        dist[end] = 0
        todo = deque([end])
        while todo:
            p = todo.popleft()
            for q in (p - 1, p + 1, p - w, p + w):
                if board[q] != "#" and dist[q] == inf:
                    dist[q] = dist[p] + 1
                    todo.append(q)
        if dist[start] == inf:
            return -1
        visited = {start}
        heap = [(0, start)]
        while heap:
            cost, p = heappop(heap)
            if p == end:
                return cost
            for q in (p - 1, p + 1, p - w, p + w):
                if board[q] == "#" or q in visited:
                    continue
                visited.add(q)
                penalty = cost
                if q != end:
                    i, j = divmod(q, w)
                    for mirror in ((w - 1 - i) * w + j, i * w + w - 1 - j):
                        if board[mirror] != "#":
                            penalty = max(penalty, dist[mirror])
                if penalty < inf:
                    heappush(heap, (penalty, q))
        return -1
```

时间为 O(n² log n)，辅助空间为 O(n²)。

## 边界与验证

起点和终点不能施法。镜像为墙壁时忽略，若镜像为不可到达终点的空地，则守护者可以让这条路线失败。

本地通过 3 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
