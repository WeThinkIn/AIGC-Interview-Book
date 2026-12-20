# 675. 为高尔夫比赛砍树

[力扣中国站原题](https://leetcode.cn/problems/cut-off-trees-for-golf-event/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/cut-off-trees-for-golf-event/submissions/764152537/)已核对 55/55 个用例。运行时间 1547 ms，击败 **98.04%**，内存 20 MB，击败 5.88%。 [查看同语言对比](../../官方判题.md)

从左上角出发按树高顺序访问各目标，求最短总步数。

## 预建可通行邻接表并分段广搜

提前为可通行格建立邻接表。按树高排序，依次在上个目标和下个目标之间做广度优先搜索。每轮用不同整数标记访问状态。

## 为什么成立

树被处理前后都能通行，地图的可达关系不变。目标顺序固定，任何合法路线都要支付每相邻两站间的最短距离，逐段取最短路就能达到这个下界。

## Python 3 实现

```python
from collections import deque


class Solution:
    def cutOffTree(self, forest):
        m, n = len(forest), len(forest[0])
        trees = sorted(
            (v, i, j)
            for i, row in enumerate(forest)
            for j, v in enumerate(row)
            if v > 1
        )
        if not forest[0][0]:
            return -1 if trees else 0
        moves = [[] for _ in range(m * n)]
        for i, row in enumerate(forest):
            for j, v in enumerate(row):
                if v:
                    at = i * n + j
                    if i and forest[i - 1][j]:
                        moves[at].append(at - n)
                        moves[at - n].append(at)
                    if j and row[j - 1]:
                        moves[at].append(at - 1)
                        moves[at - 1].append(at)
        seen = [0] * (m * n)
        start = total = 0
        for stamp, (_, x, y) in enumerate(trees, 1):
            target = x * n + y
            if start == target:
                continue
            q = deque([start])
            seen[start] = stamp
            dist = 0
            found = False
            while q and not found:
                dist += 1
                for _ in range(len(q)):
                    for u in moves[q.popleft()]:
                        if u == target:
                            found = True
                            break
                        if seen[u] != stamp:
                            seen[u] = stamp
                            q.append(u)
                    if found:
                        break
            if not found:
                return -1
            start = target
            total += dist
        return total
```

时间为 O(t log t + (t+1)mn)，t 为树的数量，辅助空间为 O(mn)。

## 边界与验证

起点可能是第一个目标，此时无需移动。有一段不可达就无法完成全部目标。

本地通过 3 组公开输入和 20 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
