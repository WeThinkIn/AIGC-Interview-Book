# 2360. 图中的最长环

[力扣中国站原题](https://leetcode.cn/problems/longest-cycle-in-a-graph/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

给定每点至多一条出边的有向图，求其中最长环的节点数。

## 用全局访问时间区分本轮成环与旧路径

从每个未访问点出发记录递增时间，并记下本轮起始时间。若再次遇到的点时间不早于本轮起点，用当前时间减去它首次出现的时间求环长。

## 为什么成立

每个点的后继唯一，在本轮路径内回到某个旧点就恰好封闭一个环。若碰到更早轮次的点，从它出发的全部后继已经处理，不可能产生新的环。

## Python 3 实现

```python
class Solution:
    def longestCycle(self, edges):
        stamp = [0] * len(edges)
        time = 1
        best = -1
        for x in range(len(edges)):
            if stamp[x]:
                continue
            begin = time
            while x != -1 and not stamp[x]:
                stamp[x] = time
                time += 1
                x = edges[x]
            if x != -1 and stamp[x] >= begin:
                best = max(best, time - stamp[x])
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

负一表示路径终止，不能将它作为数组下标。全图无环时返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
