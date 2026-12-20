# 2359. 找到离给定两个节点最近的节点

[力扣中国站原题](https://leetcode.cn/problems/find-closest-node-to-given-two-nodes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每个点至多有一条出边，求两个起点都能到达且较大距离最小的节点，并列时选最小编号。

## 沿唯一出边记录两个起点的距离

从两个起点各沿出边往前走，直到没有出边或再次访问旧节点。用 n 标记不可达，最后按编号从小到大比较两个距离中的较大者。

## 为什么成立

从任一起点出发的后继序列唯一，第一次到达某点的步数就是最短距离。遇到重复点后只会循环，不会发现新点。按编号顺序只在代价严格更小时覆盖答案就能处理平局。

## Python 3 实现

```python
class Solution:
    def closestMeetingNode(self, edges, node1, node2):
        n = len(edges)

        def distances(x):
            d = [n] * n
            step = 0
            while x != -1 and d[x] == n:
                d[x] = step
                step += 1
                x = edges[x]
            return d

        a = distances(node1)
        b = distances(node2)
        best = n
        ans = -1
        for i in range(n):
            cost = max(a[i], b[i])
            if cost < best:
                best = cost
                ans = i
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

两个起点可以相同，起点到自己距离为零。没有公共可达节点时保留负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
