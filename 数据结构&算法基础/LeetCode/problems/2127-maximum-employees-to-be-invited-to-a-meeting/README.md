# 2127. 参加会议的最多员工数

[力扣中国站原题](https://leetcode.cn/problems/maximum-employees-to-be-invited-to-a-meeting/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每个人都要与自己喜欢的人相邻，求一张圆桌最多能坐多少人。

## 剥离入树后比较长环与全部互选对

从入度为零的点开始剥离，同时向喜欢的人传递最长入链长度。剩下的环中，二元环两端分别可接最长入链，其他环只取最长的一个。

## 为什么成立

长度至少三的环占满每个成员左右两个座位，不能再接人。互选的两人只占对方一个邻座，外侧各能延伸一条单链。这样的链段两端向内满足条件，因而可以任意拼接成环。

## Python 3 实现

```python
class Solution:
    def maximumInvitations(self, favorite):
        n = len(favorite)
        deg = [0] * n
        for v in favorite:
            deg[v] += 1
        depth = [1] * n
        queue = [i for i, x in enumerate(deg) if not x]
        for u in queue:
            v = favorite[u]
            depth[v] = max(depth[v], depth[u] + 1)
            deg[v] -= 1
            if not deg[v]:
                queue.append(v)
        pairs = longest = 0
        for u in range(n):
            if not deg[u]:
                continue
            v = favorite[u]
            if favorite[v] == u:
                pairs += depth[u] + depth[v]
                deg[u] = deg[v] = 0
            else:
                length = 0
                while deg[u]:
                    deg[u] = 0
                    length += 1
                    u = favorite[u]
                longest = max(longest, length)
        return max(pairs, longest)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

入链长度包含末端本人。每个二元环只累计一次，分支链只能选最长的一条。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 图 · 拓扑排序 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
