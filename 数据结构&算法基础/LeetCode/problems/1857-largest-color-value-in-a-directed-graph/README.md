# 1857. 有向图中最大颜色值

[力扣中国站原题](https://leetcode.cn/problems/largest-color-value-in-a-directed-graph/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

在有向图的所有路径中找一种颜色的最高出现次数，图中有环时返回负一。

## 按拓扑序传播每种颜色的最大出现次数

从入度为零的点开始处理，每个点保存通向它的路径上各色的最高次数。取出时将自身颜色加一，再逐色向后继传递最大值。

## 为什么成立

所有前驱都处理完毕后，每种颜色在各条入边上的最优记录已齐全，加入当前点即可确定对应结果。只有自身颜色会增加，所以更新全局答案时检查它就足够。

## Python 3 实现

```python
from collections import deque


class Solution:
    def largestPathValue(self, colors, edges):
        n = len(colors)
        deg = [0] * n
        adj = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            deg[v] += 1
        dp = [[0] * 26 for _ in range(n)]
        q = deque(i for i, d in enumerate(deg) if not d)
        seen = ans = 0
        while q:
            u = q.popleft()
            seen += 1
            code = ord(colors[u]) - 97
            row = dp[u]
            row[code] += 1
            ans = max(ans, row[code])
            for v in adj[u]:
                dest = dp[v]
                for j, c in enumerate(row):
                    if c > dest[j]:
                        dest[j] = c
                deg[v] -= 1
                if not deg[v]:
                    q.append(v)
        return ans if seen == n else -1
```

时间为 O((n+m)Σ)，Σ=26，辅助空间为 O(nΣ+m)。

## 边界与验证

无法处理完全部节点说明存在有向环。孤立点也独立形成一条路径。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 记忆化 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
