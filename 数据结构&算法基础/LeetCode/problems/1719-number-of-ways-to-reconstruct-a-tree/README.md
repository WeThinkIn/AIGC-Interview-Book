# 1719. 重构一棵树的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-reconstruct-a-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

给定无方向的祖先与后代关系，判断满足所有关系的有根树有零种、一种还是多种。

## 按祖先关系的邻居数量从多到少确定父节点

根必须与所有节点相邻。按度数降序处理节点，把已处理邻居中最后出现的一个当作父节点，检查该点除父节点外的所有邻居也都是父节点的邻居。

## 为什么成立

祖先的闭邻域必然包含后代的闭邻域，所以度数大的应先出现。若相邻两点度数相同，合法时闭邻域相等，互换先后仍合法。检查通过时，沿父链可知所有祖先都与当前点相邻。更早的邻居也会一直传递到父节点，因而都在祖先链上，恰好重建输入关系。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def checkWays(self, pairs):
        near = defaultdict(set)
        for x, y in pairs:
            near[x].add(y)
            near[y].add(x)
        order = sorted(near, key=lambda x: len(near[x]), reverse=True)
        if len(near[order[0]]) != len(order) - 1:
            return 0
        parent = {}
        ways = 1
        for u in order:
            if u in parent:
                p = parent[u]
                if not near[u].issubset(near[p] | {p}):
                    return 0
                if len(near[u]) == len(near[p]):
                    ways = 2
            for v in near[u]:
                parent[v] = u
        return ways
```

时间为 O(n²+n log n)，n 为节点数，辅助空间为 O(n+m)，m 为数对数。

## 边界与验证

没有全邻接的根直接无解。度数相同但彼此不相邻的节点可能只是兄弟，不能据此判多解。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 图 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
