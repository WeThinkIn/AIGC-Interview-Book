# 1443. 收集树上所有苹果的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-collect-all-apples-in-a-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

从零号节点出发收集树上所有苹果并回到原点，求最少移动时间。

## 自底向上筛出必须往返的树边

先建立父子关系，随后逆序遍历。若某节点或其后代有苹果，则标记父节点也需要经过，并为这条边计两秒。

## 为什么成立

树边是连接两侧的唯一路径，通往有苹果子树的边至少要去回各一次。对保留的边做一次深度优先往返即可达到该下界。

## Python 3 实现

```python
class Solution:
    def minTime(self, n, edges, hasApple):
        adj = [[] for _ in range(n)]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        order = [0]
        parent = [-1] * n
        for x in order:
            for y in adj[x]:
                if y != parent[x]:
                    parent[y] = x
                    order.append(y)
        keep = hasApple.copy()
        cost = 0
        for x in reversed(order):
            if x and keep[x]:
                keep[parent[x]] = True
                cost += 2
        return cost
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

根上的苹果不需要移动。某个节点本身没有苹果，也可能是访问后代的必经点。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
