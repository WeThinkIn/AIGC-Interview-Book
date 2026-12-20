# 2538. 最大价值和与最小价值和的差值

[力扣中国站原题](https://leetcode.cn/problems/difference-between-maximum-and-minimum-price-sum/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

任选树根，最大化从根出发的最大路径和与最小路径和之差。

## 树上合并保留端点和去掉端点的两种链

点权为正，最小路径只包含根。等价于找一条路径，去掉其中一个端点的权值。自底向上维护每个节点出发保留或去掉远端点的最大链和。

## 为什么成立

一条路径在最高节点处拆成两条链，恰有一侧去掉端点。每次将新子树与已处理部分配对，再更新两类最长链，覆盖每种路径且不会把同一子树用两次。

## Python 3 实现

```python
class Solution:
    def maxOutput(self, n, edges, price):
        g = [[] for _ in range(n)]
        for x, y in edges:
            g[x].append(y)
            g[y].append(x)
        parent = [-1] * n
        order = [0]
        for x in order:
            for y in g[x]:
                if y != parent[x]:
                    parent[y] = x
                    order.append(y)
        full = price[:]
        cut = [0] * n
        ans = 0
        for x in reversed(order[1:]):
            p = parent[x]
            ans = max(ans, full[p] + cut[x], cut[p] + full[x])
            full[p] = max(full[p], price[p] + full[x])
            cut[p] = max(cut[p], price[p] + cut[x])
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

单节点的去端点链为零，允许路径在当前节点终止。按遍历顺序逆推可以处理十万层的长链。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
