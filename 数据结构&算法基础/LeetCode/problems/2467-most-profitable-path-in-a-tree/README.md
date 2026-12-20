# 2467. 树上最大得分和路径

[力扣中国站原题](https://leetcode.cn/problems/most-profitable-path-in-a-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

一人从树根走到某个叶子，另一人从指定节点沿唯一路径回根，先到者结算门的收益或成本，同时到达则平分，求前者最高收益。

## 先修正两人相遇路径上的收益，再求根到叶最大和

从根遍历记录每个节点的父节点和深度。沿第二人的必经路线向上，根据各点深度和他的到达时刻，把第一人的收益修正为零、一半或原值，最后自底向上取最佳子路径。

## 为什么成立

第一人一旦走到某点，到达时刻就等于它的深度。第二人的路径和时间完全固定，所以每点可获得的金额与最终选哪个叶子无关。修正后只剩下一次根到叶最大路径和。

## Python 3 实现

```python
class Solution:
    def mostProfitablePath(self, edges, bob, amount):
        n = len(amount)
        adj = [[] for _ in amount]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        parent = [-1] * n
        depth = [0] * n
        q = [0]
        for x in q:
            for y in adj[x]:
                if y != parent[x]:
                    parent[y] = x
                    depth[y] = depth[x] + 1
                    q.append(y)
        time = 0
        values = amount[:]
        while bob != -1:
            if depth[bob] > time:
                values[bob] = 0
            elif depth[bob] == time:
                values[bob] //= 2
            bob = parent[bob]
            time += 1
        for x in reversed(q):
            if x and len(adj[x]) == 1:
                continue
            values[x] += max(values[y] for y in adj[x] if y != parent[x])
        return values[0]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

负值代表费用，同到时也平分。非叶节点即便所有后续收益都为负也要继续走，不能提前结束。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
