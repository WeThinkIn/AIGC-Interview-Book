# 2581. 统计可能的树根数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-possible-root-nodes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

给出若干父子方向猜测，统计有多少个树根能让至少 k 条猜测成立。

## 相邻换根时只改变一条边的方向

先以零号节点为根遍历并计数。再按父节点在前的顺序推算每个相邻新根的正确猜测数。

## 为什么成立

把根从父亲移动到孩子时，只有连接这两点的那一条边改变方向。减去旧方向对应的猜测，再加上新方向对应的猜测，就得到新根的准确得分。

## Python 3 实现

```python
class Solution:
    def rootCount(self, edges, guesses, k):
        n = len(edges) + 1
        g = [[] for _ in range(n)]
        for a, b in edges:
            g[a].append(b)
            g[b].append(a)
        s = set(map(tuple, guesses))
        parent = [-1] * n
        order = [0]
        score = [0] * n
        for x in order:
            for y in g[x]:
                if y != parent[x]:
                    parent[y] = x
                    order.append(y)
                    score[0] += (x, y) in s
        for y in order[1:]:
            x = parent[y]
            score[y] = score[x] - ((x, y) in s) + ((y, x) in s)
        return sum(v >= k for v in score)
```

时间为 O(n+q) 期望时间，q 为猜测数，辅助空间为 O(n+q)。

## 边界与验证

同一边的两个方向都可能被猜测，必须分别检查。门槛为零时所有根都成立。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
