# 1617. 统计子树中城市之间最大距离

[力扣中国站原题](https://leetcode.cn/problems/count-subtrees-with-max-distance-between-cities/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

按直径长度统计树中所有包含至少两个城市的连通顶点子集数量。

## 按子树最高节点合并高度与直径计数

固定原树根，在每个节点维护包含自身的向下连通子集。状态只记录从该节点起的最大深度和已有直径。合并每个孩子时可以不选，或接入一个包含该孩子的连通子集。

## 为什么成立

跨越当前边的最长路径等于两侧从连接点出发的最大深度之和加一，其他路径完全位于某一侧。每个连通子集都由唯一最高节点及其各子树选择确定，故能独立乘法计数。

## Python 3 实现

```python
class Solution:
    def countSubgraphsForEachDiameter(self, n, edges):
        g = [[] for _ in range(n)]
        for a, b in edges:
            g[a - 1].append(b - 1)
            g[b - 1].append(a - 1)
        answer = [0] * (n - 1)

        def visit(x, p):
            states = {(0, 0): 1}
            for y in g[x]:
                if y == p:
                    continue
                child = visit(y, x)
                merged = states.copy()
                for (h, d), cnt in states.items():
                    for (h2, d2), count in child.items():
                        key = (max(h, h2 + 1), max(d, d2, h + h2 + 1))
                        merged[key] = merged.get(key, 0) + cnt * count
                states = merged
            for (h, d), count in states.items():
                if d:
                    answer[d - 1] += count
            return states

        visit(0, -1)
        return answer
```

时间为 O(n⁵) 保守上界，辅助空间为 O(n³) 保守上界。

## 边界与验证

单点状态要保留以便和父节点合并，但直径为零不计入最终答案。输入城市编号从一开始。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 树 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
