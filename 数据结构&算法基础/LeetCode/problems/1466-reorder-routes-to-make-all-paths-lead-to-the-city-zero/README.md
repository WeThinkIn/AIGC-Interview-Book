# 1466. 重新规划路线

[力扣中国站原题](https://leetcode.cn/problems/reorder-routes-to-make-all-paths-lead-to-the-city-zero/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

底层无向路网为树，求让每个城市都能沿单向道路到达零号城市的最少反转数。

## 以零号城市为根标记方向错误的边

每条道路双向加入邻接表，顺着原方向从根向外走时计一，逆着原方向时计零。一次遍历累计标记。

## 为什么成立

任一非根节点去往根都必须通过它到父节点的唯一路径，因此每条从父指向子的边都必须反转。全部修正后每个节点都能顺父链到根。

## Python 3 实现

```python
class Solution:
    def minReorder(self, n, connections):
        g = [[] for _ in range(n)]
        for a, b in connections:
            g[a].append((b, 1))
            g[b].append((a, 0))
        ans = 0
        stack = [(0, -1)]
        while stack:
            i, p = stack.pop()
            for j, wrong in g[i]:
                if j != p:
                    ans += wrong
                    stack.append((j, i))
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

输入中起点编号与树中父子关系无关。按遍历方向判断才能避免把向根的道路误改。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
