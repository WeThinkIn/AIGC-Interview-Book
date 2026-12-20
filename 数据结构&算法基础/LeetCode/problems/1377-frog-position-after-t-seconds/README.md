# 1377. T 秒后青蛙的位置

[力扣中国站原题](https://leetcode.cn/problems/frog-position-after-t-seconds/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

青蛙从树根出发，每秒等概率跳到未访问邻点，无路可跳就停留，求指定时刻在目标的概率。

## 按唯一路径累计等概率分支数

搜索时排除来路，用分母记录沿途每次可选孩子数量的乘积。到目标后再判断是否可以停留到指定时刻。

## 为什么成立

树上从根到任一点只有一条简单路径，走对每一步的条件概率是孩子数的倒数。若提前到达非叶目标，下一步必须离开且无法回来。

## Python 3 实现

```python
class Solution:
    def frogPosition(self, n, edges, t, target):
        g = [[] for _ in range(n + 1)]
        for a, b in edges:
            g[a].append(b)
            g[b].append(a)
        stack = [(1, 0, t, 1)]
        while stack:
            x, p, left, den = stack.pop()
            degree = len(g[x]) - int(p != 0)
            if x == target:
                return 1 / den if left == 0 or not degree else 0.0
            if left and degree:
                for y in g[x]:
                    if y != p:
                        stack.append((y, x, left - 1, den * degree))
        return 0.0
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

根没有来路。只有一个节点时无论经过多少秒都留在根上。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
