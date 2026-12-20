# 851. 喧闹和富有

[力扣中国站原题](https://leetcode.cn/problems/loud-and-rich/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

对每个人找出不比自己穷且安静值最小的人。

## 按财富关系拓扑传播最安静的人

以较富的人指向较穷的人，先处理没有前驱的节点。每个节点把当前最优候选传给直接后继，所有前驱处理过后继就可以继续传播。

## 为什么成立

财富关系没有矛盾，因此图无环。一个人的全部更富者都是某个直接前驱或该前驱的上游，来自各前驱的最小值和自己比较就得到完整答案。

## Python 3 实现

```python
class Solution:
    def loudAndRich(self, richer, quiet):
        n = len(quiet)
        edges = [[] for _ in quiet]
        degree = [0] * n
        for u, v in richer:
            edges[u].append(v)
            degree[v] += 1
        ans = list(range(n))
        order = [u for u in range(n) if degree[u] == 0]
        for u in order:
            for v in edges[u]:
                if quiet[ans[u]] < quiet[ans[v]]:
                    ans[v] = ans[u]
                degree[v] -= 1
                if degree[v] == 0:
                    order.append(v)
        return ans
```

时间为 O(n+E)，辅助空间为 O(n+E)。

## 边界与验证

初值应为本人编号。数组中存编号，比较时再取对应的安静值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 图 · 拓扑排序 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
