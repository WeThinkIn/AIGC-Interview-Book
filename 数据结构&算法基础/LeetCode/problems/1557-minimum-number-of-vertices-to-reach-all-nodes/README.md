# 1557. 可以到达所有点的最少点数目

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-vertices-to-reach-all-nodes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在有向无环图中选出尽量少的起点，使从它们出发能够到达所有顶点。

## 选择有向无环图的全部零入度点

遍历所有边并标记终点，保留从来没有作为终点出现的顶点。

## 为什么成立

没有入边的顶点无法从别处到达，必须选取。其余顶点都可反向沿入边追溯，由于图无环，最终必到达某个零入度点。因此该集合既充分又最小。

## Python 3 实现

```python
class Solution:
    def findSmallestSetOfVertices(self, n, edges):
        incoming = bytearray(n)
        for x, y in edges:
            incoming[y] = 1
        return [i for i, x in enumerate(incoming) if not x]
```

时间为 O(n+e)，辅助空间为 O(n)。

## 边界与验证

孤立顶点也要选入。图无环是结论成立的必要前提。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 有向无环图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
