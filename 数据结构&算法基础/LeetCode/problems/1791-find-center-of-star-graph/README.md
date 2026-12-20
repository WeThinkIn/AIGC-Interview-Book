# 1791. 找出星型图的中心节点

[力扣中国站原题](https://leetcode.cn/problems/find-center-of-star-graph/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

给定星型图的边，找出与其他所有点相连的中心。

## 取任意两条边的共同端点

只检查前两条边。若第一条边的第一个端点也在第二条边中就返回它，否则返回另一端。

## 为什么成立

星型图中所有边都经过中心，而叶子只出现一次。两条不同边的共同端点只能是中心。

## Python 3 实现

```python
class Solution:
    def findCenter(self, edges):
        u, v = edges[0]
        return u if u in edges[1] else v
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

题目保证节点至少三个，所以存在两条边。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
