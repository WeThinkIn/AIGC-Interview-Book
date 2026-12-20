# 2385. 感染二叉树需要的总时间

[力扣中国站原题](https://leetcode.cn/problems/amount-of-time-for-binary-tree-to-be-infected/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从二叉树指定值的节点开始，每分钟感染所有相邻节点，求全树被感染所需时间。

## 将父子边双向连接后分层传播

先迭代遍历树，把父子关系加入双向邻接表。再从指定值出发广搜，记录到达每个点的分钟数，返回最后一个被访问节点的时间。

## 为什么成立

树中从感染源到每个点只有唯一简单路径，感染抵达时间恰是这条路径的边数。广搜按边数递增处理，最后一层的距离就是所有节点都感染所需的时间。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def amountOfTime(self, root, start):
        adj = defaultdict(list)
        q = [root]
        for node in q:
            for child in (node.left, node.right):
                if child:
                    adj[node.val].append(child.val)
                    adj[child.val].append(node.val)
                    q.append(child)
        q = [(start, None, 0)]
        time = 0
        for x, parent, time in q:
            for y in adj[x]:
                if y != parent:
                    q.append((y, x, time + 1))
        return time
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

节点值互异，可以作为映射键。走到下一点时只需排除来路，单个节点在第零分钟已经感染。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
