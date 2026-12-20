# 987. 二叉树的垂序遍历

[力扣中国站原题](https://leetcode.cn/problems/vertical-order-traversal-of-a-binary-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

按列从左到右、列内从上到下访问二叉树，同位置的节点按值升序排列。

## 按横坐标分组并以深度和值排序

显式栈记录当前行列，左孩子向左移一列，右孩子向右移一列，深度都加一。每列收集深度与值的二元组再排序。

## 为什么成立

每条根路径唯一确定位置，按横坐标分组后，对二元组的字典序排序正好实现深度优先、同深度按值的要求。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def verticalTraversal(self, root):
        cols = defaultdict(list)
        stack = [(root, 0, 0)]
        while stack:
            p, x, y = stack.pop()
            cols[x].append((y, p.val))
            if p.left:
                stack.append((p.left, x - 1, y + 1))
            if p.right:
                stack.append((p.right, x + 1, y + 1))
        return [[v for _, v in sorted(cols[x])] for x in sorted(cols)]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

同一位置可能有多个值相同的节点，要保留所有副本。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
