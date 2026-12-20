# 104. 二叉树的最大深度

[中国站原题](https://leetcode.cn/problems/maximum-depth-of-binary-tree/) · 二叉树 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764028400/)已核对 40/40 个用例。运行时间 0 ms，击败 **100.00%**，内存 21.7 MB，击败 94.39%。 [查看同语言对比](../../官方判题.md)

求二叉树从根节点到最远叶节点路径上的节点个数。

## 在显式栈里携带深度

把根及深度 1 入栈。每次取出一个节点，更新最大深度，再把非空孩子和父深度加一压入栈。

## 为什么成立

每个节点只有一条从根到它的路径，入栈深度因此等于真实深度。遍历所有节点后，最大值一定落在最深叶节点上。h 表示树高。

## Python 3

```python
class Solution:
    def maxDepth(self, root):
        if not root:
            return 0
        stack = [(root, 1)]
        depth = 0
        while stack:
            node, d = stack.pop()
            if d > depth:
                depth = d
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return depth
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

空树深度为零，单节点树为一。显式栈能处理远超过默认递归深度的单链树。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉树的中序遍历](../0094-binary-tree-inorder-traversal/README.md) · [下一题 · 翻转二叉树](../0226-invert-binary-tree/README.md)
