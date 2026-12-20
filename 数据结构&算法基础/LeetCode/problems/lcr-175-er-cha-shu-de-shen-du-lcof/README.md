# LCR 175. 计算二叉树的深度

[力扣中国站原题](https://leetcode.cn/problems/er-cha-shu-de-shen-du-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

求二叉树从根节点到最远叶节点路径上的节点个数。

## 在显式栈里携带深度

把根及深度 1 入栈。每次取出一个节点，更新最大深度，再把非空孩子和父深度加一压入栈。

## 为什么成立

每个节点只有一条从根到它的路径，入栈深度因此等于真实深度。遍历所有节点后，最大值一定落在最深叶节点上。h 表示树高。

## Python 3 实现

```python
class Solution:
    def calculateDepth(self, root):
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

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
