# 814. 二叉树剪枝

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-pruning/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

删除二叉树中所有没有数值一的子树。

## 后序删去全部变成零叶子的子树

用后序栈先处理左右子树，再检查它们的根。值为零且没有孩子的节点可以直接从父节点断开。

## 为什么成立

子树处理结束后，留下的每一条子边都通往某个一。于是当前节点能否保留只由自身值和是否还有孩子决定。

## Python 3 实现

```python
class Solution:
    def pruneTree(self, root):
        if not root:
            return None
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
            else:
                if node.left and not (
                    node.left.val or node.left.left or node.left.right
                ):
                    node.left = None
                if node.right and not (
                    node.right.val or node.right.left or node.right.right
                ):
                    node.right = None
        return root if root.val or root.left or root.right else None
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

根节点没有父亲，需要在结束时单独判断。h 为树高。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
