# 897. 递增顺序搜索树

[力扣中国站原题](https://leetcode.cn/problems/increasing-order-search-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

把二叉搜索树重排成只含右孩子的升序链。

## 按中序顺序原地串接节点

迭代中序遍历。弹出一个节点时清空它的左边，再把前一节点的右指针指向它。

## 为什么成立

中序序列已有升序。左子树已经全部处理，断开左边不会遗漏节点。每次串接恰好把下一个升序节点追加到链尾。

## Python 3 实现

```python
class Solution:
    def increasingBST(self, root):
        stack = []
        stub = last = TreeNode(0)
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            root.left = None
            last.right = root
            last = root
            root = root.right
        return stub.right
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

要保留当前节点尚未访问的右子树。哨兵节点只统一处理链首，返回的是原树节点。h 为树高。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
