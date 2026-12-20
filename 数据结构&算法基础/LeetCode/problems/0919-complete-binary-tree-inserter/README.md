# 919. 完全二叉树插入器

[力扣中国站原题](https://leetcode.cn/problems/complete-binary-tree-inserter/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

给定完全二叉树，每次插入新节点后仍要完全，并返回新节点的父节点值。

## 按层序维护尚有空位的父节点队列

按层序跳过孩子齐全的父节点，保留第一个不满的节点及其后继。插入时总是先补队首的左孩子，再补右孩子。新节点排到队尾。

## 为什么成立

完全二叉树的下一空位必属于层序最早的未满节点。补上右孩子后才会使该父节点失去候选资格，新增叶子又是层序最后一个候选。

## Python 3 实现

```python
from collections import deque


class CBTInserter:
    def __init__(self, root):
        self.root = root
        self.parents = deque([root])
        while self.parents[0].right:
            x = self.parents.popleft()
            self.parents.extend((x.left, x.right))
        if self.parents[0].left:
            self.parents.append(self.parents[0].left)

    def insert(self, v):
        parent = self.parents[0]
        child = TreeNode(v)
        if parent.left is None:
            parent.left = child
        else:
            parent.right = child
            self.parents.popleft()
        self.parents.append(child)
        return parent.val

    def get_root(self):
        return self.root
```

时间为 初始化 O(n)，每次操作 O(1)，辅助空间为 O(n)。

## 边界与验证

初始化停在只有左孩子的父节点时，还要把这个左孩子放进候选队尾。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 设计 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
