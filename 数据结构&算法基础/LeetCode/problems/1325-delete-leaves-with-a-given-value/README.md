# 1325. 删除给定值的叶子节点

[力扣中国站原题](https://leetcode.cn/problems/delete-leaves-with-a-given-value/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

反复删除值为 target 的叶节点，直到没有可删叶子。

## 后序判断子树是否还剩节点

显式栈模拟后序。左右子树内部都处理完后，再检查它们的根是否成为目标叶子。最后单独判断整树根。

## 为什么成立

处理父节点时，每个孩子的后代已经处于最终状态。若此时孩子仍有后代，则以后也不会成为叶子，否则按值决定删除。一次自底向上扫描就等价于多轮删除。

## Python 3 实现

```python
class Solution:
    def removeLeafNodes(self, root, target):
        if not root:
            return None
        stack = [(root, False)]
        while stack:
            p, done = stack.pop()
            if not done:
                stack.append((p, True))
                if p.left:
                    stack.append((p.left, False))
                if p.right:
                    stack.append((p.right, False))
            else:
                if (
                    p.left
                    and p.left.val == target
                    and not (p.left.left or p.left.right)
                ):
                    p.left = None
                if (
                    p.right
                    and p.right.val == target
                    and not (p.right.left or p.right.right)
                ):
                    p.right = None
        return None if root.val == target and not (root.left or root.right) else root
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

所有节点都被删除时需要返回空树。内部值命中但仍有保留孩子时不能删。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
