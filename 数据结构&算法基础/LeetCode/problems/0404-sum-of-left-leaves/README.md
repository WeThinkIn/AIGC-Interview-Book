# 404. 左叶子之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-left-leaves/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/sum-of-left-leaves/submissions/764047994/)已核对 100/100 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 79.74%。 [查看同语言对比](../../官方判题.md)

求一棵二叉树中所有作为左孩子的叶节点值之和。

## 从父节点识别左叶子

深度优先遍历时先检查当前节点的左孩子，若它没有任何孩子就累加，否则将它压栈继续遍历。右子树也照常进入。

## 为什么成立

每个非根节点只有一个父节点。仅在检查父节点的左指针时计数，恰好覆盖每一个左叶子且不会重复。

## Python 3 实现

```python
class Solution:
    def sumOfLeftLeaves(self, root):
        if not root:
            return 0
        stack = [root]
        total = 0
        while stack:
            node = stack.pop()
            if node.left:
                child = node.left
                if not child.left and not child.right:
                    total += child.val
                else:
                    stack.append(child)
            if node.right:
                stack.append(node.right)
        return total
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

单节点树的根没有父节点，不计入答案。右子树内部也可能含有左叶子。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
