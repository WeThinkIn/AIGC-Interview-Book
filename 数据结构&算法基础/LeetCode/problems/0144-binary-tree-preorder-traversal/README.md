# 144. 二叉树的前序遍历

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-preorder-traversal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/binary-tree-preorder-traversal/submissions/764038198/)已核对 71/71 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 86.11%。 [查看同语言对比](../../官方判题.md)

按根、左、右的次序返回二叉树节点值。

## 栈中先放右孩子

每次取出一个节点立即写入答案，把右孩子先压栈，左孩子后压栈。

## 为什么成立

后进先出让左孩子及其所有后代先于右孩子出栈，正好复现递归先序遍历。

## Python 3 实现

```python
class Solution:
    def preorderTraversal(self, root):
        if not root:
            return []
        stack, ans = [root], []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        return ans
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

空树直接返回空列表。压栈次序和希望访问的次序相反。

本地通过 4 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
