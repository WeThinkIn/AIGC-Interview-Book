# 654. 最大二叉树

[力扣中国站原题](https://leetcode.cn/problems/maximum-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-binary-tree/submissions/764151333/)已核对 107/107 个用例。运行时间 12 ms，击败 **95.48%**，内存 19.4 MB，击败 58.92%。 [查看同语言对比](../../官方判题.md)

构造中序为给定数组且每棵子树都以最大元素为根的二叉树。

## 用递减栈维护最大树右边界

栈中保留当前树从根到最右节点的路径。新值较大时弹出更小的尾段，将最后弹出的子树接到新节点左边，再把新节点接为剩余栈顶的右孩子。

## 为什么成立

被弹出的路径已经组成一棵中序连续的子树，所有值都比新节点小。调整保留原中序并在末尾追加新值，父节点仍大于孩子，正好满足唯一的最大树定义。

## Python 3 实现

```python
class Solution:
    def constructMaximumBinaryTree(self, nums):
        stack = []
        for x in nums:
            p = TreeNode(x)
            while stack and stack[-1].val < x:
                p.left = stack.pop()
            if stack:
                stack[-1].right = p
            stack.append(p)
        return stack[0]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

栈完全弹空说明新值是全局最大值，需成为新根。每个节点至多进出栈各一次。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 数组 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
