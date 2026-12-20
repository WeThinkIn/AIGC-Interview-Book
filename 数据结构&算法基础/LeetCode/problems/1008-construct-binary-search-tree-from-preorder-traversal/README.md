# 1008. 前序遍历构造二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/construct-binary-search-tree-from-preorder-traversal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

根据一棵二叉搜索树的前序遍历恢复原树。

## 用单调祖先栈构建二叉搜索树

用栈保存尚未确定右子树的祖先。新值较小时直接接为左孩子，较大时弹出所有小于新值的栈顶，挂到最后弹出的节点右侧。

## 为什么成立

前序先遍历全部左子树，再进入右子树。新值超过一段连续祖先时，最后被超过的祖先正是当前进入右子树的根。每个节点最多入栈、出栈一次。

## Python 3 实现

```python
class Solution:
    def bstFromPreorder(self, preorder):
        root = TreeNode(preorder[0])
        stack = [root]
        for i in range(1, len(preorder)):
            x = preorder[i]
            node = TreeNode(x)
            if x < stack[-1].val:
                stack[-1].left = node
            else:
                while stack and stack[-1].val < x:
                    p = stack.pop()
                p.right = node
            stack.append(node)
        return root
```

时间为 O(n)，辅助空间为 O(h)，不含新树。

## 边界与验证

输入保证合法且值互异。树退化为一条链时栈高可能达到 n。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 树 · 二叉搜索树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
