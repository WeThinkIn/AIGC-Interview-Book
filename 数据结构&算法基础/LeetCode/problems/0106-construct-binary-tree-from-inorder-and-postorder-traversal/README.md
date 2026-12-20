# 106. 从中序与后序遍历序列构造二叉树

[力扣中国站原题](https://leetcode.cn/problems/construct-binary-tree-from-inorder-and-postorder-traversal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/construct-binary-tree-from-inorder-and-postorder-traversal/submissions/764036593/)已核对 202/202 个用例。运行时间 1 ms，击败 **91.95%**，内存 20 MB，击败 99.65%。 [查看同语言对比](../../官方判题.md)

用节点值互不相同的中序和后序序列恢复二叉树。

## 逆序后序遍历与中序游标

后序倒读依次进入根、右子树和左子树。栈顶尚未与逆序中序相遇时接右孩子，相遇时连续弹出已完成右侧的节点，把新节点接到最后弹出的节点左边。

## 为什么成立

逆序中序按右、根、左展开。弹出一个根说明其右侧已经完整，若上一层也立刻匹配，刚弹出的节点就没有左子树。首个还需展开的左子树位置由此唯一确定。

## Python 3 实现

```python
class Solution:
    def buildTree(self, inorder, postorder):
        if not postorder:
            return None
        root = TreeNode(postorder[-1])
        stack = [root]
        i = len(inorder) - 1
        for j in range(len(postorder) - 2, -1, -1):
            node = TreeNode(postorder[j])
            if stack[-1].val != inorder[i]:
                stack[-1].right = node
            else:
                while stack and stack[-1].val == inorder[i]:
                    parent = stack.pop()
                    i -= 1
                parent.left = node
            stack.append(node)
        return root
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

中序游标只在弹栈时移动。显式栈可以处理退化成链的树。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 数组 · 哈希表 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
