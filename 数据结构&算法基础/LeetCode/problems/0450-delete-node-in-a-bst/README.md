# 450. 删除二叉搜索树中的节点

[力扣中国站原题](https://leetcode.cn/problems/delete-node-in-a-bst/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/delete-node-in-a-bst/submissions/764050024/)已核对 95/95 个用例。运行时间 0 ms，击败 **100.00%**，内存 21.8 MB，击败 54.70%。 [查看同语言对比](../../官方判题.md)

在二叉搜索树中删除指定值，并返回保持有序性质的根节点。

## 用中序后继把双子树删除化为单子树删除

按大小定位目标并保存父节点。如果目标有左右两个孩子，先用右子树最小值替代，再转而删除那个后继节点。最终让父指针越过至多有一个孩子的节点。

## 为什么成立

中序后继大于左子树全部值，且小于右子树其余值，替换后仍有序。它没有左孩子，可以直接用右孩子补位。

## Python 3 实现

```python
class Solution:
    def deleteNode(self, root, key):
        dummy = TreeNode(0)
        dummy.right = root
        parent, node = dummy, root
        while node and node.val != key:
            parent = node
            node = node.left if key < node.val else node.right
        if not node:
            return root
        if node.left and node.right:
            p, rep = node, node.right
            while rep.left:
                p, rep = rep, rep.left
            node.val = rep.val
            parent, node = p, rep
        child = node.left or node.right
        if parent.left is node:
            parent.left = child
        else:
            parent.right = child
        return dummy.right
```

时间为 O(h)，h 为树高，辅助空间为 O(1)。

## 边界与验证

用哨兵的右指针指向原根，便可统一处理删除根节点。目标不存在时保持原树。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
