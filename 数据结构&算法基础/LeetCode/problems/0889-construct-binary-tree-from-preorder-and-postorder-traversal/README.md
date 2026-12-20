# 889. 从前序与后序遍历序列构造二叉树

[力扣中国站原题](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-postorder-traversal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从互不重复的前序与后序遍历还原任一符合条件的二叉树。

## 前序建立节点，后序决定何时退栈

前序依次给出新节点。若栈顶等于当前后序值，说明它的子树已经读完，连续弹栈直到找到尚可接收孩子的父亲。新节点优先放在左边。

## 为什么成立

后序访问根意味着左右子树都已结束。前序的下一项必是仍未关闭的最深祖先的下一棵子树之根，依此挂接保持两个遍历顺序。

## Python 3 实现

```python
class Solution:
    def constructFromPrePost(self, preorder, postorder):
        root = TreeNode(preorder[0])
        path = [root]
        j = 0
        for x in preorder[1:]:
            while path[-1].val == postorder[j]:
                path.pop()
                j += 1
            parent = path[-1]
            child = TreeNode(x)
            if not parent.left:
                parent.left = child
            else:
                parent.right = child
            path.append(child)
        return root
```

时间为 O(n)，辅助空间为 O(h)，h 为树高，不计输出。

## 边界与验证

只含一个孩子时左右无法从这两种序列中区分，统一放在左侧是一个合法选择。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 数组 · 哈希表 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
