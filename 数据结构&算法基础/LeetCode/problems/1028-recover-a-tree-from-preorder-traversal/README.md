# 1028. 从先序遍历还原二叉树

[力扣中国站原题](https://leetcode.cn/problems/recover-a-tree-from-preorder-traversal/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

给定用短横线表示深度的前序遍历，恢复对应的二叉树。

## 借助深度截断前序遍历的祖先路径

连续短横线的数量是深度，紧随其后的完整数字是当前节点值。把路径截到深度 d，栈顶就是应接入的父节点。

## 为什么成立

前序遍历总在访问完左子树后才进入右子树，返回祖先时只需按深度移除已经结束的分支。题目规定独生孩子一定为左孩子，因此接入方向唯一。

## Python 3 实现

```python
class Solution:
    def recoverFromPreorder(self, traversal):
        path = []
        i = 0
        while i < len(traversal):
            d = 0
            while traversal[i] == "-":
                d += 1
                i += 1
            j = i
            while i < len(traversal) and traversal[i].isdigit():
                i += 1
            node = TreeNode(int(traversal[j:i]))
            del path[d:]
            if path:
                parent = path[-1]
                if not parent.left:
                    parent.left = node
                else:
                    parent.right = node
            path.append(node)
        return path[0]
```

时间为 O(L)，L 为输入字符串长度，辅助空间为 O(h)，不含新树。

## 边界与验证

数值可以有多位。深度为零的首个节点没有父节点，应保留为整棵树的根。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 字符串 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
