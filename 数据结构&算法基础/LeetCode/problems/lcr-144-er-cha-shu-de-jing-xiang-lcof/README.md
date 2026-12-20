# LCR 144. 翻转二叉树

[力扣中国站原题](https://leetcode.cn/problems/er-cha-shu-de-jing-xiang-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

原地把二叉树翻转成镜像，返回原根节点。

## 逐个节点交换两棵子树

用栈遍历所有非空节点。弹出节点后把左右引用同时交换，再把两个孩子依次压栈。

## 为什么成立

一棵树的镜像由根、右子树的镜像和左子树的镜像组成。先交换根处两条边，再对子树做相同操作，归纳可知得到整树镜像。

## Python 3 实现

```python
class Solution:
    def flipTree(self, root):
        stack = [root] if root else []
        while stack:
            node = stack.pop()
            node.left, node.right = node.right, node.left
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        return root
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

不要先赋值给左指针再从它读旧值。两次连续翻转应恢复每一条原始边。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
