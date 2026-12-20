# 226. 翻转二叉树

[中国站原题](https://leetcode.cn/problems/invert-binary-tree/) · 二叉树 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/invert-binary-tree/submissions/764028448/)已核对 77/77 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 20.36%。 [查看同语言对比](../../官方判题.md)

原地把二叉树翻转成镜像，返回原根节点。

## 逐个节点交换两棵子树

用栈遍历所有非空节点。弹出节点后把左右引用同时交换，再把两个孩子依次压栈。

## 为什么成立

一棵树的镜像由根、右子树的镜像和左子树的镜像组成。先交换根处两条边，再对子树做相同操作，归纳可知得到整树镜像。

## Python 3

```python
class Solution:
    def invertTree(self, root):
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

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉树的最大深度](../0104-maximum-depth-of-binary-tree/README.md) · [下一题 · 对称二叉树](../0101-symmetric-tree/README.md)
