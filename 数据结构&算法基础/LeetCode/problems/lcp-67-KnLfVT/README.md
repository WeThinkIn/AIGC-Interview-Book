# LCP 67. 装饰树

[力扣中国站原题](https://leetcode.cn/problems/KnLfVT/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

在二叉树每条父子边中插入一个值为 −1 的节点，保持原有左右方向。

## 只遍历原节点，在每条边插入一层

访问原节点时先保存它原有的孩子入栈，再用新节点接到对应的左边或右边。新节点以同一方向指向旧孩子。

## 为什么成立

每条原边只会从它的父节点处理一次。栈里仅有原来的节点，故不会把新插入的边再次展开，原树结构也完整保留。

## Python 3 实现

```python
class Solution:
    def expandBinaryTree(self, root):
        if root is None:
            return None
        stack = [root]
        while stack:
            p = stack.pop()
            if p.left:
                stack.append(p.left)
                p.left = TreeNode(-1, p.left, None)
            if p.right:
                stack.append(p.right)
                p.right = TreeNode(-1, None, p.right)
        return root
```

时间为 O(n)，辅助空间为 O(h)，不计新增节点，h 为原树高度。

## 边界与验证

空孩子不添加装饰节点。右边的旧孩子必须接在新节点的右指针上。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
