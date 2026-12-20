# LCR 152. 验证二叉搜索树的后序遍历序列

[力扣中国站原题](https://leetcode.cn/problems/er-cha-sou-suo-shu-de-hou-xu-bian-li-xu-lie-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给出互异整数序列，判断它是否可以是某棵二叉搜索树的后序遍历。

## 反向扫描后序序列，用栈更新左子树上界

从右向左读，顺序变成根、右子树、左子树。当前值小于栈顶时，弹出刚完成右子树的祖先，最后弹出的祖先成为后续节点的上界。

## 为什么成立

一旦进入某个祖先的左子树，之后读到的该段节点都必须比它小。跳到更外层的左子树时，上界只会收紧。栈保留还可能转入左侧的祖先，每个元素只压入和弹出一次。

## Python 3 实现

```python
class Solution:
    def verifyTreeOrder(self, postorder):
        upper = float("inf")
        stack = []
        for x in reversed(postorder):
            if x >= upper:
                return False
            while stack and x < stack[-1]:
                upper = stack.pop()
            stack.append(x)
        return True
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

题目保证节点值互异。上界需要跨轮保存，不能只比较相邻的两个值。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 树 · 二叉搜索树 · 递归

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
