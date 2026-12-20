# 1038. 从二叉搜索树到更大和树

[力扣中国站原题](https://leetcode.cn/problems/binary-search-tree-to-greater-sum-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

把二叉搜索树中每个值替换为不小于它的所有原值之和。

## 按降序访问节点并累加

按右子树、根、左子树的顺序遍历，维护已经访问的原始值之和。在读出一个节点值并计入后，再覆盖节点。

## 为什么成立

严格二叉搜索树的逆中序顺序递减。刚计入当前值时，前缀和所覆盖的恰好是所有不小于当前值的节点。

## Python 3 实现

```python
class Solution:
    def bstToGst(self, root):
        node = root
        stack = []
        total = 0
        while node or stack:
            while node:
                stack.append(node)
                node = node.right
            node = stack.pop()
            total += node.val
            node.val = total
            node = node.left
        return root
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

遍历只依赖原来的左右链接，所以覆盖节点值不会干扰后续访问。h 为树高。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
