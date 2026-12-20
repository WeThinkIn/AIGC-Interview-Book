# LCR 193. 二叉搜索树的最近公共祖先

[力扣中国站原题](https://leetcode.cn/problems/er-cha-sou-suo-shu-de-zui-jin-gong-gong-zu-xian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

寻找二叉搜索树中两个指定节点的最近公共祖先。

## 沿搜索树找到两条查找路径的分界点

先确定两个目标值的较小者和较大者。如果根值在区间左侧，两个目标都在右子树。根值在区间右侧则都在左子树。否则直接返回根。

## 为什么成立

在两条查找路径仍同行时，更深的共同祖先必在同一侧。第一次遇到路径分开或某条路径终止的节点，它已经是最深的共同节点。h 为树高。

## Python 3 实现

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        lo, hi = sorted((p.val, q.val))
        while root:
            if root.val < lo:
                root = root.right
            elif root.val > hi:
                root = root.left
            else:
                return root
```

时间为 O(h)，辅助空间为 O(1)。

## 边界与验证

祖先可以是目标节点自身，所以边界等于目标值时也必须返回当前节点。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
