# 998. 最大二叉树 II

[力扣中国站原题](https://leetcode.cn/problems/maximum-binary-tree-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

原数组末尾追加一个新值，更新由区间最大值递归建立的二叉树。

## 沿最大二叉树右侧路径寻找插入点

若新值超过根就让整棵树成为其左子树。否则沿右孩子下降，找到首个小于新值的子树，把新节点插入到其上方。

## 为什么成立

追加位置在原数组最右侧。只要当前根仍是最大值，左区间和根都不受影响，变化只能进入右区间。新值成为最大值时，此前的完整区间恰为其左侧。

## Python 3 实现

```python
class Solution:
    def insertIntoMaxTree(self, root, val):
        p = TreeNode(val)
        if val > root.val:
            p.left = root
            return p
        q = root
        while q.right and q.right.val > val:
            q = q.right
        p.left = q.right
        q.right = p
        return root
```

时间为 O(h)，辅助空间为 O(1)，不含新节点。

## 边界与验证

原树非空且数值互异。新值最小时会成为最右节点的右孩子。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
