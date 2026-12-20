# 1932. 合并多棵二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/merge-bsts-to-create-single-bst/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给出多棵至多三节点的二叉搜索树，允许用根值等于某个叶值的树替代该叶，判断能否全部合成一棵搜索树。

## 从唯一可能的根出发，在叶节点接入同值子树

用根值索引所有小树，找出没有作为其他树孩子出现的唯一候选根。遍历时遇到同值叶就接上对应小树的孩子，同时为每个节点传递祖先规定的严格上下界。

## 为什么成立

除最终根外，每棵树都必须通过与其根同值的叶接入。搜索树不允许重复键，满足匹配条件时接入位置只能有一个。严格界限排除了会破坏祖先顺序的接法，剩余根为空才表示全部合并。

## Python 3 实现

```python
class Solution:
    def canMerge(self, trees):
        roots = {r.val: r for r in trees}
        children = {c.val for r in trees for c in (r.left, r.right) if c}
        choices = roots.keys() - children
        if len(choices) != 1:
            return None
        root = roots.pop(choices.pop())
        stack = [(root, 0, 50001)]
        while stack:
            node, lo, hi = stack.pop()
            x = node.val
            if not lo < x < hi:
                return None
            if not node.left and not node.right and x in roots:
                new = roots.pop(x)
                node.left, node.right = new.left, new.right
            if node.left:
                stack.append((node.left, lo, x))
            if node.right:
                stack.append((node.right, x, hi))
        return None if roots else root
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

仅验证父子大小关系无法发现越过祖先界限的节点。上下界使用题面中一到五万的键值范围。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
