# 1123. 最深叶节点的最近公共祖先

[力扣中国站原题](https://leetcode.cn/problems/lowest-common-ancestor-of-deepest-leaves/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

找出二叉树中所有最深叶节点的最近公共祖先。

## 后序同时返回子树高度和最深叶子的公共祖先

给每棵子树记录高度与候选祖先。左右高度相同时取当前节点，否则沿用更高子树的候选。

## 为什么成立

等高非空子树都含有达到最大深度的叶子，跨两侧的最近共同祖先只能是根。高度不同时最深叶全部位于更高一侧。

## Python 3 实现

```python
class Solution:
    def lcaDeepestLeaves(self, root):
        stack = [(root, False)]
        levels = {}
        while stack:
            p, done = stack.pop()
            if not done:
                stack.append((p, True))
                if p.left:
                    stack.append((p.left, False))
                if p.right:
                    stack.append((p.right, False))
            else:
                l, a = levels.pop(p.left, (0, None))
                r, b = levels.pop(p.right, (0, None))
                levels[p] = (1 + max(l, r), p if l == r else a if l > r else b)
        return levels[root][1]
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

左右均空时当前叶自身就是答案。结果返回原树的节点对象，子树状态用完即可移除。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
