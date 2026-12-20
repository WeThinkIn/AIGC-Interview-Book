# LCR 194. 二叉树的最近公共祖先

[力扣中国站原题](https://leetcode.cn/problems/er-cha-shu-de-zui-jin-gong-gong-zu-xian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在普通二叉树中找两个给定节点的最近公共祖先，允许其中一个节点就是答案。

## 后序合并两个目标的出现标记

用最低两位分别表示子树内是否包含 p 和 q。后序返回时合并孩子标记，再补上当前节点自身对应的标记。第一次得到二进制 11 时直接返回。

## 为什么成立

祖先一定在后代之后合并标记。首次同时拥有两个目标的节点不存在同样包含两者的更低后代，因而就是最近公共祖先。已合并的孩子标记可以删除。

## Python 3 实现

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        stack = [(root, False)]
        mask = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            bits = mask.pop(node.left, 0) | mask.pop(node.right, 0)
            if node is p:
                bits |= 1
            if node is q:
                bits |= 2
            if bits == 3:
                return node
            mask[node] = bits
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

按节点身份匹配目标。当 p 是 q 的祖先时，要把 p 自身也计入，不能只看左右孩子是否各有一个目标。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
