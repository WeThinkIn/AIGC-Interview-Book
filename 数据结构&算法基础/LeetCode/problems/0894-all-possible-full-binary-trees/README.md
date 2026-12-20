# 894. 所有可能的真二叉树

[力扣中国站原题](https://leetcode.cn/problems/all-possible-full-binary-trees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

返回所有含 n 个节点的真二叉树，每个节点要么没有孩子，要么有两个孩子。

## 缓存子树形状，再分别构造独立节点

真二叉树节点数必为奇数。枚举左子树的奇数规模，剩余节点给右子树，组合两边缓存的形状，最后为每个形状创建一棵独立的树。

## 为什么成立

每种形状唯一确定左右子树的大小和形状，因此分解不会重叠。若 n=2k+1，结果数量为第 k 个卡特兰数 Cₖ，输出每棵树要创建 n 个节点。

## Python 3 实现

```python
from functools import cache


class Solution:
    def allPossibleFBT(self, n):
        if n % 2 == 0:
            return []

        @cache
        def shapes(size):
            if size == 1:
                return [None]
            return [
                (l, r)
                for m in range(1, size, 2)
                for l in shapes(m)
                for r in shapes(size - 1 - m)
            ]

        def build(shape):
            node = TreeNode(0)
            if shape is not None:
                node.left = build(shape[0])
                node.right = build(shape[1])
            return node

        return [build(s) for s in shapes(n)]
```

时间为 O(n·Cₖ)，辅助空间为 O(Cₖ+n) 不计输出。

## 边界与验证

缓存不可变的形状，避免直接复用可变节点导致不同树相互影响。只有一个节点时存在一种形状。

本地通过 2 组公开输入和 15 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 递归 · 记忆化 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
