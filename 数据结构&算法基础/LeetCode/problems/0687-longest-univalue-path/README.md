# 687. 最长同值路径

[力扣中国站原题](https://leetcode.cn/problems/longest-univalue-path/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/longest-univalue-path/submissions/764153251/)已核对 71/71 个用例。运行时间 112 ms，击败 **5.45%**，内存 21.6 MB，击败 87.82%。 [查看同语言对比](../../官方判题.md)

求整条路径上节点值都相同的最长路径边数。

## 在最高节点合并两条同值路径

后序遍历得到左右孩子各自能向下延伸的最长同值路径。边的两端不同值时把该方向长度清零。经过当前节点可合并两个方向，向父亲只能上传较长的一侧。

## 为什么成立

每条简单路径都有唯一的最高节点，拆开后左右两段互不重合。逐个最高节点求两段长度之和的最大值即可覆盖最优路径。

## Python 3 实现

```python
class Solution:
    def longestUnivaluePath(self, root):
        if not root:
            return 0
        stack = [(root, False)]
        down = {}
        best = 0
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.left:
                    stack.append((node.left, False))
                if node.right:
                    stack.append((node.right, False))
            else:
                l = down.pop(node.left, 0) + 1
                r = down.pop(node.right, 0) + 1
                if not node.left or node.left.val != node.val:
                    l = 0
                if not node.right or node.right.val != node.val:
                    r = 0
                best = max(best, l + r)
                down[node] = max(l, r)
        return best
```

时间为 O(n) 期望，辅助空间为 O(h)，h 为树高。

## 边界与验证

单个节点的路径长度为零。返回给父亲的长度不能同时走向两个孩子。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树 · 树形 DP

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
