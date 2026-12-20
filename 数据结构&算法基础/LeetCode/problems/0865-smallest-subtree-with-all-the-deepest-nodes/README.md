# 865. 具有所有最深节点的最小子树

[力扣中国站原题](https://leetcode.cn/problems/smallest-subtree-with-all-the-deepest-nodes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找包含全部最深节点的最小子树，返回它的根。

## 后序同时返回子树高度与最深节点的公共祖先

子树递归返回高度和能覆盖该子树所有最深节点的最低祖先。比较左右高度，相同时选当前节点，否则传递更深一侧的候选。

## 为什么成立

两侧同高且非空时，最深节点分布在左右两边，任何严格后代都无法同时包含它们。两侧不等高时所有最深节点都集中在更深的一边。

## Python 3 实现

```python
class Solution:
    def subtreeWithAllDeepest(self, root):
        def solve(p):
            if not p:
                return 0, None
            a, x = solve(p.left)
            b, y = solve(p.right)
            if a == b:
                return a + 1, p
            return (a + 1, x) if a > b else (b + 1, y)

        return solve(root)[1]
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

叶子节点的左右高度均为零，因此会自然返回自身。题设节点总数最多五百。

本地通过 3 组公开输入和 81 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
