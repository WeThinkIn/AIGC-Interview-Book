# 1026. 节点与其祖先之间的最大差值

[力扣中国站原题](https://leetcode.cn/problems/maximum-difference-between-node-and-ancestor/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

求二叉树中任意祖先与后代节点值的最大绝对差。

## 在每条根路径上维护最大与最小节点值

栈中保存节点与沿途极值，访问时把当前节点也纳入区间，再用区间宽度更新答案。

## 为什么成立

同一根路径上的任意两节点都有祖先关系，最大差由路径上的最大和最小值取得。所有合法的祖孙对至少会在访问后代时被覆盖。

## Python 3 实现

```python
class Solution:
    def maxAncestorDiff(self, root):
        stack = [(root, root.val, root.val)]
        ans = 0
        while stack:
            p, lo, hi = stack.pop()
            lo = min(lo, p.val)
            hi = max(hi, p.val)
            ans = max(ans, hi - lo)
            if p.left:
                stack.append((p.left, lo, hi))
            if p.right:
                stack.append((p.right, lo, hi))
        return ans
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

不能直接用整棵树的极值相减，它们可能位于不同分支。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
