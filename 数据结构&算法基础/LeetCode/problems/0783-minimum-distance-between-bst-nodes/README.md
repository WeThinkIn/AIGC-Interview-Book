# 783. 二叉搜索树节点最小距离

[力扣中国站原题](https://leetcode.cn/problems/minimum-distance-between-bst-nodes/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

返回二叉搜索树中两个不同节点的最小值差。

## 在中序遍历中实时更新最小间距

沿左链入栈，出栈后访问右子树。按升序访问每个值时只和前一个值比较。

## 为什么成立

有序序列中非相邻两项的差是多个非负相邻差之和，必然存在一个不更大的相邻差。枚举相邻节点就能找到最小值。

## Python 3 实现

```python
class Solution:
    def minDiffInBST(self, root):
        stack = []
        prev = None
        best = float("inf")
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            if prev is not None:
                best = min(best, root.val - prev)
            prev = root.val
            root = root.right
        return best
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

节点值允许为零，因此使用空值标记尚未访问第一个节点的状态。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
