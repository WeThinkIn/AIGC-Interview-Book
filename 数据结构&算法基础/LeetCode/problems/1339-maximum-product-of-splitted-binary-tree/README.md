# 1339. 分裂二叉树的最大乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-of-splitted-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

从二叉树中删除一条边，使两部分节点和的乘积最大，最后对指定整数取模。

## 用子树和枚举每一条切边

先记录父节点在前的遍历次序，逆序计算每棵子树的和。取任一非根子树的和 s，另一部分的和即总和减 s。

## 为什么成立

每条边唯一对应其下方的一个子树，所以枚举这些乘积覆盖了全部切法。节点值为正且至少有两个节点，额外枚举的零乘积不会胜出。

## Python 3 实现

```python
class Solution:
    def maxProduct(self, root):
        order = [root]
        for v in order:
            if v.left:
                order.append(v.left)
            if v.right:
                order.append(v.right)
        sums = {None: 0}
        for v in reversed(order):
            sums[v] = v.val + sums[v.left] + sums[v.right]
        total = sums[root]
        return max(s * (total - s) for s in sums.values()) % 1000000007
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

比较时保留完整整数，选定最大乘积后才取模。迭代遍历可以处理深链。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
