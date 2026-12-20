# 337. 打家劫舍 III

[力扣中国站原题](https://leetcode.cn/problems/house-robber-iii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/house-robber-iii/submissions/764045165/)已核对 124/124 个用例。运行时间 4 ms，击败 **36.04%**，内存 20.5 MB，击败 74.59%。 [查看同语言对比](../../官方判题.md)

二叉树中不能同时选择直接相连的节点，求可选节点值之和的最大值。

## 后序合并选择与跳过两种收益

用显式栈执行后序遍历。每棵子树返回跳过根和选择根两种最大收益，先算完左右子树再合并。

## 为什么成立

选择根时两个孩子都必须跳过，收益为根值加两侧跳过状态。跳过根时左右子树互不限制，可各取两个状态的最大值。

## Python 3 实现

```python
class Solution:
    def rob(self, root):
        if not root:
            return 0
        stack = [(root, False)]
        values = []
        while stack:
            node, seen = stack.pop()
            if not node:
                values.append((0, 0))
            elif seen:
                ra, rb = values.pop()
                la, lb = values.pop()
                values.append((max(la, lb) + max(ra, rb), node.val + la + ra))
            else:
                stack.append((node, True))
                stack.append((node.right, False))
                stack.append((node.left, False))
        return max(values[0])
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 对照实现 · 反向遍历层序数组计算两种选取状态

将节点按层写入数组并倒序求解。每个节点保存不选自身的最大值，以及不限选法的最大值。

不选当前节点时左右子树都能自由取最优值。选当前节点时，左右孩子必须跳过。倒序遍历保证这四个子状态均已求出。

时间为 O(n)，辅助空间为 O(n)。显式存储整棵树的状态可以省去反复压入访问标记。单支长链也不依赖递归栈。

```python
class Solution:
    def rob(self, root):
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        dp = {None: (0, 0)}
        for node in reversed(order):
            a, b = dp[node.left]
            c, d = dp[node.right]
            skip = b + d
            dp[node] = (skip, max(skip, node.val + a + c))
        return dp[root][1]
```

## 边界与验证

空子树的两种收益都为零。每次合并弹出已完成的孩子结果，避免为整棵树保存状态。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
