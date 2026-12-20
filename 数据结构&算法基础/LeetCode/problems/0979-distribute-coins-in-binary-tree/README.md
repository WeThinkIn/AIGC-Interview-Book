# 979. 在二叉树中分配硬币

[力扣中国站原题](https://leetcode.cn/problems/distribute-coins-in-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次沿一条树边移动一枚硬币，求使每个节点恰有一枚的最少移动次数。

## 按每条边必须搬运的净硬币数计费

后序计算子树硬币总量减去节点数的差额。左右子树差额的绝对值就是对应边必须承担的搬运次数。

## 为什么成立

每棵非根子树只有一条对外连接边，盈余或缺口都必须经过该边。先汇集多余硬币再向缺少的子树分配，可以使每条边只按所需方向搬运。

## Python 3 实现

```python
class Solution:
    def distributeCoins(self, root):
        moves = 0

        def balance(p):
            nonlocal moves
            if not p:
                return 0
            a, b = balance(p.left), balance(p.right)
            moves += abs(a) + abs(b)
            return a + b + p.val - 1

        balance(root)
        return moves
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

总硬币数等于节点数，根最终差额为零。负差额表示需要从外部接收硬币。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树 · 树形 DP

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
