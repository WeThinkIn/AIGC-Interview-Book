# LCR 051. 二叉树中的最大路径和

[力扣中国站原题](https://leetcode.cn/problems/jC7MId/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

求二叉树中任一非空简单路径的最大节点和，路径可从任意节点开始和结束。

## 全局路径可以分叉，向父节点只能延伸一边

后序计算每个孩子提供的最大单臂贡献。小于零的贡献可以丢弃。以当前节点为最高点时可同时取左右两臂，返回父节点时只能取较大的一臂。

## 为什么成立

路径经过父边后只能再接一条孩子边，否则会在当前节点形成三叉。每条完整路径都有唯一最高点，将所有节点处的双臂和取最大即可。

## Python 3 实现

```python
class Solution:
    def maxPathSum(self, root):
        best = root.val
        gain = {}
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = max(0, gain.pop(node.left, 0))
            right = max(0, gain.pop(node.right, 0))
            best = max(best, node.val + left + right)
            gain[node] = node.val + max(left, right)
        return best
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

全树为负时仍需选一个节点，因此全局初值取根的值。只能截断孩子贡献，不能允许空路径成为答案。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
