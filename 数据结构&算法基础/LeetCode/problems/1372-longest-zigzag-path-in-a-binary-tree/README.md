# 1372. 二叉树中的最长交错路径

[力扣中国站原题](https://leetcode.cn/problems/longest-zigzag-path-in-a-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求二叉树中连续向左、向右交替移动的最长向下路径边数。

## 沿树向下传递两种末步方向的长度

为每个节点保存以左边和右边进入时的最长交错长度。向左时只能接在上一步向右的路径之后，向右时反过来。

## 为什么成立

任一到达孩子的非空路径都经过父节点，删去最后一条边后方向必须相反。长度零又允许在父节点重新开始，因此更新恰好覆盖所有路径。

## Python 3 实现

```python
class Solution:
    def longestZigZag(self, root):
        todo = [(root, 0, 0)]
        best = 0
        while todo:
            p, left, right = todo.pop()
            best = max(best, left, right)
            if p.left:
                todo.append((p.left, right + 1, 0))
            if p.right:
                todo.append((p.right, 0, left + 1))
        return best
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

路径按边数计。单节点树为零，纯左链或纯右链最长只有一条边。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
