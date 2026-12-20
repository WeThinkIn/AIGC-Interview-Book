# LCP 10. 二叉树任务调度

[力扣中国站原题](https://leetcode.cn/problems/er-cha-shu-ren-wu-diao-du/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

二叉树的孩子必须先于父节点完成。两个处理器允许抢占，但同一个任务不能并行执行，求最早完成时间。

## 维护子树的总工作量与双核完工时间

为每棵子树记录总时长与最短双核工期的两倍。两棵子树共同执行时至少要达到总工作量的一半，也至少要达到各自的最短工期。取三者的最大值，最后再加父任务的串行耗时。

## 为什么成立

将两份子调度分成单核片段和双核片段。双核片段可以依次安排，两边单核片段可以两两重叠。若一边仍有多余单核时间，就把另一边的部分双核片段拆开，按原来的依赖次序串行穿插。允许抢占使片段可任意切分，直到两个核满载或有一棵子树已无工作，此时恰好达到下界。

## Python 3 实现

```python
class Solution:
    def minimalExecTime(self, root):
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        work = {None: (0, 0)}
        for node in reversed(order):
            a, x = work[node.left]
            b, y = work[node.right]
            work[node] = (a + b + node.val, max(a + b, x, y) + 2 * node.val)
        return work[root][1] / 2
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

父任务不能与后代重叠。工期可能是半整数，用两倍工期做整数运算，到最后才除以二。

本地通过 3 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
