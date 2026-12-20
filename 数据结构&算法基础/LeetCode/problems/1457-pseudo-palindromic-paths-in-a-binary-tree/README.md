# 1457. 二叉树中的伪回文路径

[力扣中国站原题](https://leetcode.cn/problems/pseudo-palindromic-paths-in-a-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计二叉树中从根到叶的路径，有多少条路径上的数字能重排成回文。

## 用一个位集合记录路径中各数字次数的奇偶性

访问数字 x 时翻转整数的第 x 位。到叶节点时若集合中只有一个置位或没有置位，就把答案加一。

## 为什么成立

回文的对称位置两两相同，只有中间位置能容纳一个奇数次数字。异或恰好跟踪每种数字出现次数的奇偶性，x 与 x−1 按位与会消去最低的置位。

## Python 3 实现

```python
class Solution:
    def pseudoPalindromicPaths(self, root):
        total = 0
        stack = [(root, 0)]
        while stack:
            node, bits = stack.pop()
            bits ^= 1 << node.val
            if node.left:
                stack.append((node.left, bits))
            if node.right:
                stack.append((node.right, bits))
            if not node.left and not node.right and bits & (bits - 1) == 0:
                total += 1
        return total
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

路径必须在叶节点结束。每个分支携带自己的整数状态，显式栈可处理很深的树，h 为树高。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 树 · 深度优先搜索 · 广度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
