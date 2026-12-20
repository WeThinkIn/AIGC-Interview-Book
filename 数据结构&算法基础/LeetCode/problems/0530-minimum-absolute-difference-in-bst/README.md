# 530. 二叉搜索树的最小绝对差

[力扣中国站原题](https://leetcode.cn/problems/minimum-absolute-difference-in-bst/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/minimum-absolute-difference-in-bst/submissions/764053983/)已核对 190/190 个用例。运行时间 1 ms，击败 **74.86%**，内存 20.6 MB，击败 83.24%。 [查看同语言对比](../../官方判题.md)

求二叉搜索树中两个不同节点值之间的最小绝对差。

## 在中序序列上比较邻项

显式栈中序遍历，只保存刚刚访问的值和目前最小的间距。

## 为什么成立

中序结果按值递增。跨过若干项的差等于沿途各相邻差的总和，不会比其中最小的相邻差更小。

## Python 3 实现

```python
class Solution:
    def getMinimumDifference(self, root):
        stack = []
        previous = float("-inf")
        best = float("inf")
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            best = min(best, root.val - previous)
            previous = root.val
            root = root.right
        return best
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

题目保证至少有两个节点，第一次比较用负无穷哨兵，不产生有效候选。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
