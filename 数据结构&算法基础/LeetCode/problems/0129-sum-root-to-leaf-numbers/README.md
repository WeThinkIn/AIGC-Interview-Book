# 129. 求根节点到叶节点数字之和

[力扣中国站原题](https://leetcode.cn/problems/sum-root-to-leaf-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/sum-root-to-leaf-numbers/submissions/764037653/)已核对 108/108 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 88.52%。 [查看同语言对比](../../官方判题.md)

把每条从根到叶子的数字路径视作十进制数，求所有这些数之和。

## 用十进制递推传递路径前缀

栈中同时保存节点和到其父亲的路径值。处理节点时用原值乘十再加当前数字。若它是叶子，就把完整路径数加入总和。

## 为什么成立

乘十正好为新数位留出位置。每个叶子对应唯一的根路径，所以各条路径恰好累加一次。

## Python 3 实现

```python
class Solution:
    def sumNumbers(self, root):
        if not root:
            return 0
        stack = [(root, 0)]
        total = 0
        while stack:
            node, value = stack.pop()
            value = value * 10 + node.val
            if node.left:
                stack.append((node.left, value))
            if node.right:
                stack.append((node.right, value))
            if not node.left and not node.right:
                total += value
        return total
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

单边节点仍有后续路径，不能提前计入。路径的前导零不改变数值。h 为树高。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
