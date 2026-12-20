# 653. 两数之和 IV - 输入二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/two-sum-iv-input-is-a-bst/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/two-sum-iv-input-is-a-bst/submissions/764151255/)已核对 423/423 个用例。运行时间 3 ms，击败 **83.50%**，内存 21.5 MB，击败 97.57%。 [查看同语言对比](../../官方判题.md)

判断二叉搜索树中是否有两个不同节点的值加起来等于 k。

## 遍历节点时检查已见补数

遍历时维护已访问值的集合。每读一个新节点，先查集合中是否含有它的补数，再加入当前值。

## 为什么成立

任何可行节点对都有访问先后。当后一个节点被访问时，前一个已经进入集合，必能找到对应补数。

## Python 3 实现

```python
class Solution:
    def findTarget(self, root, k):
        seen = set()
        stack = [root] if root else []
        while stack:
            node = stack.pop()
            if k - node.val in seen:
                return True
            seen.add(node.val)
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        return False
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

检查放在插入之前，避免把同一个节点使用两次。此方法也适用于一般二叉树。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
