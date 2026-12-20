# 671. 二叉树中第二小的节点

[力扣中国站原题](https://leetcode.cn/problems/second-minimum-node-in-a-binary-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/second-minimum-node-in-a-binary-tree/submissions/764152262/)已核对 39/39 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 89.24%。 [查看同语言对比](../../官方判题.md)

在父值等于两个孩子较小值的特殊树中找第二小的不同值。

## 只向值等于最小值的节点下探

根就是最小值。遇到与根相等的内部节点，继续搜索两个孩子；遇到更大的值则只用它更新候选并停止下探。

## 为什么成立

每个节点的后代都不比它小。一旦遇到大于根值的节点，它就是整棵子树能提供的最小候选，继续往下不会取得更好的值。

## Python 3 实现

```python
class Solution:
    def findSecondMinimumValue(self, root):
        least = root.val
        best = float("inf")
        stack = [root]
        while stack:
            p = stack.pop()
            if p.val > least:
                if p.val < best:
                    best = p.val
            elif p.left:
                stack.append(p.left)
                stack.append(p.right)
        return best if best < float("inf") else -1
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

所有值相同时返回负一。题设非叶子节点都有两个孩子。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
