# 700. 二叉搜索树中的搜索

[力扣中国站原题](https://leetcode.cn/problems/search-in-a-binary-search-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/search-in-a-binary-search-tree/submissions/764154051/)已核对 36/36 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.7 MB，击败 50.07%。 [查看同语言对比](../../官方判题.md)

在二叉搜索树中找到指定值的节点并返回以它为根的子树。

## 沿搜索树的一条路径查找

目标较小时向左走，较大时向右走，遇到相等的节点或空位置时退出。

## 为什么成立

搜索树的大小关系排除了另一侧子树中出现目标的可能性。每次选择后仍保留所有可能的答案。

## Python 3 实现

```python
class Solution:
    def searchBST(self, root, val):
        while root and root.val != val:
            root = root.left if val < root.val else root.right
        return root
```

时间为 O(h)，h 为树高，辅助空间为 O(1)。

## 边界与验证

返回原树中的节点引用，未找到时返回空节点。迭代方式可以处理退化长链。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
