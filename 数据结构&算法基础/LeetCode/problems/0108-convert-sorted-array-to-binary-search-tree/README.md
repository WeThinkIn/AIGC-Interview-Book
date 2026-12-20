# 108. 将有序数组转换为二叉搜索树

[中国站原题](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/) · 二叉树 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764028599/)已核对 31/31 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.1 MB，击败 34.09%。 [查看同语言对比](../../官方判题.md)

把严格递增数组变成高度平衡的二叉搜索树，允许多个合法形状。

## 每次取有序区间中点

对半开区间 [lo,hi) 取下标中点。用该元素建根，左半开区间构造左子树，右侧从 mid+1 开始构造右子树。

## 为什么成立

中点左侧都更小、右侧都更大，保证搜索树性质。左右子问题规模至多相差一，按相同方式递归得到的子树高度至多相差一。

## Python 3

```python
class Solution:
    def sortedArrayToBST(self, nums):
        def build(lo, hi):
            if lo >= hi:
                return None
            mid = (lo + hi) // 2
            node = TreeNode(nums[mid])
            node.left = build(lo, mid)
            node.right = build(mid + 1, hi)
            return node

        return build(0, len(nums))
```

时间为 O(n)，辅助空间为 O(log n) 不含输出。

## 边界与验证

不要切片复制子数组。测试应同时检验中序还原原数组和每个节点的平衡条件，不强求某种固定根值。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉树的层序遍历](../0102-binary-tree-level-order-traversal/README.md) · [下一题 · 验证二叉搜索树](../0098-validate-binary-search-tree/README.md)
