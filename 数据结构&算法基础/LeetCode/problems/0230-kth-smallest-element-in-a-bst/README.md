# 230. 二叉搜索树中第 K 小的元素

[中国站原题](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/) · 二叉树 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764028712/)已核对 94/94 个用例。运行时间 0 ms，击败 **100.00%**，内存 22.2 MB，击败 11.13%。 [查看同语言对比](../../官方判题.md)

在二叉搜索树中找按值升序的第 k 个节点，k 从 1 开始。

## 中序访问第 k 次立即停止

压入整条左链，每弹出一个节点就将 k 减一。第一次减到零时返回节点值，尚未访问的右侧部分无需继续遍历。

## 为什么成立

中序遍历恰好按升序弹出节点。停止时已经弹出 k 个节点，尚留在栈里的节点数至多为 h，所以所有压栈和出栈操作合计为 O(h+k)。

## Python 3

```python
class Solution:
    def kthSmallest(self, root, k: int):
        stack = []
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            k -= 1
            if not k:
                return root.val
            root = root.right
```

时间为 O(h+k)，辅助空间为 O(h)。

## 边界与验证

树可能退化成链，h 不一定是对数级。若需频繁查询，可以为每个节点额外维护子树大小。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 验证二叉搜索树](../0098-validate-binary-search-tree/README.md) · [下一题 · 二叉树的右视图](../0199-binary-tree-right-side-view/README.md)
