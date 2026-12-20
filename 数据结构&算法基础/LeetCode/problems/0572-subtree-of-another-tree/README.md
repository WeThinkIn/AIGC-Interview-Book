# 572. 另一棵树的子树

[力扣中国站原题](https://leetcode.cn/problems/subtree-of-another-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/subtree-of-another-tree/submissions/764148298/)已核对 185/185 个用例。运行时间 4 ms，击败 **97.82%**，内存 19.4 MB，击败 58.08%。 [查看同语言对比](../../官方判题.md)

判断一棵二叉树中是否有与另一棵完全相同的子树。

## 带空节点标记的先序流与 KMP 匹配

把目标树先序遍历为包含空标记的序列，预处理前缀匹配长度。主树边遍历边进行 KMP 匹配。

## 为什么成立

补齐每个空孩子后，先序结果可以唯一还原树，且一个非空节点开始的完整子树恰好占一段连续序列。完整匹配不可能在子树内部提前结束。

## Python 3 实现

```python
class Solution:
    def isSubtree(self, root, subRoot):
        def tokens(node):
            stack = [node]
            while stack:
                p = stack.pop()
                if p is None:
                    yield None
                else:
                    yield p.val
                    stack.append(p.right)
                    stack.append(p.left)

        pattern = list(tokens(subRoot))
        failure = [0] * len(pattern)
        j = 0
        for i in range(1, len(pattern)):
            while j and pattern[i] != pattern[j]:
                j = failure[j - 1]
            if pattern[i] == pattern[j]:
                j += 1
            failure[i] = j
        j = 0
        for value in tokens(root):
            while j and value != pattern[j]:
                j = failure[j - 1]
            if value == pattern[j]:
                j += 1
                if j == len(pattern):
                    return True
        return False
```

时间为 O(n+m)，辅助空间为 O(m+h)，m 为目标树大小，h 为主树高度。

## 边界与验证

用独立标记区分空节点与数字，避免单孩子方向或多位数边界造成误匹配。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
