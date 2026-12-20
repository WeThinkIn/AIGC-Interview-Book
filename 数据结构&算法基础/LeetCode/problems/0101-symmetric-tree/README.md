# 101. 对称二叉树

[中国站原题](https://leetcode.cn/problems/symmetric-tree/) · 二叉树 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/symmetric-tree/submissions/764028486/)已核对 201/201 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 85.94%。 [查看同语言对比](../../官方判题.md)

判断一棵二叉树能否沿根节点的中轴镜像重合。

## 成对比较镜像位置

用栈保存需要互为镜像的节点对。两者都为空可以继续，只有一个为空就失败。值相同的非空节点再拆成外侧一对和内侧一对。

## 为什么成立

两棵非空子树互为镜像，当且仅当根值相同且两对交叉子树分别互为镜像。逐层检查正好覆盖这些必要且充分的条件。

## Python 3

```python
class Solution:
    def isSymmetric(self, root):
        stack = [(root.left, root.right)] if root else []
        while stack:
            a, b = stack.pop()
            if a is None or b is None:
                if a is not b:
                    return False
                continue
            if a.val != b.val:
                return False
            stack.append((a.left, b.right))
            stack.append((a.right, b.left))
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

只检查每层的值是否回文，会忽略空孩子方向。两个值相同的右孩子未必互为镜像。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 翻转二叉树](../0226-invert-binary-tree/README.md) · [下一题 · 二叉树的直径](../0543-diameter-of-binary-tree/README.md)
