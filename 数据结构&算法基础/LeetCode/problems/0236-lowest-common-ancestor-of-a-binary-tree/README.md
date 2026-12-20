# 236. 二叉树的最近公共祖先

[中国站原题](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/) · 二叉树 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764028980/)已核对 33/33 个用例。运行时间 145 ms，击败 **54.41%**，内存 46.6 MB，击败 98.23%。 [查看同语言对比](../../官方判题.md)

在普通二叉树中找两个给定节点的最近公共祖先，允许其中一个节点就是答案。

## 后序合并两个目标的出现标记

用最低两位分别表示子树内是否包含 p 和 q。后序返回时合并孩子标记，再补上当前节点自身对应的标记。第一次得到二进制 11 时直接返回。

## 为什么成立

祖先一定在后代之后合并标记。首次同时拥有两个目标的节点不存在同样包含两者的更低后代，因而就是最近公共祖先。已合并的孩子标记可以删除。

## Python 3

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        stack = [(root, False)]
        mask = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            bits = mask.pop(node.left, 0) | mask.pop(node.right, 0)
            if node is p:
                bits |= 1
            if node is q:
                bits |= 2
            if bits == 3:
                return node
            mask[node] = bits
```

时间为 O(n)，辅助空间为 O(h)。

## 对照实现 · 遇齐两个节点后沿父指针回溯

遍历到两个目标都已有父指针时停止。保存第一个目标到根的整条路径，沿第二个目标的父指针回溯，第一次命中的节点就是答案。

根到两个节点的路径有一个公共前缀。第二条路径逆向经过的第一个公共节点，正好是这个前缀的末端。

时间为 期望 O(n)，辅助空间为 O(n)。两个节点保证存在。相对后序遍历可能更早停止，但父指针表需要保存已发现的节点。

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        parent = {root: None}
        stack = [root]
        while p not in parent or q not in parent:
            node = stack.pop()
            if node.right:
                parent[node.right] = node
                stack.append(node.right)
            if node.left:
                parent[node.left] = node
                stack.append(node.left)
        ancestors = set()
        while p:
            ancestors.add(p)
            p = parent[p]
        while q not in ancestors:
            q = parent[q]
        return q
```

## 边界与验证

按节点身份匹配目标。当 p 是 q 的祖先时，要把 p 自身也计入，不能只看左右孩子是否各有一个目标。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 路径总和 III](../0437-path-sum-iii/README.md) · [下一题 · 二叉树中的最大路径和](../0124-binary-tree-maximum-path-sum/README.md)
