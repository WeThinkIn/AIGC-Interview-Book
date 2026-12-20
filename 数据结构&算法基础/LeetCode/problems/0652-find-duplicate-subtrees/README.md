# 652. 寻找重复的子树

[力扣中国站原题](https://leetcode.cn/problems/find-duplicate-subtrees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/find-duplicate-subtrees/submissions/764151182/)已核对 175/175 个用例。运行时间 4 ms，击败 **84.51%**，内存 19.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

在二叉树中找出结构和节点值完全相同、出现至少两次的子树，每种只返回一个根节点。

## 给值与左右子树编号组成的三元组分配唯一编号

空树编号为零。用显式栈做后序遍历，孩子编号都确定后，以当前值和有序的两个孩子编号作为键，取得当前子树编号。计数恰好到二时收集一次。

## 为什么成立

叶节点编号由节点值决定。若左右子树的相同编号各自代表相同结构，那么两个三元组相等当且仅当整棵子树相同。固定长度的键避免反复拼接长串。

## Python 3 实现

```python
class Solution:
    def findDuplicateSubtrees(self, root):
        if not root:
            return []
        ids = {None: 0}
        labels = {}
        counts = [0]
        duplicates = []
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                key = (node.val, ids[node.left], ids[node.right])
                code = labels.setdefault(key, len(labels) + 1)
                if code == len(counts):
                    counts.append(0)
                counts[code] += 1
                if counts[code] == 2:
                    duplicates.append(node)
                ids[node] = code
            else:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
        return duplicates
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

左右孩子的顺序不可交换。重复次数大于二时只保留第一次被确认重复的节点。

本地通过 3 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 哈希表 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
