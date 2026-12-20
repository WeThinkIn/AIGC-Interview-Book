# 623. 在二叉树中增加一行

[力扣中国站原题](https://leetcode.cn/problems/add-one-row-to-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/add-one-row-to-tree/submissions/764149824/)已核对 109/109 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.1 MB，击败 89.29%。 [查看同语言对比](../../官方判题.md)

在指定深度插入一整行新节点，并让原有子树保持左右方向。

## 定位父层后同时接回旧子树

逐层走到目标深度的上一层，在每个父节点下建立左右两个节点。左侧新节点接住旧左子树，右侧新节点接住旧右子树。

## 为什么成立

这一层的每个父节点都会提供两个插入位置，且原有子树只属于一个父节点。逐个改接因而会将所有原子树准确下移一层。

## Python 3 实现

```python
class Solution:
    def addOneRow(self, root, val, depth):
        if depth == 1:
            return TreeNode(val, root, None)
        level = [root]
        for _ in range(depth - 2):
            level = [q for p in level for q in (p.left, p.right) if q]
        for p in level:
            p.left = TreeNode(val, p.left, None)
            p.right = TreeNode(val, None, p.right)
        return root
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽，不计新节点。

## 边界与验证

深度一需要返回新根，并让旧根成为它的左孩子。原先没有孩子的位置也要新增节点。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
