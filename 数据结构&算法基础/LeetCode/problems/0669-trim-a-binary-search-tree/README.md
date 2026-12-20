# 669. 修剪二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/trim-a-binary-search-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/trim-a-binary-search-tree/submissions/764152124/)已核对 78/78 个用例。运行时间 0 ms，击败 **100.00%**，内存 22.2 MB，击败 25.22%。 [查看同语言对比](../../官方判题.md)

删除二叉搜索树中区间以外的值，保持剩余节点的祖先关系。

## 原地修剪搜索树的左右边界

先下移到首个合法根。沿左边界不断用过小节点的右子树替换它，右边界对称处理过大的节点。

## 为什么成立

小于下界的节点及其左子树可以全部舍弃，只有右子树可能留下节点。有效根左侧不可能超过上界，右侧不可能低于下界，修两条边界就足够。

## Python 3 实现

```python
class Solution:
    def trimBST(self, root, low, high):
        while root and not low <= root.val <= high:
            root = root.right if root.val < low else root.left
        p = root
        while p:
            while p.left and p.left.val < low:
                p.left = p.left.right
            p = p.left
        p = root
        while p:
            while p.right and p.right.val > high:
                p.right = p.right.left
            p = p.right
        return root
```

时间为 O(h)，h 为原树高度，辅助空间为 O(1)。

## 边界与验证

根可能需要连续替换直到为空。两个界限值本身都可以保留。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
