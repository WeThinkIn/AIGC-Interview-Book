# 701. 二叉搜索树中的插入操作

[力扣中国站原题](https://leetcode.cn/problems/insert-into-a-binary-search-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/insert-into-a-binary-search-tree/submissions/764154104/)已核对 36/36 个用例。运行时间 2 ms，击败 **51.36%**，内存 20.8 MB，击败 75.86%。 [查看同语言对比](../../官方判题.md)

向二叉搜索树插入一个原先不存在的值。

## 沿查找路径在首个空位插入

从根向下比较，较小的值走向左子树，较大的走向右子树。第一次遇到对应方向为空时挂入新叶子。

## 为什么成立

路径上的每个比较都确定了新值相对某个祖先的大小关系。在这条路径末端增加叶子满足全部祖先的约束，也不会改变旧节点之间的顺序。

## Python 3 实现

```python
class Solution:
    def insertIntoBST(self, root, val):
        if not root:
            return TreeNode(val)
        p = root
        while True:
            if val < p.val:
                if not p.left:
                    p.left = TreeNode(val)
                    break
                p = p.left
            else:
                if not p.right:
                    p.right = TreeNode(val)
                    break
                p = p.right
        return root
```

时间为 O(h+1)，h 为树高，辅助空间为 O(1)。

## 边界与验证

空树需直接返回新节点。输入保证没有重复值，不需要定义重复键的放置规则。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
