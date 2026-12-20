# 2196. 根据描述创建二叉树

[力扣中国站原题](https://leetcode.cn/problems/create-binary-tree-from-descriptions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

根据若干父子关系和左右标记重建二叉树，返回根节点。

## 按节点值复用对象并排除所有子节点

建立节点值到节点对象的映射，按描述连接对应的左孩子或右孩子。另用集合记录做过孩子的值，从所有节点中找出唯一未出现于该集合的节点。

## 为什么成立

每个值都指向同一个对象，因此无论先遇到父边还是子边，所有连接都会保留下来。有效树中只有根的入度为零，故排除孩子后可以唯一定位根。

## Python 3 实现

```python
class Solution:
    def createBinaryTree(self, descriptions):
        nodes = {}
        children = set()
        for p, c, left in descriptions:
            if p not in nodes:
                nodes[p] = TreeNode(p)
            if c not in nodes:
                nodes[c] = TreeNode(c)
            if left:
                nodes[p].left = nodes[c]
            else:
                nodes[p].right = nodes[c]
            children.add(c)
        return next(node for x, node in nodes.items() if x not in children)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

描述未必按层序给出，也可能先出现叶子相关的边。节点值互不相同。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 数组 · 哈希表 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
