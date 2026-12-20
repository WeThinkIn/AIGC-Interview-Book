# 449. 序列化和反序列化二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/serialize-and-deserialize-bst/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/serialize-and-deserialize-bst/submissions/764147024/)已核对 62/62 个用例。运行时间 67 ms，击败 **91.30%**，内存 22 MB，击败 77.17%。 [查看同语言对比](../../官方判题.md)

把二叉搜索树编码为紧凑字符串，并据此恢复完全相同的树。

## 利用搜索树有序性省去所有空节点标记

按先序遍历写出所有非空节点。重建时栈保存右子树尚未确定的祖先。新值小于栈顶时接到它的左边，否则连续弹出较小节点，接到最后弹出节点的右边。

## 为什么成立

先序遍历离开左子树后首次遇到更大的值，意味着进入某个祖先的右子树。连续弹出的最后一个较小值，正是这个祖先。每个节点至多入栈和出栈各一次。

## Python 3 实现

```python
class Codec:
    def serialize(self, root):
        if not root:
            return ""
        stack = [root]
        data = []
        while stack:
            node = stack.pop()
            data.append(str(node.val))
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        return ",".join(data)

    def deserialize(self, data):
        if not data:
            return None
        values = map(int, data.split(","))
        root = TreeNode(next(values))
        path = [root]
        for value in values:
            child = TreeNode(value)
            if value < path[-1].val:
                path[-1].left = child
            else:
                while path and path[-1].val < value:
                    parent = path.pop()
                parent.right = child
            path.append(child)
        return root
```

时间为 O(n)，辅助空间为 O(n) 含编解码缓冲。

## 对照实现 · 暂存右分支并批量还原先序节点

沿左链读出先序，栈中只保留尚未访问的右子树。解码时预先构造全部节点，维护待连接右孩子的祖先栈。

先序的下一个较小键一定是刚访问节点的左孩子。遇到较大键时，连续弹出的祖先中最后一个正是尚未展开右子树且键小于新值的最高祖先。每个键只入栈和出栈至多一次。

时间为 O(n)，辅助空间为 O(n)。以空串表示空树。题设搜索树键互异，偏斜树也不需要递归。

```python
class Codec:
    def serialize(self, root):
        right = []
        values = []
        while root or right:
            if not root:
                root = right.pop()
            values.append(str(root.val))
            if root.right:
                right.append(root.right)
            root = root.left
        return " ".join(values)

    def deserialize(self, data):
        if not data:
            return None
        nodes = [TreeNode(int(v)) for v in data.split()]
        path = []
        for node in nodes:
            if path:
                if node.val < path[-1].val:
                    path[-1].left = node
                else:
                    parent = path.pop()
                    while path and path[-1].val < node.val:
                        parent = path.pop()
                    parent.right = node
            path.append(node)
        return nodes[0]
```

## 边界与验证

这里依赖严格的二叉搜索树顺序。普通二叉树无法只靠一串先序值恢复形状，空树用空串表示。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 设计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
