# 538. 把二叉搜索树转换为累加树

[力扣中国站原题](https://leetcode.cn/problems/convert-bst-to-greater-tree/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/convert-bst-to-greater-tree/submissions/764147594/)已核对 215/215 个用例。运行时间 2 ms，击败 **64.20%**，内存 20.8 MB，击败 85.03%。 [查看同语言对比](../../官方判题.md)

把二叉搜索树中每个值替换为不小于它的所有原值之和。

## 按降序访问节点并累加

按右子树、根、左子树的顺序遍历，维护已经访问的原始值之和。在读出一个节点值并计入后，再覆盖节点。

## 为什么成立

严格二叉搜索树的逆中序顺序递减。刚计入当前值时，前缀和所覆盖的恰好是所有不小于当前值的节点。

## Python 3 实现

```python
class Solution:
    def convertBST(self, root):
        node = root
        stack = []
        total = 0
        while node or stack:
            while node:
                stack.append(node)
                node = node.right
            node = stack.pop()
            total += node.val
            node.val = total
            node = node.left
        return root
```

时间为 O(n)，辅助空间为 O(h)。

## 对照实现 · 反向 Morris 遍历累加较大键

通过右子树最左侧节点的空左指针暂存返回路径。返回原节点时恢复指针，累加当前键，再向左走。

右、根、左的次序使所有比当前键大的值都先被计入。每个临时指针只建立和拆除一次，原树的结构最终恢复。

时间为 O(n)，辅助空间为 O(1)。没有右孩子时可立刻处理该节点。累加前须读取旧键，临时连接用节点身份判断。

```python
class Solution:
    def convertBST(self, root):
        node = root
        s = 0
        while node:
            if node.right:
                link = node.right
                while link.left and link.left is not node:
                    link = link.left
                if link.left is None:
                    link.left = node
                    node = node.right
                    continue
                link.left = None
            s += node.val
            node.val = s
            node = node.left
        return root
```

## 边界与验证

遍历只依赖原来的左右链接，所以覆盖节点值不会干扰后续访问。h 为树高。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
