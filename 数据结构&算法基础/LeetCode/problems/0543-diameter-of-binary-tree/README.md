# 543. 二叉树的直径

[中国站原题](https://leetcode.cn/problems/diameter-of-binary-tree/) · 二叉树 · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764032726/)已核对 106/106 个用例。运行时间 3 ms，击败 **87.61%**，内存 21.4 MB，击败 99.98%。 [查看同语言对比](../../官方判题.md)

求树中任意两节点间最长简单路径所包含的边数。

## 后序合并两条向下的最长链

后序遍历时保留孩子的子树高度。在当前节点，左高加右高是经过它的最长路径边数，向父节点只能上交一侧较高的高度加一。

## 为什么成立

每条简单路径都有唯一的最高节点，两端分别位于该节点两侧或有一端就是它自身。遍历所有最高节点即可覆盖最优路径。合并后删除两个孩子的高度记录，只保留仍需使用的结果。

## Python 3

```python
class Solution:
    def diameterOfBinaryTree(self, root):
        best = 0
        stack = [(root, False)] if root else []
        heights = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = heights.pop(node.left, 0)
            right = heights.pop(node.right, 0)
            best = max(best, left + right)
            heights[node] = 1 + max(left, right)
        return best
```

时间为 O(n)，辅助空间为 O(h)。

## 对照实现 · 把后序高度保存在连续栈中

按根、右、左记录节点，反向遍历。若有右孩子则先弹出右高，再按相同方式取出左高。用高度和更新直径，压入当前树高。

反向序列中每棵子树连续出现，收束为唯一高度。每条路径都会在其最高点被考察一次，该点左右两侧能达到的最长距离之和就是候选值。

时间为 O(n)，辅助空间为 O(n)。高度按节点计数，直径按边计数。整棵树的顺序表换掉了主实现对高度字典的访问。

```python
class Solution:
    def diameterOfBinaryTree(self, root):
        if not root:
            return 0
        todo = [root]
        order = []
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        depth = []
        best = 0
        for node in reversed(order):
            right = depth.pop() if node.right else 0
            left = depth.pop() if node.left else 0
            if left + right > best:
                best = left + right
            depth.append(1 + (left if left > right else right))
        return best
```

## 边界与验证

路径不一定经过根。高度按节点数记录，而直径按边数记录，单节点树的答案是零。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 对称二叉树](../0101-symmetric-tree/README.md) · [下一题 · 二叉树的层序遍历](../0102-binary-tree-level-order-traversal/README.md)
