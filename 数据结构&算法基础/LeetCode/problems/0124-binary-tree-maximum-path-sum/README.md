# 124. 二叉树中的最大路径和

[中国站原题](https://leetcode.cn/problems/binary-tree-maximum-path-sum/) · 二叉树 · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764031745/)已核对 97/97 个用例。运行时间 6 ms，击败 **93.14%**，内存 23.5 MB，击败 67.77%。 [查看同语言对比](../../官方判题.md)

求二叉树中任一非空简单路径的最大节点和，路径可从任意节点开始和结束。

## 全局路径可以分叉，向父节点只能延伸一边

后序计算每个孩子提供的最大单臂贡献。小于零的贡献可以丢弃。以当前节点为最高点时可同时取左右两臂，返回父节点时只能取较大的一臂。

## 为什么成立

路径经过父边后只能再接一条孩子边，否则会在当前节点形成三叉。每条完整路径都有唯一最高点，将所有节点处的双臂和取最大即可。

## Python 3

```python
class Solution:
    def maxPathSum(self, root):
        best = root.val
        gain = {}
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = max(0, gain.pop(node.left, 0))
            right = max(0, gain.pop(node.right, 0))
            best = max(best, node.val + left + right)
            gain[node] = node.val + max(left, right)
        return best
```

时间为 O(n)，辅助空间为 O(h)。

## 对照实现 · 逆序遍历并用栈保存分支贡献

先把根、右、左顺序的遍历结果存入列表，倒序后就是左、右、根。每个节点弹出孩子能向上延伸的非负贡献，用两边之和更新最大路径，再把单边较大贡献传给父节点。

每条简单路径都有一个最高点，最高点两侧可以独立决定是否延伸到左右子树。后序访问确保所有需要的子树结果已在栈顶。

时间为 O(n)，辅助空间为 O(n)。全负树仍需选择一个节点，故最大值从根的值开始。保存整棵树的遍历顺序避免了按节点查表。

```python
class Solution:
    def maxPathSum(self, root):
        order = []
        todo = [root]
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        best = root.val
        gains = []
        for node in reversed(order):
            right = gains.pop() if node.right else 0
            left = gains.pop() if node.left else 0
            through = node.val + left + right
            if through > best:
                best = through
            one = node.val + (left if left > right else right)
            gains.append(one if one > 0 else 0)
        return best
```

## 边界与验证

全树为负时仍需选一个节点，因此全局初值取根的值。只能截断孩子贡献，不能允许空路径成为答案。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉树的最近公共祖先](../0236-lowest-common-ancestor-of-a-binary-tree/README.md) · [下一题 · 岛屿数量](../0200-number-of-islands/README.md)
