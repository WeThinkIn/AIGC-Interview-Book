# 110. 平衡二叉树

[力扣中国站原题](https://leetcode.cn/problems/balanced-binary-tree/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/balanced-binary-tree/submissions/764041477/)已核对 228/228 个用例。运行时间 0 ms，击败 **100.00%**，内存 20 MB，击败 74.73%。 [查看同语言对比](../../官方判题.md)

判断每棵子树左右高度之差是否都不超过一。

## 后序遍历逐个检查左右高度差

显式后序栈先求出子树高度。父节点在两个孩子都处理完后取出高度，一旦差值超出一就立即结束。

## 为什么成立

节点平衡当且仅当左右子树都平衡且两边高度差不超过一。后序次序保证检查父节点时两个子树都已经通过。

## Python 3 实现

```python
class Solution:
    def isBalanced(self, root):
        if not root:
            return True
        stack = [(root, False)]
        heights = {}
        while stack:
            node, done = stack.pop()
            if done:
                a = heights.pop(node.left, 0)
                b = heights.pop(node.right, 0)
                if abs(a - b) > 1:
                    return False
                heights[node] = 1 + max(a, b)
            else:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 对照实现 · 用平衡树最少节点数限制递归深度

空树高度为零，正常子树返回高度，失败返回负一。受本题五千个节点的限制，遇到第十八层的非空节点就能直接判为不平衡。

平衡树达到高度 h 至少要有 N(h)=1+N(h−1)+N(h−2) 个节点，从 N(0)=0、N(1)=1 可推出 N(18)=6764。其余节点按后序检查两个孩子的高度即可。

时间为 O(n)，辅助空间为 O(min(h, 18))，h 为树高。高度上限来自本题的节点数约束。换成更大的树应重新计算上限，或使用主版的显式栈。

```python
class Solution:
    def isBalanced(self, root):
        def height(node, depth):
            if not node:
                return 0
            # A balanced tree of height 18 would need at least 6764 nodes.
            if depth == 18:
                return -1
            left = height(node.left, depth + 1)
            if left < 0:
                return -1
            right = height(node.right, depth + 1)
            if right < 0 or abs(left - right) > 1:
                return -1
            return 1 + (left if left > right else right)

        return height(root, 1) >= 0
```

## 边界与验证

父节点使用完孩子的高度即可丢弃，保存中的高度只对应当前路径沿途待合并的子树。h 表示树高。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
