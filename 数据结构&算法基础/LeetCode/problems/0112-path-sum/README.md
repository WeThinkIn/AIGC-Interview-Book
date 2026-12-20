# 112. 路径总和

[力扣中国站原题](https://leetcode.cn/problems/path-sum/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/path-sum/submissions/764041540/)已核对 118/118 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.9 MB，击败 77.10%。 [查看同语言对比](../../官方判题.md)

判断是否有一条从根到叶的路径，其节点值之和等于目标。

## 深度优先搜索记录剩余路径和

栈中保存节点和走到它之前尚需凑出的和。扣除自身后，将余额随孩子一起入栈。

## 为什么成立

对任一栈项，目标减去根到其父节点的路径和等于所存余额。因此到达叶子并扣至零恰好满足题意。

## Python 3 实现

```python
class Solution:
    def hasPathSum(self, root, targetSum):
        if not root:
            return False
        stack = [(root, targetSum)]
        while stack:
            node, rest = stack.pop()
            rest -= node.val
            if not node.left and not node.right and rest == 0:
                return True
            if node.right:
                stack.append((node.right, rest))
            if node.left:
                stack.append((node.left, rest))
        return False
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 对照实现 · 沿单支下降，只缓存分叉

用变量保存当前节点及路径累加和。只有左右孩子都存在时才把右分支和此时的总和压栈。

每个分支要么立即进入，要么带着父路径的精确和等待访问。只在叶子处判断，所以遍历完整且不会误判内部节点。

时间为 O(n)，辅助空间为 O(h)，单链时 O(1)。负数会让路径和降低，不能在中途超过目标时停止。

```python
class Solution:
    def hasPathSum(self, root, targetSum):
        if not root:
            return False
        stack = []
        node, total = root, 0
        while True:
            total += node.val
            if node.left:
                if node.right:
                    stack.append((node.right, total))
                node = node.left
            elif node.right:
                node = node.right
            elif total == targetSum:
                return True
            elif stack:
                node, total = stack.pop()
            else:
                return False
```

## 边界与验证

中途余额为零仍须检查是否为叶子。节点可以为负，余额变负不能剪枝。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
