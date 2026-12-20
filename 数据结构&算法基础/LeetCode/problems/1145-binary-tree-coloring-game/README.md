# 1145. 二叉树着色游戏

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-coloring-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

先手已经选定树中的一个节点，判断后手能否选择一个起点，保证染到更多节点。

## 比较先手起点周围三个连通分量的规模

删除先手起点，树被分成左子树、右子树和父侧分量。统计三部分的节点数，看是否有一部分超过全树的一半。

## 为什么成立

若存在过半分量，后手选择其与先手起点相邻的节点，就能挡住对方并占完整个分量。否则先手起点已经切断了各分量之间的唯一通路，后手只能占据一个不过半的分量。

## Python 3 实现

```python
class Solution:
    def btreeGameWinningMove(self, root, n, x):
        def size(p):
            if not p:
                return 0
            return 1 + size(p.left) + size(p.right)

        stack = [root]
        while stack:
            node = stack.pop()
            if node.val == x:
                break
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        a = size(node.left)
        b = size(node.right)
        return max(a, b, n - 1 - a - b) > n // 2
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

没有父侧或孩子时对应规模为零。题目节点总数是奇数，不存在平局。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
