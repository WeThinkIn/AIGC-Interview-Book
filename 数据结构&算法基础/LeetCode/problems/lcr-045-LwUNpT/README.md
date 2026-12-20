# LCR 045. 找树左下角的值

[力扣中国站原题](https://leetcode.cn/problems/LwUNpT/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出非空二叉树最深一层最左端的节点值。

## 先右后左入队，最后访问树底最左节点

从根开始做广度优先搜索，每个父节点先加入右孩子，再加入左孩子。队列为空时返回最后取出的节点值。

## 为什么成立

按深度分层的先后次序不变，同层节点按从右到左排列。最后访问的节点恰好是最深一层的最左节点。

## Python 3 实现

```python
from collections import deque


class Solution:
    def findBottomLeftValue(self, root):
        q = deque([root])
        while q:
            node = q.popleft()
            if node.right:
                q.append(node.right)
            if node.left:
                q.append(node.left)
        return node.val
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

根节点可能只有一个孩子。判断孩子是否存在应依据节点引用，节点值可能为零。w 表示最大层宽。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
