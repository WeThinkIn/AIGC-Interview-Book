# 513. 找树左下角的值

[力扣中国站原题](https://leetcode.cn/problems/find-bottom-left-tree-value/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/find-bottom-left-tree-value/submissions/764053120/)已核对 79/79 个用例。运行时间 1 ms，击败 **61.43%**，内存 22 MB，击败 92.31%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 左到右展开整层，保留最后一层首项

逐层生成下一层列表，同一父节点先放左孩子再放右孩子。若不能生成下一层，就返回当前列表的首项。

按照父节点从左到右的顺序加入孩子可保持整层从左到右有序。最后一个非空层的首项就是树底最左节点。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。树只有根时第一次尝试展开就结束。

```python
class Solution:
    def findBottomLeftValue(self, root):
        level = [root]
        while True:
            nxt = []
            for p in level:
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            if not nxt:
                return level[0].val
            level = nxt
```

## 边界与验证

根节点可能只有一个孩子。判断孩子是否存在应依据节点引用，节点值可能为零。w 表示最大层宽。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
