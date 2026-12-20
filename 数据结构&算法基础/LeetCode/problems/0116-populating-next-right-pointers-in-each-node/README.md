# 116. 填充每个节点的下一个右侧节点指针

[力扣中国站原题](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node/submissions/764158636/)已核对 59/59 个用例。运行时间 61 ms，击败 **73.28%**，内存 20.4 MB，击败 71.71%。 [查看同语言对比](../../官方判题.md)

给完美二叉树每个节点补上指向同层右侧相邻节点的 next 指针。

## 利用已连通的父层填充完美二叉树的下一层

从根开始按层处理。每个父节点的左孩子连到右孩子，右孩子连到相邻父节点的左孩子。当前层沿已经建立的 next 链向右走。

## 为什么成立

层内相邻的两种关系恰好是同父兄弟和相邻父节点的边界孩子。父层连接完整时，一次遍历就能建立子层的全部连接。

## Python 3 实现

```python
class Solution:
    def connect(self, root):
        start = root
        while start and start.left:
            node = start
            while node:
                node.left.next = node.right
                if node.next:
                    node.right.next = node.next.left
                node = node.next
            start = start.left
        return root
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 逐层收集并串起下一层节点

按从左到右的顺序依次收集每个父节点的左右孩子，在同一个列表内直接把相邻节点连接起来。

完美二叉树每个非叶节点都有两个孩子。父节点有序时，下层列表正好是下一层从左到右的全部节点，覆盖同父与跨父的连接。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。每层最右节点置空。对照版用一层的额外存储，主版则能复用已建立的连接。

```python
class Solution:
    def connect(self, root):
        if not root:
            return None
        level = [root]
        while level and level[0].left:
            nxt = []
            for p in level:
                nxt.extend((p.left, p.right))
            for i in range(len(nxt) - 1):
                nxt[i].next = nxt[i + 1]
            nxt[-1].next = None
            level = nxt
        return root
```

## 边界与验证

依赖完美二叉树的条件，末层之前每个节点都有两个孩子。同层最后一个节点的 next 初始为空。

本地通过 2 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
