# 117. 填充每个节点的下一个右侧节点指针 II

[力扣中国站原题](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node-ii/submissions/764145063/)已核对 55/55 个用例。运行时间 53 ms，击败 **81.10%**，内存 20.3 MB，击败 21.20%。 [查看同语言对比](../../官方判题.md)

为任意二叉树补齐同层向右的 next 指针，允许节点缺少一个或两个孩子。

## 按父层顺序串起下一层实际存在的孩子

遍历当前层的 next 链，遇到非空左、右孩子就接到下一层链表尾部。用虚拟头节点记录下一层起点。

## 为什么成立

当前层从左到右排列，孩子按先左后右追加，得到的下一条链自然也是从左到右排列。每个非根节点只追加一次。

## Python 3 实现

```python
class Solution:
    def connect(self, root):
        start = root
        while start:
            dummy = Node()
            tail = dummy
            while start:
                if start.left:
                    tail.next = start.left
                    tail = tail.next
                if start.right:
                    tail.next = start.right
                    tail = tail.next
                start = start.next
            start = dummy.next
        return root
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 用下一层的首尾指针省去辅助节点

沿当前层已经建好的 next 链前进，依次把左、右孩子接在下一层末尾。单独记录该层遇到的第一个孩子。

当前层按从左到右的次序访问，每个父节点先左后右加入孩子，正好形成下一层的水平次序。首节点提供下一轮入口。

时间为 O(n)，辅助空间为 O(1)。空树直接结束。树可以稀疏，只有确认存在孩子后才更新尾指针，最右端以空指针收尾。

```python
class Solution:
    def connect(self, root):
        first = root
        while first:
            node = first
            first = tail = None
            while node:
                if node.left:
                    if tail:
                        tail.next = node.left
                    else:
                        first = node.left
                    tail = node.left
                if node.right:
                    if tail:
                        tail.next = node.right
                    else:
                        first = node.right
                    tail = node.right
                node = node.next
            if tail:
                tail.next = None
        return root
```

## 边界与验证

下一层首节点可能来自很靠右的父节点，不能固定从当前最左节点的左孩子下移。

本地通过 2 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
