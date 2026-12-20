# 707. 设计链表

[力扣中国站原题](https://leetcode.cn/problems/design-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/design-linked-list/submissions/764154394/)已核对 53/53 个用例。运行时间 17 ms，击败 **98.53%**，内存 20.6 MB，击败 9.51%。 [查看同语言对比](../../官方判题.md)

实现按下标读取、插入、删除以及首尾插入的链表。

## 用环形哨兵统一双向链表的边界操作

双向链表用同一个虚拟节点连接首尾。查找时从较近一端走，指定位置插入总是插在定位节点之前，尾插对应插到哨兵之前。

## 为什么成立

链表的相邻节点互为前驱后继。插入把一对相邻节点之间的连接改成经过新节点，删除则恢复直接连接。空表的首尾都指向哨兵，规则仍然适用。

## Python 3 实现

```python
class MyLinkedList:
    class Item:
        __slots__ = ("val", "prev", "next")

        def __init__(self, val):
            self.val = val

    def __init__(self):
        self.dummy = self.Item(0)
        self.dummy.next = self.dummy.prev = self.dummy
        self.size = 0

    def _at(self, index):
        if index < self.size // 2:
            node = self.dummy.next
            for _ in range(index):
                node = node.next
        else:
            node = self.dummy
            for _ in range(self.size - index):
                node = node.prev
        return node

    def get(self, index):
        return self._at(index).val if 0 <= index < self.size else -1

    def addAtHead(self, val):
        self.addAtIndex(0, val)

    def addAtTail(self, val):
        self.addAtIndex(self.size, val)

    def addAtIndex(self, index, val):
        if not 0 <= index <= self.size:
            return
        right = self._at(index)
        node = self.Item(val)
        node.prev, node.next = right.prev, right
        right.prev.next = node
        right.prev = node
        self.size += 1

    def deleteAtIndex(self, index):
        if not 0 <= index < self.size:
            return
        node = self._at(index)
        node.prev.next = node.next
        node.next.prev = node.prev
        self.size -= 1
```

时间为 首尾插入 O(1)，按下标 O(1+min(i,n−i))，辅助空间为 O(n)。

## 边界与验证

下标等于长度时允许插入，不能读取或删除。每次修改都要同步维护两个方向的指针和长度。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
