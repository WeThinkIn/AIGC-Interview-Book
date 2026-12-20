# 86. 分隔链表

[力扣中国站原题](https://leetcode.cn/problems/partition-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/partition-list/submissions/764035748/)已核对 169/169 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 41.61%。 [查看同语言对比](../../官方判题.md)

把值小于 x 的节点移到其余节点之前，并分别保留两组原有的相对顺序。

## 按条件尾插到两条链表

维护两个哨兵和对应尾指针。沿原链表读取节点，按照是否严格小于 x 接到不同尾部，最后拼接两条链。

## 为什么成立

每个节点只接入所属组一次。尾插保证同组中的先后顺序与遍历顺序一致，拼接后满足分隔条件。

## Python 3 实现

```python
class Solution:
    def partition(self, head, x: int):
        small, large = ListNode(), ListNode()
        a, b = small, large
        while head:
            if head.val < x:
                a.next = head
                a = head
            else:
                b.next = head
                b = head
            head = head.next
        b.next = None
        a.next = large.next
        return small.next
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第二条链的尾节点必须断开原来的后继，否则它可能重新指向第一条链而形成环。等于 x 的节点属于第二组。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
