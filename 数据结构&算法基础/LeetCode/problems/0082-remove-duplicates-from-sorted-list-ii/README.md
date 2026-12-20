# 82. 删除排序链表中的重复元素 II

[力扣中国站原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-list-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/remove-duplicates-from-sorted-list-ii/submissions/764041293/)已核对 168/168 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 80.01%。 [查看同语言对比](../../官方判题.md)

在有序链表中删除出现不止一次的所有数值，留下原本只出现一次的节点。

## 按相同值的整段决定是否保留

从当前段的首节点开始，沿链表找到下一段的第一个节点。若它就是首节点原来的直接后继，该段长度为 1，可以接到结果尾部。

## 为什么成立

升序保证所有相同值属于同一连续段。每段只检查一次并且只接入单节点段，因此保留的节点恰好对应出现一次的值。

## Python 3 实现

```python
class Solution:
    def deleteDuplicates(self, head):
        dummy = ListNode(0, head)
        tail = dummy
        while head:
            after = head.next
            while after and after.val == head.val:
                after = after.next
            if head.next is after:
                tail.next = head
                tail = head
            head = after
        tail.next = None
        return dummy.next
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 发现重复段再改前驱

相邻节点不同就把前驱移到当前节点，保留原有指针。发现相等时越过整个同值段，只改一次前驱的后继。

有序性保证同值节点连续。每次处理结束，前驱之前以及前驱自身均已确定要保留，它之后接着第一个未处理的节点。

时间为 O(n)，辅助空间为 O(1)。删除连续的多个重复段时前驱不动。哨兵令表头与中间的删除操作一致。

```python
class Solution:
    def deleteDuplicates(self, head):
        dummy = prev = ListNode(0, head)
        while head and head.next:
            if head.val != head.next.val:
                prev, head = head, head.next
                continue
            duplicated = head.val
            while head and head.val == duplicated:
                head = head.next
            prev.next = head
        return dummy.next
```

## 边界与验证

如果最后一段重复，必须把结果尾节点的 next 设为空，否则旧指针仍可能带着被删除的节点。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
