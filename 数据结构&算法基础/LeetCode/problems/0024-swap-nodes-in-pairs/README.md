# 24. 两两交换链表中的节点

[中国站原题](https://leetcode.cn/problems/swap-nodes-in-pairs/) · 链表 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764031859/)已核对 55/55 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 77.16%。 [查看同语言对比](../../官方判题.md)

把链表中相邻的两节点成对交换，最后剩余的单个节点保留原位。

## 在相邻两节点的前驱处重新接线

维护当前组的前驱 prev。若后面有 A、B 两个节点，先令 A 指向下一组，再让 B 指向 A，最后把 prev 接到 B。处理完后 A 成为下一组的前驱。

## 为什么成立

每轮把未处理部分开头的两个节点连成正确顺序，并保证剩余链表头仍能从组尾访问。每次减少两个未处理节点，最终不足两个时无需操作。

## Python 3

```python
class Solution:
    def swapPairs(self, head):
        prev = dummy = ListNode(0, head)
        while prev.next and prev.next.next:
            first = prev.next
            second = first.next
            first.next = second.next
            second.next = first
            prev.next = second
            prev = first
        return dummy.next
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 直接连接相邻的节点对

记住交换后新头节点。每轮先取出后续链表，再交换当前两个节点，用上轮的尾节点接回当前组。

每轮结束时已经处理的偶数个节点顺序正确，尾部连接着其余未处理的原始链表。

时间为 O(n)，辅助空间为 O(1)。没有创建哨兵节点。末尾若只剩一个节点，保持已有连接即可。

```python
class Solution:
    def swapPairs(self, head):
        if not head or not head.next:
            return head
        new_head = head.next
        tail = None
        while head and head.next:
            b = head.next
            after = b.next
            if tail:
                tail.next = b
            b.next = head
            head.next = after
            tail, head = head, after
        return new_head
```

## 边界与验证

题目要求交换节点。只改节点值在外部保留节点引用时会产生不同结果。

本地已核对 4 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 删除链表的倒数第 N 个结点](../0019-remove-nth-node-from-end-of-list/README.md) · [下一题 · K 个一组翻转链表](../0025-reverse-nodes-in-k-group/README.md)
