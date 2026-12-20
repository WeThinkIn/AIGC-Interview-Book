# 148. 排序链表

[中国站原题](https://leetcode.cn/problems/sort-list/) · 链表 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/sort-list/submissions/764031696/)已核对 30/30 个用例。运行时间 28 ms，击败 **95.55%**，内存 40.2 MB，击败 14.30%。 [查看同语言对比](../../官方判题.md)

按值升序重排单链表，目标是对数轮数和常数额外空间。

## 从单节点归并到整条有序链

先统计链表长度。每轮切下两段长度至多为 width 的链表，归并后接入输出。整轮结束把 width 乘二，直到覆盖整条链。

## 为什么成立

初始长度为一的段天然有序。若每段已经有序，两两归并后得到长度至多翻倍的有序段。每轮对每个节点只做常数次访问，且没有递归栈。

## Python 3

```python
class Solution:
    def sortList(self, head):
        def cut(start, size):
            if not start:
                return None
            for _ in range(size - 1):
                if not start.next:
                    return None
                start = start.next
            rest = start.next
            start.next = None
            return rest

        n, node = 0, head
        while node:
            n += 1
            node = node.next
        dummy = ListNode(0, head)
        width = 1
        while width < n:
            tail, cur = dummy, dummy.next
            while cur:
                a = cur
                b = cut(a, width)
                cur = cut(b, width)
                while a and b:
                    if a.val <= b.val:
                        tail.next, a = a, a.next
                    else:
                        tail.next, b = b, b.next
                    tail = tail.next
                tail.next = a or b
                while tail.next:
                    tail = tail.next
            width *= 2
        return dummy.next
```

时间为 O(n log n)，辅助空间为 O(1)。

## 对照实现 · 收集节点引用后使用内建稳定排序

把每个节点本身放进列表，按 val 稳定排序。从末尾向前逐个重建 next，初始后继设为空。

排序给出了所有原节点的最终顺序。逆序写入时，每个节点的新后继已经确定，所有旧链接都会被覆盖。

时间为 O(n log n)，辅助空间为 O(n)。节点身份和值都保留，但需要 O(n) 额外引用。题目进阶要求常数空间时使用主实现的自底向上归并。

```python
from operator import attrgetter


class Solution:
    def sortList(self, head):
        if not head or not head.next:
            return head
        order = []
        while head:
            order.append(head)
            head = head.next
        order.sort(key=attrgetter("val"))
        tail = None
        for node in reversed(order):
            node.next = tail
            tail = node
        return tail
```

## 边界与验证

切段时必须断开原连接。最后不足两段时也要接入剩余节点。相等时优先取左段可保持稳定性。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 随机链表的复制](../0138-copy-list-with-random-pointer/README.md) · [下一题 · 合并 K 个升序链表](../0023-merge-k-sorted-lists/README.md)
