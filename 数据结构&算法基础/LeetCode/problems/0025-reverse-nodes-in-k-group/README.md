# 25. K 个一组翻转链表

[中国站原题](https://leetcode.cn/problems/reverse-nodes-in-k-group/) · 链表 · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764028130/)已核对 62/62 个用例。运行时间 1 ms，击败 **45.07%**，内存 19.9 MB，击败 99.59%。 [查看同语言对比](../../官方判题.md)

每 k 个节点为一组翻转链表，末尾不足 k 个节点时保持原顺序。

## 确认整组存在后再反转

先从组前驱探测第 k 个节点。如果能找到，把组外后继保存在 after 中。以 after 为反转初值，逐个改写本组节点，最后把前驱接到新的组首。

## 为什么成立

开始反转前已经知道本组完整，长度不足时没有任何连接被修改。以 after 为初始前驱会使原组首自然成为新组尾，并直接指向下一组。

## Python 3

```python
class Solution:
    def reverseKGroup(self, head, k: int):
        if k == 1:
            return head
        before = dummy = ListNode(0, head)
        while True:
            end = before
            for _ in range(k):
                end = end.next
                if end is None:
                    return dummy.next
            after = end.next
            prev, cur = after, before.next
            while cur is not after:
                following = cur.next
                cur.next = prev
                prev, cur = cur, following
            tail = before.next
            before.next = end
            before = tail
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 先收齐节点，再逆序接回链表

先把一组的节点引用放入栈中。只有收满 k 个才逐一弹出，接到重排链表的尾端。

一组节点进出栈顺序相反，符合组内反转要求。未收满时不曾修改该组，直接连接原来的头节点即可。

时间为 O(n)，辅助空间为 O(k)。该方法需要 k 个临时引用。若要求常数辅助空间，使用主实现的原地断链与反转。

```python
class Solution:
    def reverseKGroup(self, head, k):
        if k == 1:
            return head
        tail = dummy = ListNode(0)
        while head:
            group = []
            node = head
            for _ in range(k):
                if not node:
                    tail.next = head
                    return dummy.next
                group.append(node)
                node = node.next
            while group:
                tail.next = group.pop()
                tail = tail.next
            tail.next = node
            head = node
        return dummy.next
```

## 边界与验证

反转时不能用不断变化的 end.next 充当终点，必须保存固定的 after。k 为 1 时整表无需改动。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 两两交换链表中的节点](../0024-swap-nodes-in-pairs/README.md) · [下一题 · 随机链表的复制](../0138-copy-list-with-random-pointer/README.md)
