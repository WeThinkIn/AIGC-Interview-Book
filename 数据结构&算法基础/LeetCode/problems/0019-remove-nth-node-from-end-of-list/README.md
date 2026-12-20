# 19. 删除链表的倒数第 N 个结点

[中国站原题](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/) · 链表 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764028047/)已核对 208/208 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 46.55%。 [查看同语言对比](../../官方判题.md)

删除长度为 L 的链表中倒数第 n 个节点，返回可能改变的头节点。

## 让快指针先走 n 步

在表头前添加哨兵。快指针先从哨兵走 n 步，两指针再同步前进，直到快指针位于末尾。慢指针此时指向待删节点的前驱。

## 为什么成立

快慢指针之间始终相差 n 条边。快指针在下标 L 的尾节点时，慢指针在 L−n，后继就是从后数第 n 个节点。

## Python 3

```python
class Solution:
    def removeNthFromEnd(self, head, n: int):
        dummy = ListNode(0, head)
        fast = slow = dummy
        for _ in range(n):
            fast = fast.next
        while fast.next:
            fast, slow = fast.next, slow.next
        slow.next = slow.next.next
        return dummy.next
```

时间为 O(L)，辅助空间为 O(1)。

## 边界与验证

删除头节点时前驱是哨兵。返回 dummy.next 可以把单节点和删除头节点归入相同逻辑。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 两数相加](../0002-add-two-numbers/README.md) · [下一题 · 两两交换链表中的节点](../0024-swap-nodes-in-pairs/README.md)
