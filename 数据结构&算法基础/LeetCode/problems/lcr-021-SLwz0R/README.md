# LCR 021. 删除链表的倒数第 N 个结点

[力扣中国站原题](https://leetcode.cn/problems/SLwz0R/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

删除长度为 L 的链表中倒数第 n 个节点，返回可能改变的头节点。

## 让快指针先走 n 步

在表头前添加哨兵。快指针先从哨兵走 n 步，两指针再同步前进，直到快指针位于末尾。慢指针此时指向待删节点的前驱。

## 为什么成立

快慢指针之间始终相差 n 条边。快指针在下标 L 的尾节点时，慢指针在 L−n，后继就是从后数第 n 个节点。

## Python 3 实现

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

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
