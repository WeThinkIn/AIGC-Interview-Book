# 234. 回文链表

[中国站原题](https://leetcode.cn/problems/palindrome-linked-list/) · 链表 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/palindrome-linked-list/submissions/764027848/)已核对 93/93 个用例。运行时间 33 ms，击败 **71.78%**，内存 52.8 MB，击败 10.10%。 [查看同语言对比](../../官方判题.md)

判断单链表中的值从两端读是否相同，检查结束后保留原链表结构。

## 反转后半段比较，结束后恢复

用快慢指针找到前半段末尾。把后半段翻转后，从头部和反转后的尾部同步比较，只比较后半段长度。最后再次翻转并接回原位置。

## 为什么成立

反转后的后半段顺序恰好是原链表从尾到中点的顺序。奇数长度时中间节点无需比较，偶数长度时正好覆盖所有配对。

## Python 3

```python
class Solution:
    def isPalindrome(self, head):
        if not head or not head.next:
            return True

        def reverse(node):
            prev = None
            while node:
                after = node.next
                node.next = prev
                prev, node = node, after
            return prev

        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        tail = reverse(slow.next)
        a, b = head, tail
        while b and a.val == b.val:
            a, b = a.next, b.next
        slow.next = reverse(tail)
        return b is None
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

即使第一对就不相等，也必须先恢复链表再返回。只断言布尔结果无法发现链表被截断。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 反转链表](../0206-reverse-linked-list/README.md) · [下一题 · 环形链表](../0141-linked-list-cycle/README.md)
