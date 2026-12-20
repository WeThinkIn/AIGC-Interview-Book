# LCR 027. 回文链表

[力扣中国站原题](https://leetcode.cn/problems/aMhZSa/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断单链表中的值从两端读是否相同，检查结束后保留原链表结构。

## 反转后半段比较，结束后恢复

用快慢指针找到前半段末尾。把后半段翻转后，从头部和反转后的尾部同步比较，只比较后半段长度。最后再次翻转并接回原位置。

## 为什么成立

反转后的后半段顺序恰好是原链表从尾到中点的顺序。奇数长度时中间节点无需比较，偶数长度时正好覆盖所有配对。

## Python 3 实现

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

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 递归 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
