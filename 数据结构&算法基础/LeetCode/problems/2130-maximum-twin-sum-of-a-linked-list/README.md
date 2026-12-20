# 2130. 链表最大孪生和

[力扣中国站原题](https://leetcode.cn/problems/maximum-twin-sum-of-a-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

偶数长度链表的首尾节点依次配对，求所有配对中最大的节点值之和。

## 反转前半段并在配对时恢复链表

快指针一次走两步，慢指针每走一步就将经过的节点反转。到达中点后，从两侧向外同步求和，并将左半段节点逐个接回。

## 为什么成立

快指针走完时，逆序左半段和原序右半段恰好等长。两侧第 j 个节点的原下标之和恒为 n−1，因而恰好枚举全部配对。

## Python 3 实现

```python
class Solution:
    def pairSum(self, head):
        prev = None
        slow = fast = head
        while fast:
            fast = fast.next.next
            nxt = slow.next
            slow.next = prev
            prev = slow
            slow = nxt
        ans = 0
        rest = slow
        while prev:
            ans = max(ans, prev.val + slow.val)
            nxt = prev.next
            prev.next = rest
            rest = prev
            prev = nxt
            slow = slow.next
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

节点数为偶数，最短只有两个。接回节点前先保存反转链上的后继，返回时原链表结构不变。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
