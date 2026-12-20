# 1171. 从链表中删去总和值为零的连续节点

[力扣中国站原题](https://leetcode.cn/problems/remove-zero-sum-consecutive-nodes-from-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

反复删除链表中和为零的非空连续段，返回不能继续删除时的任一结果。

## 用相同前缀和的最后位置跳过零和段

先记录每个前缀和最后出现的节点。第二次只访问保留的节点，把其后继改为该前缀和最后节点的后继。

## 为什么成立

前缀和相同的两个位置之间总和为零，可以整段移除。删除不改变后方节点的累计和，每次都跳到最后一次相同前缀之后，保留链不会再有重复前缀和。

## Python 3 实现

```python
class Solution:
    def removeZeroSumSublists(self, head):
        dummy = ListNode(0)
        dummy.next = head
        last = {}
        p = dummy
        total = 0
        while p:
            total += p.val
            last[total] = p
            p = p.next
        p = dummy
        total = 0
        while p:
            total += p.val
            p.next = last[total].next
            p = p.next
        return dummy.next
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

哨兵提供零前缀，能删除从头节点开始的整段。结果可能为空。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
