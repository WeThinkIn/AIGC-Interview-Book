# LCR 026. 重排链表

[力扣中国站原题](https://leetcode.cn/problems/LGjMqU/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把链表首尾节点交替连接，保持每个节点的值不变。

## 断开中点、反转后半段再交错合并

使用快慢指针找到前半段的最后一个节点，断链后把后半段原地反转。依次取出两段的首节点并交替连接。

## 为什么成立

第一段从左向右列出首部节点，反转后的第二段按从右向左给出尾部节点。交替合并正好产生目标排列。

## Python 3 实现

```python
class Solution:
    def reorderList(self, head):
        if not head or not head.next:
            return
        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        node = slow.next
        slow.next = None
        tail = None
        while node:
            node.next, tail, node = tail, node, node.next
        node = head
        while tail:
            node.next, tail.next, node, tail = tail, node.next, node.next, tail.next
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

奇数长度时中点应留在前半段。先断开两段之间的连接，否则末尾可能成环。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 递归 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
