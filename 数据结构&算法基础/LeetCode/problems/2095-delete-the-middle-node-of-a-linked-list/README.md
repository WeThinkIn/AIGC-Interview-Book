# 2095. 删除链表的中间节点

[力扣中国站原题](https://leetcode.cn/problems/delete-the-middle-node-of-a-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

删除单链表下标为长度整除二的节点并返回原来的头节点或空链表。

## 让慢指针停在中间节点前一位

让快指针从第三个节点起步，慢指针从头节点出发。快指针每次走两步，慢指针走一步，结束时跳过慢指针的后继。

## 为什么成立

快指针提前两步，循环执行次数为长度整除二再减一，慢指针正好落在目标的前驱。修改一个链接即可保留其他节点及相对顺序。

## Python 3 实现

```python
class Solution:
    def deleteMiddle(self, head):
        if not head.next:
            return None
        prev = head
        fast = head.next.next
        while fast and fast.next:
            prev = prev.next
            fast = fast.next.next
        prev.next = prev.next.next
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单节点删除后为空。偶数长度时删除中间靠右的那一个。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
