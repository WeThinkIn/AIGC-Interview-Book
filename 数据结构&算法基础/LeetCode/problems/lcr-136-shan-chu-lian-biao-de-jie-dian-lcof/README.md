# LCR 136. 删除链表的节点

[力扣中国站原题](https://leetcode.cn/problems/shan-chu-lian-biao-de-jie-dian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从值互不相同的单链表中删除给定值所在的节点。

## 在目标节点的前驱处改写后继

目标为头节点时直接返回第二个节点。其余情况从头开始查找下一节点的值，找到后让当前节点跨过目标。

## 为什么成立

被删除节点只有来自前驱的一条链表入边，绕过它就能从头节点到达原来的其余所有节点，且顺序保持不变。

## Python 3 实现

```python
class Solution:
    def deleteNode(self, head, val):
        if not head or head.val == val:
            return head.next if head else None
        p = head
        while p.next and p.next.val != val:
            p = p.next
        if p.next:
            p.next = p.next.next
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

先判断下一节点是否存在。删除尾节点后前驱的后继应为空。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
