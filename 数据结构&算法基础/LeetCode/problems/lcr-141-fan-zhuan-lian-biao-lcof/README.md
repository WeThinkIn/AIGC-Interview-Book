# LCR 141. 训练计划 III

[力扣中国站原题](https://leetcode.cn/problems/fan-zhuan-lian-biao-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

将无环单链表按相反方向连接，返回新的头节点。节点值允许重复，原节点应当保留。

## 保存后继，再翻转指针

视链表为两段。previous 指向已经翻转的前缀，current 指向尚未处理的后缀。先把 current.next 存到 following，再把当前节点接到已反转段的头部。

从 A → B → C 开始。第一次修改后，前缀是 A → None，未处理段从 B 开始。第二次修改得到 B → A → None，仍然能通过 following 找到 C。

## 为什么成立

每轮恰好从原序后缀移出一个节点，并把它放到反序前缀最前面。两段始终互斥、合起来仍是原来的全部节点。后缀为空时，previous 指向完整反序链表。最初就是空表时直接返回 None。

## Python 3 实现

```python
class Solution:
    def trainningPlan(self, head):
        previous = None
        current = head
        while current is not None:
            following = current.next
            current.next = previous
            previous = current
            current = following
        return previous
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

若不先保存后继，第一次修改就可能丢失剩余链表。测试逐节点比较对象身份，检查尾部为 None，再反转一次验证原顺序。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
