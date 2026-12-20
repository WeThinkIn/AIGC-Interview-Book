# LCR 029. 循环有序列表的插入

[力扣中国站原题](https://leetcode.cn/problems/4ueAj6/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从环形有序单链表的任意节点出发，插入新值并保持环形有序。

## 区分升序边与最大值回到最小值的边

检查每条相邻边。普通升序边可接纳落在两值之间的数字。从大值回到小值的边则可接纳新的最大值或最小值。

## 为什么成立

环形升序序列至多有一条严格下降边。若新值位于原值域内，必有一条普通边夹住它，否则应插在下降边上。遍历一周都不满足时只能是原序列所有值相等，任意位置都可插入。

## Python 3 实现

```python
class Solution:
    def insert(self, head, insertVal):
        item = Node(insertVal)
        if head is None:
            item.next = item
            return item
        cur = head
        while True:
            nxt = cur.next
            if cur.val <= insertVal <= nxt.val:
                break
            if cur.val > nxt.val and (insertVal >= cur.val or insertVal <= nxt.val):
                break
            if nxt is head:
                break
            cur = nxt
        item.next = nxt
        cur.next = item
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空表需要建自环。原表非空时按题意返回最初给出的节点，不能擅自改为最小值节点。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
