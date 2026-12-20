# 1721. 交换链表中的节点

[力扣中国站原题](https://leetcode.cn/problems/swapping-nodes-in-a-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

交换链表中正数和倒数第 k 个节点的值。

## 用固定间距定位倒数节点

先定位正数第 k 个节点。从该点和头节点同时前进，前者到达尾部时，后者就是倒数第 k 个节点。

## 为什么成立

两指针始终相差 k−1 个链接，后者到尾部含自身恰好有 k 个节点。只交换值即可保留链表结构。

## Python 3 实现

```python
class Solution:
    def swapNodes(self, head, k):
        left = head
        for _ in range(k - 1):
            left = left.next
        lead = left
        right = head
        while lead.next:
            lead = lead.next
            right = right.next
        left.val, right.val = right.val, left.val
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

当两者指向同一个节点时，赋值不影响结果。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
