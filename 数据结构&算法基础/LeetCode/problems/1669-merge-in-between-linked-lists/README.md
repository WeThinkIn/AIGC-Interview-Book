# 1669. 合并两个链表

[力扣中国站原题](https://leetcode.cn/problems/merge-in-between-linked-lists/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

把第一条链表下标从 a 到 b 的节点替换为第二条链表。

## 定位删除段两端并重接原链表

先定位 a 的前驱，再从前驱继续走到 b 的后继。将前驱连接到第二条链的头部，将第二条链的末尾连接回后继。

## 为什么成立

新链从原头沿保留前缀走到第二条链，再进入保留后缀。被删段不再可达，其他节点的相对次序保持不变。

## Python 3 实现

```python
class Solution:
    def mergeInBetween(self, list1, a, b, list2):
        before = list1
        for _ in range(1, a):
            before = before.next
        after = before
        for _ in range(b - a + 2):
            after = after.next
        before.next = list2
        tail = list2
        while tail.next:
            tail = tail.next
        tail.next = after
        return list1
```

时间为 O(b+m)，m 为第二条链长度，辅助空间为 O(1)。

## 边界与验证

区间两端都删除，从 a−1 到 b+1 要走 b−a+2 步。题设保证前驱存在且第二条链非空。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
