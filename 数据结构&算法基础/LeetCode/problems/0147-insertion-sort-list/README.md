# 147. 对链表进行插入排序

[力扣中国站原题](https://leetcode.cn/problems/insertion-sort-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/insertion-sort-list/submissions/764038308/)已核对 19/19 个用例。运行时间 34 ms，击败 **83.76%**，内存 21.1 MB，击败 15.90%。 [查看同语言对比](../../官方判题.md)

用插入排序重排链表，返回排序后的头节点。

## 在有序前缀中稳定插入节点

用尾指针界定有序前缀。下一个值足够大就直接扩展前缀，否则从哨兵开始找到首个较大值，把待处理节点摘下后插到它前面。

## 为什么成立

原前缀有序，插入点左侧都不大于新值，右侧都大于新值。每次操作都让有序前缀多一个节点，且相同值维持原有次序。

## Python 3 实现

```python
class Solution:
    def insertionSortList(self, head):
        if not head:
            return None
        dummy = ListNode(0, head)
        tail = head
        while tail.next:
            node = tail.next
            if tail.val <= node.val:
                tail = node
                continue
            prev = dummy
            while prev.next.val <= node.val:
                prev = prev.next
            tail.next = node.next
            node.next = prev.next
            prev.next = node
        return dummy.next
```

时间为 O(n²)，已有序时为 O(n)，辅助空间为 O(1)。

## 边界与验证

发生向前插入时，有序前缀的最后一个节点没有变化，此时不能再推进尾指针。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
