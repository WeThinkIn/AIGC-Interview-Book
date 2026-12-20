# 21. 合并两个有序链表

[中国站原题](https://leetcode.cn/problems/merge-two-sorted-lists/) · 链表 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764027971/)已核对 208/208 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 85.48%。 [查看同语言对比](../../官方判题.md)

把两个升序链表合成一个升序链表，复用原有节点。

## 用尾指针逐个接入较小的表头

哨兵节点统一处理第一次接入。比较两条剩余链表的头，把更小的节点接到结果尾部，再推进对应指针。任意一条耗尽后直接接上另一条。

## 为什么成立

两条链表各自有序，未处理值中的最小值必然位于其中一个表头。反复选取它，就能保证已输出部分始终是最终结果的有序前缀。

## Python 3

```python
class Solution:
    def mergeTwoLists(self, list1, list2):
        tail = dummy = ListNode(0)
        while list1 and list2:
            if list1.val <= list2.val:
                tail.next, list1 = list1, list1.next
            else:
                tail.next, list2 = list2, list2.next
            tail = tail.next
        tail.next = list1 or list2
        return dummy.next
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

要先保留被选节点原来的后继，再改变连接。相等时先取第一条链表，可以固定同值节点的相对次序。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 环形链表 II](../0142-linked-list-cycle-ii/README.md) · [下一题 · 两数相加](../0002-add-two-numbers/README.md)
