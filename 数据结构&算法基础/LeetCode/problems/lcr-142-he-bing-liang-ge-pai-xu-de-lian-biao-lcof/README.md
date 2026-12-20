# LCR 142. 训练计划 IV

[力扣中国站原题](https://leetcode.cn/problems/he-bing-liang-ge-pai-xu-de-lian-biao-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把两个升序链表合成一个升序链表，复用原有节点。

## 用尾指针逐个接入较小的表头

哨兵节点统一处理第一次接入。比较两条剩余链表的头，把更小的节点接到结果尾部，再推进对应指针。任意一条耗尽后直接接上另一条。

## 为什么成立

两条链表各自有序，未处理值中的最小值必然位于其中一个表头。反复选取它，就能保证已输出部分始终是最终结果的有序前缀。

## Python 3 实现

```python
class Solution:
    def trainningPlan(self, list1, list2):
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

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
