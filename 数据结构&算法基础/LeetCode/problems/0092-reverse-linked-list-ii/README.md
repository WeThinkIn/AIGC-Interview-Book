# 92. 反转链表 II

[力扣中国站原题](https://leetcode.cn/problems/reverse-linked-list-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/reverse-linked-list-ii/submissions/764036111/)已核对 44/44 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 82.89%。 [查看同语言对比](../../官方判题.md)

把单链表中从 left 到 right 的闭区间原地反转。

## 反复把下一节点提到区间开头

找到 left 的前驱 before。原区间第一个节点在逐步反转时始终是已反转部分的尾部。每次取出它的下一节点，插到 before 后面。

## 为什么成立

已经反转 k 个节点时，取出下一个未处理节点并头插，就得到前 k+1 个节点的反序，区间外链路保持不变。总共只需要移动 right−left 次。

## Python 3 实现

```python
class Solution:
    def reverseBetween(self, head, left: int, right: int):
        if left == right:
            return head
        dummy = ListNode(0, head)
        before = dummy
        for _ in range(left - 1):
            before = before.next
        tail = before.next
        for _ in range(right - left):
            node = tail.next
            tail.next = node.next
            node.next = before.next
            before.next = node
        return dummy.next
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

用哨兵统一处理 left 等于 1 的情况。必须先保存移动节点，再修改原尾部的后继。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
