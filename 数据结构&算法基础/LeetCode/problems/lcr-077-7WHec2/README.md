# LCR 077. 排序链表

[力扣中国站原题](https://leetcode.cn/problems/7WHec2/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

按值升序重排单链表，目标是对数轮数和常数额外空间。

## 从单节点归并到整条有序链

先统计链表长度。每轮切下两段长度至多为 width 的链表，归并后接入输出。整轮结束把 width 乘二，直到覆盖整条链。

## 为什么成立

初始长度为一的段天然有序。若每段已经有序，两两归并后得到长度至多翻倍的有序段。每轮对每个节点只做常数次访问，且没有递归栈。

## Python 3 实现

```python
class Solution:
    def sortList(self, head):
        def cut(start, size):
            if not start:
                return None
            for _ in range(size - 1):
                if not start.next:
                    return None
                start = start.next
            rest = start.next
            start.next = None
            return rest

        n, node = 0, head
        while node:
            n += 1
            node = node.next
        dummy = ListNode(0, head)
        width = 1
        while width < n:
            tail, cur = dummy, dummy.next
            while cur:
                a = cur
                b = cut(a, width)
                cur = cut(b, width)
                while a and b:
                    if a.val <= b.val:
                        tail.next, a = a, a.next
                    else:
                        tail.next, b = b, b.next
                    tail = tail.next
                tail.next = a or b
                while tail.next:
                    tail = tail.next
            width *= 2
        return dummy.next
```

时间为 O(n log n)，辅助空间为 O(1)。

## 边界与验证

切段时必须断开原连接。最后不足两段时也要接入剩余节点。相等时优先取左段可保持稳定性。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 双指针 · 分治 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
