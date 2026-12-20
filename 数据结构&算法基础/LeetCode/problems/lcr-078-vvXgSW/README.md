# LCR 078. 合并 K 个升序链表

[力扣中国站原题](https://leetcode.cn/problems/vvXgSW/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

合并 k 条升序链表，共有 n 个节点。

## 小根堆只保存每条链的首个候选

把每条非空链表的表头、所属链编号和节点引用放入小根堆。取出堆顶节点后，如果其后还有节点，用后继直接替换堆顶，否则弹出。

## 为什么成立

每条链中未处理的最小值一定在表头。堆顶因此等于所有尚未处理元素中的最小值。每条链最多贡献一个堆元素，操作规模由 k 决定。

## Python 3 实现

```python
from heapq import heapify, heappop, heapreplace


class Solution:
    def mergeKLists(self, lists):
        heap = [(head.val, i, head) for i, head in enumerate(lists) if head]
        heapify(heap)
        dummy = tail = ListNode(0)
        while heap:
            _, i, node = heap[0]
            if node.next:
                heapreplace(heap, (node.next.val, i, node.next))
            else:
                heappop(heap)
            tail.next = node
            tail = node
        return dummy.next
```

时间为 O(k + n log(k+1))，辅助空间为 O(k)。

## 边界与验证

值相同时元组需要可比较的第二关键字。使用链编号可以避免 Python 直接比较两个 ListNode 对象。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 分治 · 堆（优先队列） · 归并排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
