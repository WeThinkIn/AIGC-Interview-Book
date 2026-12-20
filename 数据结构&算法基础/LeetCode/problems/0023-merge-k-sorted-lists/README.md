# 23. 合并 K 个升序链表

[中国站原题](https://leetcode.cn/problems/merge-k-sorted-lists/) · 链表 · 困难 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764028292/)已核对 135/135 个用例。运行时间 10 ms，击败 **72.32%**，内存 22.7 MB，击败 25.57%。 [查看同语言对比](../../官方判题.md)

合并 k 条升序链表，共有 n 个节点。

## 小根堆只保存每条链的首个候选

把每条非空链表的表头、所属链编号和节点引用放入小根堆。取出堆顶节点后，如果其后还有节点，用后继直接替换堆顶，否则弹出。

## 为什么成立

每条链中未处理的最小值一定在表头。堆顶因此等于所有尚未处理元素中的最小值。每条链最多贡献一个堆元素，操作规模由 k 决定。

## Python 3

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

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 排序链表](../0148-sort-list/README.md) · [下一题 · LRU 缓存](../0146-lru-cache/README.md)
