# 147. 对链表进行插入排序

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/147/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把节点指针插入有序数组，最后重连

对每个节点使用右侧二分寻找稳定插入位置，保留相同值的相对次序。数组插入仍需移动元素，但由底层连续内存操作完成。最后按序恢复 next，尾节点显式断开。最坏时间 O(n²)，额外空间 O(n)。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from bisect import bisect_right


class Solution:
    def insertionSortList(self, head):
        if not head:
            return None
        keys = []
        nodes = []
        while head:
            place = bisect_right(keys, head.val)
            keys.insert(place, head.val)
            nodes.insert(place, head)
            head = head.next
        for i in range(1, len(nodes)):
            nodes[i - 1].next = nodes[i]
        nodes[-1].next = None
        return nodes[0]
```
