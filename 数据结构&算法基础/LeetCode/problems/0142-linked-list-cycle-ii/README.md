# 142. 环形链表 II

[中国站原题](https://leetcode.cn/problems/linked-list-cycle-ii/) · 链表 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764027918/)已核对 18/18 个用例。运行时间 57 ms，击败 **67.41%**，内存 22 MB，击败 66.62%。 [查看同语言对比](../../官方判题.md)

找出链表第一次进入环的位置，无环时返回空。

## 相遇后从头再走一次定位入口

先让快慢指针相遇。随后一个指针从头重新出发，另一个留在相遇点，两者都以每轮一步前进。

## 为什么成立

相遇时慢指针已走 t 步，快指针走了 2t 步，所以 t 是环长的整数倍。若头到入口距离为 a，从相遇点再走 a 步，环上位置恰好回到入口。此时从头出发的指针也第一次到达入口。

## Python 3

```python
class Solution:
    def detectCycle(self, head):
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if fast is slow:
                entry = head
                while entry is not slow:
                    entry = entry.next
                    slow = slow.next
                return entry
        return None
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第一次相遇处可能位于环的中间。若无环，不能继续执行换头定位。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 环形链表](../0141-linked-list-cycle/README.md) · [下一题 · 合并两个有序链表](../0021-merge-two-sorted-lists/README.md)
