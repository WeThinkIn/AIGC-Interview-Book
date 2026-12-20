# LCR 022. 环形链表 II

[力扣中国站原题](https://leetcode.cn/problems/c32eOV/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出链表第一次进入环的位置，无环时返回空。

## 相遇后从头再走一次定位入口

先让快慢指针相遇。随后一个指针从头重新出发，另一个留在相遇点，两者都以每轮一步前进。

## 为什么成立

相遇时慢指针已走 t 步，快指针走了 2t 步，所以 t 是环长的整数倍。若头到入口距离为 a，从相遇点再走 a 步，环上位置恰好回到入口。此时从头出发的指针也第一次到达入口。

## Python 3 实现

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

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
