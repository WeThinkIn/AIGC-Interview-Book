# 141. 环形链表

[中国站原题](https://leetcode.cn/problems/linked-list-cycle/) · 链表 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/linked-list-cycle/submissions/764027885/)已核对 29/29 个用例。运行时间 54 ms，击败 **86.83%**，内存 22.2 MB，击败 62.76%。 [查看同语言对比](../../官方判题.md)

判断沿 next 不断前进是否会再次来到同一个节点。

## 在环中比较两指针的相对位移

快指针每次走两步，慢指针每次走一步。如果快指针先到空，链表无环。两者移动后在同一节点相遇则有环。

## 为什么成立

慢指针进入环后，快指针每轮相对前进一格。对环长取模后一定能覆盖两者距离，至多再走一圈就会相遇。

## Python 3

```python
class Solution:
    def hasCycle(self, head) -> bool:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if slow is fast:
                return True
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

起步时两个指针都在头节点，应先移动再判断相遇。长度为一且自环的链表也能识别。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 回文链表](../0234-palindrome-linked-list/README.md) · [下一题 · 环形链表 II](../0142-linked-list-cycle-ii/README.md)
