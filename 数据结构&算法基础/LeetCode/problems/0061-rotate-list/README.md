# 61. 旋转链表

[力扣中国站原题](https://leetcode.cn/problems/rotate-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/rotate-list/submissions/764034987/)已核对 232/232 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 22.16%。 [查看同语言对比](../../官方判题.md)

将单链表整体向右轮转 k 个位置并返回新表头。

## 在倒数第 k 个节点之前断开链表

遍历求出长度和尾节点，先把 k 对长度取余。非零时走到新尾部，保存它的后继作为新表头，断开该边，再把旧尾部连接到旧表头。

## 为什么成立

向右轮转 k 次相当于把最后 k 个节点整体搬到最前。两段的内部次序都保持不变，只需要改变分界处与原尾部的连接。

## Python 3 实现

```python
class Solution:
    def rotateRight(self, head, k: int):
        if head is None or head.next is None or not k:
            return head
        n, tail = 1, head
        while tail.next:
            n += 1
            tail = tail.next
        k %= n
        if not k:
            return head
        cut = head
        for _ in range(n - k - 1):
            cut = cut.next
        first = cut.next
        cut.next = None
        tail.next = head
        return first
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空链表不能取模，k 为长度的倍数时直接返回。遗漏断开步骤会让结果成环。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
