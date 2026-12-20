# 445. 两数相加 II

[力扣中国站原题](https://leetcode.cn/problems/add-two-numbers-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/add-two-numbers-ii/submissions/764160336/)已核对 1563/1563 个用例。运行时间 3 ms，击败 **82.74%**，内存 19.2 MB，击败 41.26%。 [查看同语言对比](../../官方判题.md)

两条链表按从高到低的顺序存储十进制数字，求它们的和并保留原链表。

## 用数位栈完成正序链表加法

先把数位分别推入两个栈。每轮从两个栈顶取最低剩余位，加上进位，把当前结果接到输出头部。

## 为什么成立

从最低位向最高位计算时，进位正好是上一轮产生的商。头插法将后计算的高位放在前面，最终顺序符合要求。

## Python 3 实现

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        a = []
        b = []
        while l1:
            a.append(l1.val)
            l1 = l1.next
        while l2:
            b.append(l2.val)
            l2 = l2.next
        carry = 0
        head = None
        while a or b or carry:
            if a:
                carry += a.pop()
            if b:
                carry += b.pop()
            carry, x = divmod(carry, 10)
            head = ListNode(x, head)
        return head
```

时间为 O(m+n)，辅助空间为 O(m+n)。

## 对照实现 · 正向相加，记录最近一个非九数位

先按长度对齐两条链表，从高位向低位写结果。记住最近一个不是九的结果节点。遇到进位就把它加一，并将其后连续的九清零。

向左传递的一次进位只会穿过末尾的连续九。触发进位时本位减十后至多为八，可以立即成为新的非九节点。每一段九至多重写一次。

时间为 O(m+n)，辅助空间为 O(1)，不计结果链表。头部放一个零节点吸收最高位的进位。原输入链表保持不变，两个数都是零时仍保留一位零。

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        n = m = 0
        p, q = l1, l2
        while p:
            n += 1
            p = p.next
        while q:
            m += 1
            q = q.next
        if n < m:
            n, m, l1, l2 = m, n, l2, l1
        dummy = ListNode(0)
        safe = tail = dummy
        while l1:
            x = l1.val
            l1 = l1.next
            if n > m:
                n -= 1
            else:
                x += l2.val
                l2 = l2.next
            if x >= 10:
                x -= 10
                safe.val += 1
                p = safe.next
                while p:
                    p.val = 0
                    p = p.next
            tail.next = ListNode(x)
            tail = tail.next
            if x != 9:
                safe = tail
        return dummy if dummy.val else dummy.next
```

## 边界与验证

一个栈耗尽后按零补齐。最终的进位可能单独成为最高位，零加零也应生成一个节点。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 链表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
