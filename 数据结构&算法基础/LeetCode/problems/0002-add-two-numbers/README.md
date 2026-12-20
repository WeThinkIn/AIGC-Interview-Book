# 2. 两数相加

[中国站原题](https://leetcode.cn/problems/add-two-numbers/) · 链表 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/add-two-numbers/submissions/764031810/)已核对 1569/1569 个用例。运行时间 3 ms，击败 **69.55%**，内存 19.1 MB，击败 75.21%。 [查看同语言对比](../../官方判题.md)

两个非负整数按低位在前存成链表，返回相同表示下的和。

## 把进位带到下一对节点

从个位向高位同步读取。当前节点不存在就按零处理。将两位与上轮进位相加，用 divmod 拆成新进位和当前位。

## 为什么成立

处理 k 位后，已生成链表表示和的最低 k 位，剩下的溢出量恰为进位。每步做一次十进制分解即可保持这个关系。

## Python 3

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        dummy = tail = ListNode(0)
        carry = 0
        while l1 or l2 or carry:
            if l1:
                carry += l1.val
                l1 = l1.next
            if l2:
                carry += l2.val
                l2 = l2.next
            carry, digit = divmod(carry, 10)
            tail.next = ListNode(digit)
            tail = tail.next
        return dummy.next
```

时间为 O(max(m,n))，辅助空间为 O(1) 不含输出。

## 对照实现 · 先处理对齐数位，再处理剩余进位

两条链表都有当前数位时直接相加，任意一条用尽后切换到单链表进位循环。每步只比较是否达到十，无需做除法。

任意数位加上低位进位的和不超过十九，进位只能是零或一。每步取出的当前位与进位都和十进制竖式一致。

时间为 O(m+n)，辅助空间为 O(1) 不计结果。即使进位为零也继续新建输出节点。这样修改结果时不会影响较长的输入链表。

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        dummy = tail = ListNode(0)
        carry = 0
        while l1 and l2:
            value = l1.val + l2.val + carry
            carry = 1 if value > 9 else 0
            tail.next = ListNode(value - 10 * carry)
            tail = tail.next
            l1, l2 = l1.next, l2.next
        rest = l1 or l2
        while rest:
            value = rest.val + carry
            carry = 1 if value > 9 else 0
            tail.next = ListNode(value - 10 * carry)
            tail = tail.next
            rest = rest.next
        if carry:
            tail.next = ListNode(1)
        return dummy.next
```

## 边界与验证

两条链表都结束后仍可能有进位，例如 99 加 1。循环条件必须包含 carry。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 合并两个有序链表](../0021-merge-two-sorted-lists/README.md) · [下一题 · 删除链表的倒数第 N 个结点](../0019-remove-nth-node-from-end-of-list/README.md)
