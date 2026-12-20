# LCR 025. 两数相加 II

[力扣中国站原题](https://leetcode.cn/problems/lMSNwu/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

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

## 边界与验证

一个栈耗尽后按零补齐。最终的进位可能单独成为最高位，零加零也应生成一个节点。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 链表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
