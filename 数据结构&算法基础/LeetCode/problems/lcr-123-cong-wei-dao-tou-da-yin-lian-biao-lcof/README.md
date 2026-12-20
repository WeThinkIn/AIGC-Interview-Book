# LCR 123. 图书整理 I

[力扣中国站原题](https://leetcode.cn/problems/cong-wei-dao-tou-da-yin-lian-biao-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从链表尾部到头部的顺序返回所有节点值。

## 顺序收集节点值，再原地反转结果数组

沿 next 访问每个节点，将值附加到最终结果数组。扫描完成后直接反转这个数组。

## 为什么成立

原来的第 i 个值反转后位于距末尾 i 个位置处，正好是从尾部读取的顺序。

## Python 3 实现

```python
class Solution:
    def reverseBookList(self, head):
        values = []
        while head:
            values.append(head.val)
            head = head.next
        values.reverse()
        return values
```

时间为 O(n)，辅助空间为 O(1) 不含结果。

## 边界与验证

只修改结果数组，原链表的指针保持不变。空链表对应空数组。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 递归 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
