# 876. 链表的中间结点

[力扣中国站原题](https://leetcode.cn/problems/middle-of-the-linked-list/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

返回链表中间节点，长度为偶数时取中间两个节点的后者。

## 快慢指针一遍确定后中点

两个指针都从表头开始，快指针一次前进两格，慢指针前进一格。快指针不能再走两步时返回慢指针。

## 为什么成立

迭代 t 次后慢指针位于下标 t，快指针前进了 2t 步。循环执行向下取整的 n/2 次，恰好落到要求的中间位置。

## Python 3 实现

```python
class Solution:
    def middleNode(self, head):
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
        return slow
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

末尾可能没有下一个节点，访问两步后继前先检查快指针及其后继。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
