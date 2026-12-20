# LCR 171. 训练计划 V

[力扣中国站原题](https://leetcode.cn/problems/liang-ge-lian-biao-de-di-yi-ge-gong-gong-jie-dian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

两条无环单链表可能共享一段尾部，找第一个共享节点，若没有则返回空。

## 换头遍历抵消两段长度差

从两条链表的头各出发一个指针，走到空指针时切换到另一条链表的头。每轮两者各走一步，并按节点身份判断是否相遇。

## 为什么成立

若两条独有前缀长度为 a、b，共享尾长为 c，则换头后到达共同入口前都经过 a+b+c 个实际节点和一次换头。若完全不相交，两者最终同时为空。

## Python 3 实现

```python
class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        while a is not b:
            a = a.next if a else headB
            b = b.next if b else headA
        return a
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

节点值相同不代表两条链表相交。不要用 val 相等代替指针相等。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
