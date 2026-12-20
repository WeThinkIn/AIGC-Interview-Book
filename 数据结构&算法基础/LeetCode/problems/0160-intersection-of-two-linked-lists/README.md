# 160. 相交链表

[中国站原题](https://leetcode.cn/problems/intersection-of-two-linked-lists/) · 链表 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764027811/)已核对 41/41 个用例。运行时间 122 ms，击败 **69.86%**，内存 37.7 MB，击败 9.88%。 [查看同语言对比](../../官方判题.md)

两条无环单链表可能共享一段尾部，找第一个共享节点，若没有则返回空。

## 换头遍历抵消两段长度差

从两条链表的头各出发一个指针，走到空指针时切换到另一条链表的头。每轮两者各走一步，并按节点身份判断是否相遇。

## 为什么成立

若两条独有前缀长度为 a、b，共享尾长为 c，则换头后到达共同入口前都经过 a+b+c 个实际节点和一次换头。若完全不相交，两者最终同时为空。

## Python 3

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

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 搜索二维矩阵 II](../0240-search-a-2d-matrix-ii/README.md) · [下一题 · 反转链表](../0206-reverse-linked-list/README.md)
