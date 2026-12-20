# 328. 奇偶链表

[力扣中国站原题](https://leetcode.cn/problems/odd-even-linked-list/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/odd-even-linked-list/submissions/764044749/)已核对 70/70 个用例。运行时间 1 ms，击败 **28.46%**，内存 20.8 MB，击败 84.93%。 [查看同语言对比](../../官方判题.md)

把奇数位置的节点移到偶数位置节点之前，两组内部保持原顺序。

## 原地拆出奇偶位置两条链

从首节点和次节点开始，交替把后继连接到下一个同组节点。最后将奇数组的尾部接到最初的偶数组头部。

## 为什么成立

每一轮都按原链顺序为奇组和偶组各追加下一个可用节点，节点之间的相对次序不变。拼接后每个节点恰好出现一次。

## Python 3 实现

```python
class Solution:
    def oddEvenList(self, head):
        if not head:
            return None
        odd = head
        even = first_even = head.next
        while even and even.next:
            odd.next = even.next
            odd = odd.next
            even.next = odd.next
            even = even.next
        odd.next = first_even
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 缓存下一奇数节点并重接两条链

记住偶数链的第一个节点。每轮暂存下一奇数节点，先把它接到奇数链尾，再用它原有的后继更新偶数链尾。

每轮恰好按原顺序接入下一个奇数位置和随后的偶数位置。两条链处理完毕后再连接，就不会丢失中间的节点。

时间为 O(n)，辅助空间为 O(1)。空链或单节点可直接返回。长度为奇数时，最后一次更新会令偶数链尾的后继为空。

```python
class Solution:
    def oddEvenList(self, head):
        if not head or not head.next:
            return head
        odd = head
        first = even = head.next
        while even:
            nxt = even.next
            if not nxt:
                break
            odd.next = nxt
            odd = nxt
            even.next = nxt.next
            even = even.next
        odd.next = first
        return head
```

## 边界与验证

按位置分组，首节点属于奇数组。必须保留偶数组最初的表头。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
