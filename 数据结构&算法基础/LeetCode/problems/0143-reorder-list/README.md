# 143. 重排链表

[力扣中国站原题](https://leetcode.cn/problems/reorder-list/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/reorder-list/submissions/764038135/)已核对 12/12 个用例。运行时间 3 ms，击败 **52.44%**，内存 27.7 MB，击败 7.65%。 [查看同语言对比](../../官方判题.md)

把链表首尾节点交替连接，保持每个节点的值不变。

## 断开中点、反转后半段再交错合并

使用快慢指针找到前半段的最后一个节点，断链后把后半段原地反转。依次取出两段的首节点并交替连接。

## 为什么成立

第一段从左向右列出首部节点，反转后的第二段按从右向左给出尾部节点。交替合并正好产生目标排列。

## Python 3 实现

```python
class Solution:
    def reorderList(self, head):
        if not head or not head.next:
            return
        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        node = slow.next
        slow.next = None
        tail = None
        while node:
            node.next, tail, node = tail, node, node.next
        node = head
        while tail:
            node.next, tail.next, node, tail = tail, node.next, node.next, tail.next
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 记录原节点后从两端交替重连

先把每个节点的引用按原顺序存入数组，再用两个下标交替取首端和尾端，直接改写后继。

每次取出的节点恰好是未处理部分最左或最右的节点，下标收拢后只剩最后一个节点。全部连接都指向原节点，满足身份要求。

时间为 O(n)，辅助空间为 O(n)。两端相遇时断开最后一个节点的旧后继，避免形成环。与反转后半链表相比，多保存了 n 个引用。

```python
class Solution:
    def reorderList(self, head):
        items = []
        while head:
            items.append(head)
            head = head.next
        if not items:
            return
        i, j = 0, len(items) - 1
        while i < j:
            items[i].next = items[j]
            i += 1
            if i == j:
                break
            items[j].next = items[i]
            j -= 1
        items[i].next = None
```

## 边界与验证

奇数长度时中点应留在前半段。先断开两段之间的连接，否则末尾可能成环。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 递归 · 链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
