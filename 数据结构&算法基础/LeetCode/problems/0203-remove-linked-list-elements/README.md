# 203. 移除链表元素

[力扣中国站原题](https://leetcode.cn/problems/remove-linked-list-elements/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/remove-linked-list-elements/submissions/764158776/)已核对 66/66 个用例。运行时间 0 ms，击败 **100.00%**，内存 22 MB，击败 73.50%。 [查看同语言对比](../../官方判题.md)

从单链表中移除所有等于指定值的节点，保留其余节点的原顺序。

## 哨兵统一处理头部删除

把哨兵放在表头前面，维护已保留部分的末尾。其下一个节点命中目标时直接跨过，否则将末尾移到该节点。

## 为什么成立

游标之前的节点始终已检查且无需删除。每轮恰好处理一个原节点，只有需要保留时才延长已确认的部分。

## Python 3 实现

```python
class Solution:
    def removeElements(self, head, val):
        dummy = ListNode(0, head)
        prev = dummy
        while prev.next:
            if prev.next.val == val:
                prev.next = prev.next.next
            else:
                prev = prev.next
        return dummy.next
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 先确定首个保留节点，再顺次串接

跳过开头的连续目标值，以第一个保留节点为结果起点。后续扫描只在遇到需要保留的节点时把它接到尾部。

尾指针前始终是原链表中已经遇到的全部非目标节点，且相对次序不变。最后断开尾指针的旧后继即可去掉尾部目标段。

时间为 O(n)，辅助空间为 O(1)。全被删除时直接返回空链表。所有保留节点均复用原对象。

```python
class Solution:
    def removeElements(self, head, val):
        while head and head.val == val:
            head = head.next
        if not head:
            return None
        tail = head
        p = head.next
        while p:
            if p.val != val:
                tail.next = p
                tail = p
            p = p.next
        tail.next = None
        return head
```

## 边界与验证

连续命中目标时前驱应保持不动。全部被删后哨兵会指向空节点。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
