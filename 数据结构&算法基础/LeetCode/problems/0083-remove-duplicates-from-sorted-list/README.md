# 83. 删除排序链表中的重复元素

[力扣中国站原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-list/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/remove-duplicates-from-sorted-list/submissions/764035630/)已核对 168/168 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 42.79%。 [查看同语言对比](../../官方判题.md)

在有序链表中去重，让每个出现过的值只留下一个节点。

## 保留每个相同值区间的第一个节点

选定当前节点作为该段代表，用另一个指针越过所有同值节点。把代表直接连接到下一段首节点，继续处理。

## 为什么成立

每次跳过的节点与当前代表值相同，且所有相同值均在这一段。代表节点按原顺序相连，正好给出所有不同数值。

## Python 3 实现

```python
class Solution:
    def deleteDuplicates(self, head):
        node = head
        while node:
            after = node.next
            while after and after.val == node.val:
                after = after.next
            node.next = after
            node = after
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

与第 82 题的要求不同，整段重复时此处仍需保留一个节点。空表直接返回空。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
