# 2487. 从链表中移除节点

[力扣中国站原题](https://leetcode.cn/problems/remove-nodes-from-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

删除链表中右侧还存在严格更大值的节点，返回剩余节点构成的链表。

## 反转链表后只接回后缀最大值节点

先原地反转链表，从原来的末端向前扫描。保留链头始终是右侧最大值，当前节点不小于它时将其插入结果头部，否则跳过。

## 为什么成立

倒序扫描时右侧所有节点都已处理，保留的头节点恰好给出右侧最大值。只有严格更小的节点应删除，新节点插到头部又让所有保留节点恢复原来的先后次序。

## Python 3 实现

```python
class Solution:
    def removeNodes(self, head):
        prev = None
        while head:
            node = head
            head = head.next
            node.next = prev
            prev = node
        result = None
        while prev:
            node = prev
            prev = prev.next
            if result is None or node.val >= result.val:
                node.next = result
                result = node
        return result
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等的值必须保留。算法复用原节点且不使用递归，适合很长的链表。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 递归 · 链表 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
