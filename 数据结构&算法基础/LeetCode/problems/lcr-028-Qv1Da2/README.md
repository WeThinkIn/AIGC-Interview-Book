# LCR 028. 扁平化多级双向链表

[力扣中国站原题](https://leetcode.cn/problems/Qv1Da2/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把含有子链的多级双向链表展开为单层链表，按子链优先的顺序排列。

## 用栈保存各层暂时跳过的后继

遇到子链先保存原后继，再将该节点连接到子链头。走到当前层末尾时从栈中取出最近一次保存的后继，继续连接。

## 为什么成立

栈顶总是当前最内层尚未访问的兄弟链，弹出顺序与深度优先遍历的返回顺序一致。每个节点只处理一次，h 是嵌套深度。

## Python 3 实现

```python
class Solution:
    def flatten(self, head):
        node = head
        pending = []
        while node:
            if node.child:
                if node.next:
                    pending.append(node.next)
                node.next = node.child
                node.child.prev = node
                node.child = None
            elif not node.next and pending:
                node.next = pending.pop()
                node.next.prev = node
            node = node.next
        return head
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

重新连接时同时修复 prev 和 next，展开过的 child 需清空。空表直接返回。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 链表 · 双向链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
