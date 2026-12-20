# 430. 扁平化多级双向链表

[力扣中国站原题](https://leetcode.cn/problems/flatten-a-multilevel-doubly-linked-list/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/flatten-a-multilevel-doubly-linked-list/submissions/764049138/)已核对 26/26 个用例。运行时间 52 ms，击败 **50.68%**，内存 19.7 MB，击败 71.23%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 在遇到孩子时把整条同级链插入后继之前

遇到孩子后沿当前子链的同级后继找到尾部。把原后继接到这个尾部，再将孩子放到当前节点正后方，随后继续沿 next 走。

此时子链尚未展开，每条原有同级链只会为寻尾扫描一次。后续遇到更深的孩子会在保留的后继之前继续插入，正好生成深度优先顺序。

时间为 O(n)，辅助空间为 O(1)。插入两端都要修复反向链接。原后继可能为空，每次使用孩子后都把 child 清空。

```python
class Solution:
    def flatten(self, head):
        p = head
        while p:
            if p.child:
                child = p.child
                end = child
                while end.next:
                    end = end.next
                end.next = p.next
                if p.next:
                    p.next.prev = end
                p.next = child
                child.prev = p
                p.child = None
            p = p.next
        return head
```

## 边界与验证

重新连接时同时修复 prev 和 next，展开过的 child 需清空。空表直接返回。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 链表 · 双向链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
