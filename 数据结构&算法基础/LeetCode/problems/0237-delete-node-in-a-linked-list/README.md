# 237. 删除链表中的节点

[力扣中国站原题](https://leetcode.cn/problems/delete-node-in-a-linked-list/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/delete-node-in-a-linked-list/submissions/764145448/)已核对 41/41 个用例。运行时间 52 ms，击败 **62.28%**，内存 19.3 MB，击败 57.86%。 [查看同语言对比](../../官方判题.md)

只给出单链表中一个非尾节点的引用，要求删除对应元素且保持其他值的顺序。

## 覆盖当前值并跳过后继节点

把后继节点的值写入当前节点，再把当前节点的 next 指针改为后继的 next。

## 为什么成立

修改前缀无需知道前驱。改写后从表头看到的序列正好少了原目标值，原后继值及其后面的全部元素仍按原序出现。

## Python 3 实现

```python
class Solution:
    def deleteNode(self, node):
        node.val = node.next.val
        node.next = node.next.next
```

时间为 O(1)，辅助空间为 O(1)。

## 对照实现 · 一次保存后继引用并同时更新值和指针

先保留后继引用，再把后继的值和下一指针写入当前节点。

前驱仍然指向当前对象，但这个位置现在表示后继的值。原后继被跳过，链长减一，其余节点的相对次序不变。

时间为 O(1)，辅助空间为 O(1)。题目按值序列检验删除，不能保证删除的是给定对象本身。尾节点没有后继，不满足这个方法的前提。

```python
class Solution:
    def deleteNode(self, node):
        after = node.next
        node.val, node.next = after.val, after.next
```

## 边界与验证

该办法改变的是链表可见的值序列，被物理移除的是后继对象。目标为尾节点时不能使用。

本地通过 2 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
