# 206. 反转链表

[力扣中国站原题](https://leetcode.cn/problems/reverse-linked-list/) · 简单 · 链表 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/reverse-linked-list/submissions/764026370/)已核对 28/28 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.4 MB，击败 14.39%。 [查看同语言对比](../../官方判题.md)

将无环单链表按相反方向连接，返回新的头节点。节点值允许重复，原节点应当保留。

## 保存后继，再翻转指针

视链表为两段。`previous` 指向已经翻转的前缀，`current` 指向尚未处理的后缀。先把 `current.next` 存到 `following`，再把当前节点接到已反转段的头部。

从 `A → B → C` 开始。第一次修改后，前缀是 `A → None`，未处理段从 `B` 开始。第二次修改得到 `B → A → None`，仍然能通过 `following` 找到 `C`。

## 为什么成立

每轮恰好从原序后缀移出一个节点，并把它放到反序前缀最前面。两段始终互斥、合起来仍是原来的全部节点。后缀为空时，`previous` 指向完整反序链表。最初就是空表时直接返回 `None`。

## Python 3 实现

链表节点 `ListNode` 由力扣提供，提交时保留 `Solution` 类即可。

```python
class Solution:
    def reverseList(self, head):
        previous = None
        current = head
        while current is not None:
            following = current.next
            current.next = previous
            previous = current
            current = following
        return previous
```

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

只保留三个节点引用。对于长度大于一的链表，每个节点的后继都需要改写，线性时间与常数额外空间在这一模型下同时达到下界。递归版需要线性调用栈，题目允许 5,000 个节点，Python 默认递归深度可能不足。

可对照[另一种写法](alternative.py)，利用 Python 多重赋值先计算等号右侧，再改写三个引用。 该版本的[官方记录](https://leetcode.cn/problems/reverse-linked-list/submissions/764026370/)显示运行时间击败 100.00%，内存击败 14.39%。

另有[递归教学版](recursive.py)，只用于在短链表上推导返回过程。该版本不参加提交与性能比较。

## 对照实现 · 多重赋值保持后继引用

右侧表达式先全部求值，保存了旧的 head.next。左侧从左到右写入，先改当前节点的后继，再更新 previous，最后才移动 head。若先给 head 赋新值，后续改写的就会是下一个节点。时间 O(n)，辅助空间 O(1)。

```python
class Solution:
    def reverseList(self, head):
        previous = None
        while head is not None:
            # 右侧先全部求值，左侧依次改写旧节点的后继、前缀和扫描位置。
            head.next, previous, head = previous, head, head.next
        return previous
```

## 边界与验证

若不先保存后继，第一次修改就可能丢失剩余链表。测试逐节点比较对象身份，检查尾部为 `None`，再反转一次验证原顺序。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025766](https://leetcode.cn/problems/reverse-linked-list/submissions/764025766/) 的运行时间击败 10.95%，内存击败 43.01%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../02_线性数据结构高频考点.md#q-006)
