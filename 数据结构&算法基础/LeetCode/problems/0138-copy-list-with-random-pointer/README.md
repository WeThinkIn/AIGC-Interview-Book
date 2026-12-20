# 138. 随机链表的复制

[中国站原题](https://leetcode.cn/problems/copy-list-with-random-pointer/) · 链表 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764028178/)已核对 19/19 个用例。运行时间 55 ms，击败 **43.57%**，内存 19.9 MB，击败 28.10%。 [查看同语言对比](../../官方判题.md)

深拷贝含有 next 和 random 两种引用的链表，新链表不得指回旧链表。

## 把副本临时插在原节点之后

第一遍在每个原节点后插入它的副本。第二遍利用原节点的 random.next 直接得到随机目标的副本。第三遍把两条链表拆开，恢复每条原始边。

## 为什么成立

在全部副本创建之后，任一原节点 x 的副本都位于 x.next。这个对应关系在拆表前一直有效，因此自指、后向指针、多个节点指向同一目标都可以统一处理。

## Python 3

```python
class Solution:
    def copyRandomList(self, head):
        cur = head
        while cur:
            copy = Node(cur.val)
            copy.next = cur.next
            cur.next = copy
            cur = copy.next
        cur = head
        while cur:
            if cur.random:
                cur.next.random = cur.random.next
            cur = cur.next.next
        first = head.next if head else None
        cur = head
        while cur:
            copy = cur.next
            cur.next = copy.next
            cur = cur.next
            copy.next = cur.next if cur else None
        return first
```

时间为 O(n)，辅助空间为 O(1) 不含输出。

## 对照实现 · 先创建全部副本，再查表连接

首轮为每个原节点创建新节点，以原节点为字典键。第二轮按映射同时填写 next 和 random。

每个原节点只有一个副本。通过映射恢复的两条边都指向新的节点，包含自环和向前指向的随机边。

时间为 期望 O(n)，辅助空间为 O(n)。提前记录 None 映射可统一处理空指针。原链表全程不被改写，代价是额外的字典。

```python
class Solution:
    def copyRandomList(self, head):
        copies = {None: None}
        node = head
        while node:
            copies[node] = Node(node.val)
            node = node.next
        node = head
        while node:
            replica = copies[node]
            replica.next = copies[node.next]
            replica.random = copies[node.random]
            node = node.next
        return copies[head]
```

## 边界与验证

空 random 要单独保留为空。若边创建副本边设置 random，指向后方的目标可能还没有副本。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · K 个一组翻转链表](../0025-reverse-nodes-in-k-group/README.md) · [下一题 · 排序链表](../0148-sort-list/README.md)
