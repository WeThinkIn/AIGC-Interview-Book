# LCR 154. 复杂链表的复制

[力扣中国站原题](https://leetcode.cn/problems/fu-za-lian-biao-de-fu-zhi-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

深拷贝含有 next 和 random 两种引用的链表，新链表不得指回旧链表。

## 把副本临时插在原节点之后

第一遍在每个原节点后插入它的副本。第二遍利用原节点的 random.next 直接得到随机目标的副本。第三遍把两条链表拆开，恢复每条原始边。

## 为什么成立

在全部副本创建之后，任一原节点 x 的副本都位于 x.next。这个对应关系在拆表前一直有效，因此自指、后向指针、多个节点指向同一目标都可以统一处理。

## Python 3 实现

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

## 边界与验证

空 random 要单独保留为空。若边创建副本边设置 random，指向后方的目标可能还没有副本。

本地通过 4 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
