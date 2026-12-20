# 82. 删除排序链表中的重复元素 II

中等 · 算法 · [原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-list-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../81/README.md) · [下一题](../83/README.md)

在有序链表中删除出现不止一次的所有数值，留下原本只出现一次的节点。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-list-ii/submissions/764035581/) | 168/168 | 1 ms | 41.91% | 19 MB | 84.19% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-list-ii/submissions/764041293/) | 168/168 | 0 ms | 100.00% | 19 MB | 80.01% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按相同值的整段决定是否保留

从当前段的首节点开始，沿链表找到下一段的第一个节点。若它就是首节点原来的直接后继，该段长度为 1，可以接到结果尾部。

### 为什么成立

升序保证所有相同值属于同一连续段。每段只检查一次并且只接入单节点段，因此保留的节点恰好对应出现一次的值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

如果最后一段重复，必须把结果尾节点的 next 设为空，否则旧指针仍可能带着被删除的节点。

### Python 3 · 基础解

```python
class Solution:
    def deleteDuplicates(self, head):
        dummy = ListNode(0, head)
        tail = dummy
        while head:
            after = head.next
            while after and after.val == head.val:
                after = after.next
            if head.next is after:
                tail.next = head
                tail = head
            head = after
        tail.next = None
        return dummy.next
```

## 发现重复段再改前驱

相邻节点不同就把前驱移到当前节点，保留原有指针。发现相等时越过整个同值段，只改一次前驱的后继。

有序性保证同值节点连续。每次处理结束，前驱之前以及前驱自身均已确定要保留，它之后接着第一个未处理的节点。

时间为 O(n)，辅助空间为 O(1)。删除连续的多个重复段时前驱不动。哨兵令表头与中间的删除操作一致。

### Python 3 · 对照解

```python
class Solution:
    def deleteDuplicates(self, head):
        dummy = prev = ListNode(0, head)
        while head and head.next:
            if head.val != head.next.val:
                prev, head = head, head.next
                continue
            duplicated = head.val
            while head and head.val == duplicated:
                head = head.next
            prev.next = head
        return dummy.next
```

## C++ 与 Java 的实现细节

一次跳过当前值的完整连续段，段长为一才把前驱移到该节点。哨兵统一处理表头重复。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* deleteDuplicates(ListNode* head) {
        ListNode dummy(0, head);
        ListNode* prev = &dummy;
        while (head != nullptr) {
            ListNode* p = head->next;
            while (p != nullptr && p->val == head->val) p = p->next;
            if (p == head->next)
                prev = head;
            else
                prev->next = p;
            head = p;
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode deleteDuplicates(ListNode head) {
        ListNode dummy = new ListNode(0, head);
        ListNode prev = dummy;
        while (head != null) {
            ListNode p = head.next;
            while (p != null && p.val == head.val) p = p.next;
            if (p == head.next)
                prev = head;
            else
                prev.next = p;
            head = p;
        }
        return dummy.next;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
