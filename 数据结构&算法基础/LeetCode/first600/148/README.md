# 148. 排序链表

中等 · 算法 · [原题](https://leetcode.cn/problems/sort-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../147/README.md) · [下一题](../149/README.md)

按值升序重排单链表，目标是对数轮数和常数额外空间。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764028238/) | 30/30 | 212 ms | 30.05% | 39.9 MB | 68.59% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764031696/) | 30/30 | 28 ms | 95.55% | 40.2 MB | 14.30% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764172615/) | 30/30 | 17 ms | 67.52% | 54.4 MB | 100.00% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764172652/) | 30/30 | 13 ms | 31.22% | 60.7 MB | 15.58% |

</div>

## 从单节点归并到整条有序链

先统计链表长度。每轮切下两段长度至多为 width 的链表，归并后接入输出。整轮结束把 width 乘二，直到覆盖整条链。

### 为什么成立

初始长度为一的段天然有序。若每段已经有序，两两归并后得到长度至多翻倍的有序段。每轮对每个节点只做常数次访问，且没有递归栈。

时间复杂度为 `O(n log n)`，辅助空间为 `O(1)`。

### 边界条件

切段时必须断开原连接。最后不足两段时也要接入剩余节点。相等时优先取左段可保持稳定性。

### Python 3 · 基础解

```python
class Solution:
    def sortList(self, head):
        def cut(start, size):
            if not start:
                return None
            for _ in range(size - 1):
                if not start.next:
                    return None
                start = start.next
            rest = start.next
            start.next = None
            return rest

        n, node = 0, head
        while node:
            n += 1
            node = node.next
        dummy = ListNode(0, head)
        width = 1
        while width < n:
            tail, cur = dummy, dummy.next
            while cur:
                a = cur
                b = cut(a, width)
                cur = cut(b, width)
                while a and b:
                    if a.val <= b.val:
                        tail.next, a = a, a.next
                    else:
                        tail.next, b = b, b.next
                    tail = tail.next
                tail.next = a or b
                while tail.next:
                    tail = tail.next
            width *= 2
        return dummy.next
```

## 收集节点引用后使用内建稳定排序

把每个节点本身放进列表，按 val 稳定排序。从末尾向前逐个重建 next，初始后继设为空。

排序给出了所有原节点的最终顺序。逆序写入时，每个节点的新后继已经确定，所有旧链接都会被覆盖。

时间为 O(n log n)，辅助空间为 O(n)。节点身份和值都保留，但需要 O(n) 额外引用。题目进阶要求常数空间时使用主实现的自底向上归并。

### Python 3 · 对照解

```python
from operator import attrgetter


class Solution:
    def sortList(self, head):
        if not head or not head.next:
            return head
        order = []
        while head:
            order.append(head)
            head = head.next
        order.sort(key=attrgetter("val"))
        tail = None
        for node in reversed(order):
            node.next = tail
            tail = node
        return tail
```

## C++ 与 Java 的实现细节

自底向上归并，每轮把长度为 step 的相邻两段切开、有序接回，再将段长加倍。用哨兵保存新表头。时间 O(n log n)，额外空间 O(1)。

### C++

```cpp
class Solution {
    ListNode* cut(ListNode* p, int k) {
        if (p == nullptr) return nullptr;
        while (--k > 0 && p->next != nullptr) p = p->next;
        ListNode* next = p->next;
        p->next = nullptr;
        return next;
    }

public:
    ListNode* sortList(ListNode* head) {
        int n = 0;
        for (ListNode* p = head; p != nullptr; p = p->next) n++;
        ListNode dummy(0, head);
        for (int step = 1; step < n; step *= 2) {
            ListNode* tail = &dummy;
            ListNode* cur = tail->next;
            while (cur != nullptr) {
                ListNode* a = cur;
                ListNode* b = cut(a, step);
                cur = cut(b, step);
                while (a != nullptr && b != nullptr) {
                    if (a->val <= b->val) {
                        tail->next = a;
                        a = a->next;
                    } else {
                        tail->next = b;
                        b = b->next;
                    }
                    tail = tail->next;
                }
                tail->next = a != nullptr ? a : b;
                while (tail->next != nullptr) tail = tail->next;
            }
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    ListNode cut(ListNode p, int k) {
        if (p == null)
            return null;
        while (--k > 0 && p.next != null) p = p.next;
        ListNode next = p.next;
        p.next = null;
        return next;
    }
    public ListNode sortList(ListNode head) {
        int n = 0;
        for (ListNode p = head; p != null; p = p.next) n++;
        ListNode dummy = new ListNode(0, head);
        for (int step = 1; step < n; step *= 2) {
            ListNode tail = dummy;
            ListNode cur = tail.next;
            while (cur != null) {
                ListNode a = cur;
                ListNode b = cut(a, step);
                cur = cut(b, step);
                while (a != null && b != null) {
                    if (a.val <= b.val) {
                        tail.next = a;
                        a = a.next;
                    } else {
                        tail.next = b;
                        b = b.next;
                    }
                    tail = tail.next;
                }
                tail.next = a != null ? a : b;
                while (tail.next != null) tail = tail.next;
            }
        }
        return dummy.next;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 46 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
