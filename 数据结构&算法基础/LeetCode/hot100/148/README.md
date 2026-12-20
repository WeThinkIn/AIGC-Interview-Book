# 148. 排序链表

Hot 100 · 第 33 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/sort-list/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [Python 3 优化实例](../优化实例.md#change-148) · [上一题](../138/README.md) · [下一题](../23/README.md)

把一条单链表按节点值从小到大排序，返回排好序的表头。

**数据范围与要求**　链表可为空，至多 50,000 个节点，节点值在 −100,000 到 100,000 之间。进阶目标是 O(n log n) 时间和常数辅助空间。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 65.50 个百分点，内存击败率低 54.29 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 32.34 个百分点，内存击败率低 0.77 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 68.57 个百分点，内存击败率低 2.51 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764028238/) | 30/30 | 212 ms | 30.05% | 39.9 MB | 68.59% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764031696/) | 30/30 | 28 ms | 95.55% | 40.2 MB | 14.30% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764172615/) | 30/30 | 17 ms | 67.52% | 54.4 MB | 100.00% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764234900/) | 30/30 | 16 ms | 75.24% | 55.5 MB | 92.96% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764237387/) | 30/30 | 3 ms | 99.85% | 54.5 MB | 99.23% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764172652/) | 30/30 | 13 ms | 31.22% | 60.7 MB | 15.58% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764187865/) | 30/30 | 9 ms | 99.79% | 61.1 MB | 13.07% |

</div>

## 从单节点归并到整条有序链

先统计链表长度。每轮切下两段长度至多为 width 的链表，归并后接入输出。整轮结束把 width 乘二，直到覆盖整条链。

### 手推一例

输入为 `head = [4,1,3,2,5]`。

结果链表 `[1,2,3,4,5]`。

第一轮将相邻单点合并为 [1,4]、[2,3] 和 [5]。第二轮把前两段合成 [1,2,3,4]，最后再接上 5。每轮段长翻倍，尾段不足时仍能参与合并。

### 为什么成立

初始长度为一的段天然有序。若每段已经有序，两两归并后得到长度至多翻倍的有序段。每轮对每个节点只做常数次访问，且没有递归栈。

时间复杂度为 `O(n log n)`，辅助空间为 `O(1)`。

### 边界条件

切段时必须断开原连接。最后不足两段时也要接入剩余节点。相等时优先取左段可保持稳定性。

### 如何选解法

自底向上的归并排序复用节点，每轮归并段长翻倍，时间 O(n log n)，辅助空间 O(1)。自顶向下拆分需要 O(log n) 层递归，先收集节点引用再排序则要 O(n) 的引用数组。若节点值严格落在题目给定的范围内，还能把它们平移到 18 位无符号整数的范围，用三轮稳定分桶完成排序。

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

### C++ · 基础解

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

## C++ · 以快慢指针拆分后递归归并

用快慢指针找到链表中点，将链断开并分别排序。归并时复用原节点，相同值优先取左侧，从而保留稳定顺序。总时间 O(n log n)，递归深度和辅助空间 O(log n)，常数额外空间要求下选自底向上的实现。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* sortList(ListNode* head) {
        if (!head || !head->next) return head;
        ListNode* middle = head;
        ListNode* fast = head->next;
        while (fast && fast->next) {
            middle = middle->next;
            fast = fast->next->next;
        }
        ListNode* rest = middle->next;
        middle->next = nullptr;
        ListNode* a = sortList(head);
        ListNode* b = sortList(rest);
        ListNode dummy(0);
        auto tail = &dummy;
        while (a && b) {
            auto& source = a->val <= b->val ? a : b;
            tail->next = source;
            source = source->next;
            tail = tail->next;
        }
        tail->next = a ? a : b;
        return dummy.next;
    }
};
```

## C++ · 把节点按每六位分桶，三轮后得到有序链

节点值加 100000 后在 0 到 200000 之间，只需 18 位。先按最低六位分到 64 个桶，再依次处理更高的两组六位。每个桶按到达顺序追加节点，按桶号从小到大接回。前一轮已经排好的低位在本轮同桶内仍有序，所以三轮结束后整条链有序。移动的是原节点，不改节点值，重复值维持原相对次序。时间 O(3(n+64))，两组固定长度的指针数组占 O(1) 辅助空间。若扩大值域，必须增加轮数或改用归并排序。

### C++ · 第三解

```cpp
class Solution {
public:
    ListNode* sortList(ListNode* head) {
        if (!head || !head->next) return head;
        for (int shift = 0; shift < 18; shift += 6) {
            ListNode* first[64]{};
            ListNode* last[64]{};
            while (head) {
                ListNode* p = head;
                head = head->next;
                int slot = ((p->val + 100000) >> shift) & 63;
                if (last[slot])
                    last[slot]->next = p;
                else
                    first[slot] = p;
                last[slot] = p;
            }
            ListNode** next = &head;
            for (int i = 0; i < 64; ++i) {
                if (!first[i]) continue;
                *next = first[i];
                next = &last[i]->next;
            }
            *next = nullptr;
        }
        return head;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 自顶向下拆分，复用节点进行归并

用快慢指针定位中点，断开链表后分别排序。归并时只移动已有节点，值相同时先取左半段，保持相等元素原有顺序。每层拆分和合并共 O(n)，总时间 O(n log n)。调用栈需要 O(log n) 空间，严格要求常数额外空间时选自底向上版本。

### Java · 对照解

```java
class Solution {
    public ListNode sortList(ListNode head) {
        if (head == null || head.next == null) return head;
        ListNode slow = head, fast = head.next;
        while (fast != null && fast.next != null) {
            slow = slow.next;
            fast = fast.next.next;
        }
        ListNode right = slow.next;
        slow.next = null;
        ListNode a = sortList(head), b = sortList(right);
        ListNode first;
        if (a.val <= b.val) {
            first = a;
            a = a.next;
        } else {
            first = b;
            b = b.next;
        }
        ListNode tail = first;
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
        tail.next = a == null ? b : a;
        return first;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 46 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 19,531 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 148` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
