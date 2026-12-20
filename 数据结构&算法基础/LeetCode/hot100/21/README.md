# 21. 合并两个有序链表

Hot 100 · 第 27 题 · 链表

简单 · 算法 · [原题](https://leetcode.cn/problems/merge-two-sorted-lists/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../142/README.md) · [下一题](../2/README.md)

把两条有序单链表合并成一条有序链表，返回合并后的表头。

**数据范围与要求**　两条链各有 0 到 50 个节点，节点值在 −100 到 100 之间，链内按非递减顺序排列。用原节点拼接结果。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764027971/) | 208/208 | 0 ms | 100.00% | 19 MB | 85.48% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764229830/) | 208/208 | 0 ms | 100.00% | 19.2 MB | 41.05% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764167473/) | 208/208 | 0 ms | 100.00% | 18.9 MB | 99.82% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764229873/) | 208/208 | 0 ms | 100.00% | 18.9 MB | 99.81% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764167548/) | 208/208 | 0 ms | 100.00% | 43.5 MB | 85.78% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764229926/) | 208/208 | 0 ms | 100.00% | 43.7 MB | 34.31% |

</div>

## 用尾指针逐个接入较小的表头

哨兵节点统一处理第一次接入。比较两条剩余链表的头，把更小的节点接到结果尾部，再推进对应指针。任意一条耗尽后直接接上另一条。

### 手推一例

输入为 `list1 = [1,3,4]`，`list2 = [1,2,5]`。

结果链表 `[1,1,2,3,4,5]`。

先接上两条链各自的 1，再接第二条链的 2。第一条链上的 3 和 4 仍然小于 5，可以整段接入，最后把剩余的 5 挂到尾部。

### 为什么成立

两条链表各自有序，未处理值中的最小值必然位于其中一个表头。反复选取它，就能保证已输出部分始终是最终结果的有序前缀。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

要先保留被选节点原来的后继，再改变连接。相等时先取第一条链表，可以固定同值节点的相对次序。

### 如何选解法

若两条链的值域几乎分开，连续接入整段节点能减少修改 next 的次数。若两个有序序列严格交错，每段只有一个节点，收益就变小。合并时直接复用旧节点，调用方应把原链看成已被重新连接。

### Python 3 · 基础解

```python
class Solution:
    def mergeTwoLists(self, list1, list2):
        tail = dummy = ListNode(0)
        while list1 and list2:
            if list1.val <= list2.val:
                tail.next, list1 = list1, list1.next
            else:
                tail.next, list2 = list2, list2.next
            tail = tail.next
        tail.next = list1 or list2
        return dummy.next
```

## Python 3 · 按连续有序段拼接链表

每次从一条链表上找到能连续接入的整段，再让尾指针一次接入。值相同的节点优先取自第一条链表，因此第二条链表的连续段只接受严格更小的值。每个节点最多进入一段，时间 O(m+n)，辅助空间 O(1)。两条链表交错较少时可减少指针写入。

### Python 3 · 对照解

```python
class Solution:
    def mergeTwoLists(self, list1, list2):
        tail = dummy = ListNode(0)
        while list1 and list2:
            if list1.val <= list2.val:
                tail.next = list1
                while list1 and list1.val <= list2.val:
                    tail = list1
                    list1 = list1.next
            else:
                tail.next = list2
                while list2 and list2.val < list1.val:
                    tail = list2
                    list2 = list2.next
        tail.next = list1 or list2
        return dummy.next
```

## C++ 与 Java 的实现细节

每次摘下两个链表头中较小的节点，某一侧耗尽后直接接上另一侧。复用输入节点，时间 O(m+n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    ListNode* mergeTwoLists(ListNode* list1, ListNode* list2) {
        ListNode dummy;
        auto p = &dummy;
        while (list1 && list2) {
            auto& take = list1->val <= list2->val ? list1 : list2;
            p->next = take;
            take = take->next;
            p = p->next;
        }
        p->next = list1 ? list1 : list2;
        return dummy.next;
    }
};
```

## C++ · 按连续有序段拼接链表

每次从一条链表上找到能连续接入的整段，再让尾指针一次接入。值相同的节点优先取自第一条链表，因此第二条链表的连续段只接受严格更小的值。每个节点最多进入一段，时间 O(m+n)，辅助空间 O(1)。两条链表交错较少时可减少指针写入。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* mergeTwoLists(ListNode* list1, ListNode* list2) {
        ListNode dummy(0);
        ListNode* tail = &dummy;
        while (list1 && list2) {
            if (list1->val <= list2->val) {
                tail->next = list1;
                do {
                    tail = list1;
                    list1 = list1->next;
                } while (list1 && list1->val <= list2->val);
            } else {
                tail->next = list2;
                do {
                    tail = list2;
                    list2 = list2->next;
                } while (list2 && list2->val < list1->val);
            }
        }
        tail->next = list1 ? list1 : list2;
        return dummy.next;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public ListNode mergeTwoLists(ListNode list1, ListNode list2) {
        ListNode dummy = new ListNode(), p = dummy;
        while (list1 != null && list2 != null) {
            if (list1.val <= list2.val) {
                p.next = list1;
                list1 = list1.next;
            } else {
                p.next = list2;
                list2 = list2.next;
            }
            p = p.next;
        }
        p.next = list1 != null ? list1 : list2;
        return dummy.next;
    }
}
```

## Java · 按连续有序段拼接链表

每次从一条链表上找到能连续接入的整段，再让尾指针一次接入。值相同的节点优先取自第一条链表，因此第二条链表的连续段只接受严格更小的值。每个节点最多进入一段，时间 O(m+n)，辅助空间 O(1)。两条链表交错较少时可减少指针写入。

### Java · 对照解

```java
class Solution {
    public ListNode mergeTwoLists(ListNode list1, ListNode list2) {
        ListNode dummy = new ListNode(0), tail = dummy;
        while (list1 != null && list2 != null) {
            if (list1.val <= list2.val) {
                tail.next = list1;
                do {
                    tail = list1;
                    list1 = list1.next;
                } while (list1 != null && list1.val <= list2.val);
            } else {
                tail.next = list2;
                do {
                    tail = list2;
                    list2 = list2.next;
                } while (list2 != null && list2.val < list1.val);
            }
        }
        tail.next = list1 != null ? list1 : list2;
        return dummy.next;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,225 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 21` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
