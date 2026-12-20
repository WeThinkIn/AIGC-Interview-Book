# 24. 两两交换链表中的节点

中等 · 算法 · [原题](https://leetcode.cn/problems/swap-nodes-in-pairs/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../23/README.md) · [下一题](../25/README.md)

把链表中相邻的两节点成对交换，最后剩余的单个节点保留原位。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764028090/) | 55/55 | 1 ms | 4.39% | 18.9 MB | 99.35% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764031859/) | 55/55 | 0 ms | 100.00% | 19 MB | 77.16% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764167856/) | 55/55 | 0 ms | 100.00% | 10.9 MB | 87.99% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764167922/) | 55/55 | 0 ms | 100.00% | 42.4 MB | 50.03% |

</div>

## 在相邻两节点的前驱处重新接线

维护当前组的前驱 prev。若后面有 A、B 两个节点，先令 A 指向下一组，再让 B 指向 A，最后把 prev 接到 B。处理完后 A 成为下一组的前驱。

### 为什么成立

每轮把未处理部分开头的两个节点连成正确顺序，并保证剩余链表头仍能从组尾访问。每次减少两个未处理节点，最终不足两个时无需操作。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

题目要求交换节点。只改节点值在外部保留节点引用时会产生不同结果。

### Python 3 · 基础解

```python
class Solution:
    def swapPairs(self, head):
        prev = dummy = ListNode(0, head)
        while prev.next and prev.next.next:
            first = prev.next
            second = first.next
            first.next = second.next
            second.next = first
            prev.next = second
            prev = first
        return dummy.next
```

## 直接连接相邻的节点对

记住交换后新头节点。每轮先取出后续链表，再交换当前两个节点，用上轮的尾节点接回当前组。

每轮结束时已经处理的偶数个节点顺序正确，尾部连接着其余未处理的原始链表。

时间为 O(n)，辅助空间为 O(1)。没有创建哨兵节点。末尾若只剩一个节点，保持已有连接即可。

### Python 3 · 对照解

```python
class Solution:
    def swapPairs(self, head):
        if not head or not head.next:
            return head
        new_head = head.next
        tail = None
        while head and head.next:
            b = head.next
            after = b.next
            if tail:
                tail.next = b
            b.next = head
            head.next = after
            tail, head = head, after
        return new_head
```

## C++ 与 Java 的实现细节

记住一对节点前面的连接点，交换后原先第一个节点成为下一对的前驱。末尾不足两个就原样保留。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* swapPairs(ListNode* head) {
        ListNode dummy(0, head);
        auto prev = &dummy;
        while (prev->next && prev->next->next) {
            auto a = prev->next, b = a->next;
            a->next = b->next;
            b->next = a;
            prev->next = b;
            prev = a;
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode swapPairs(ListNode head) {
        ListNode dummy = new ListNode(0, head), prev = dummy;
        while (prev.next != null && prev.next.next != null) {
            ListNode a = prev.next, b = a.next;
            a.next = b.next;
            b.next = a;
            prev.next = b;
            prev = a;
        }
        return dummy.next;
    }
}
```

## 本地复核

基础解 通过 4 + 45 组、对照解 通过 4 + 45 组、C++ 通过 4 + 9 组、Java 通过 4 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
