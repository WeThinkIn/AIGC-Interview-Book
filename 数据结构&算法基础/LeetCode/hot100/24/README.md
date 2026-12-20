# 24. 两两交换链表中的节点

Hot 100 · 第 30 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/swap-nodes-in-pairs/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../19/README.md) · [下一题](../25/README.md)

从表头开始，两两交换相邻节点，返回新的表头。

**数据范围与要求**　输入有 0 到 100 个节点，节点值为 0 到 100。只能交换节点间的连接，不能改写节点值。奇数长度时末节点留在原位。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 95.61 个百分点，内存击败率低 22.19 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764028090/) | 55/55 | 1 ms | 4.39% | 18.9 MB | 99.35% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764031859/) | 55/55 | 0 ms | 100.00% | 19 MB | 77.16% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764167856/) | 55/55 | 0 ms | 100.00% | 10.9 MB | 87.99% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764230220/) | 55/55 | 0 ms | 100.00% | 11 MB | 48.59% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764167922/) | 55/55 | 0 ms | 100.00% | 42.4 MB | 50.03% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764230286/) | 55/55 | 0 ms | 100.00% | 42.2 MB | 90.28% |

</div>

## 在相邻两节点的前驱处重新接线

维护当前组的前驱 prev。若后面有 A、B 两个节点，先令 A 指向下一组，再让 B 指向 A，最后把 prev 接到 B。处理完后 A 成为下一组的前驱。

### 手推一例

输入为 `head = [8,1,9,2,7]`。

结果链表 `[1,8,2,9,7]`。

第一对 8 和 1 交换后，8 成为这段的尾部。再把它接到下一对交换后的表头 2，最后的 7 没有配对节点，保持原位。

### 为什么成立

每轮把未处理部分开头的两个节点连成正确顺序，并保证剩余链表头仍能从组尾访问。每次减少两个未处理节点，最终不足两个时无需操作。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

题目要求交换节点。只改节点值在外部保留节点引用时会产生不同结果。

### 如何选解法

迭代法把一对节点交换后，只要记住已经处理部分的尾节点。递归法把下一对交给下一层，额外消耗与节点数成正比的栈空间。测试时应核对节点对象的位置，只交换 val 无法满足题意。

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

### C++ · 基础解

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

## C++ · 先交换这一对，再接上递归处理过的后缀

空链表或仅有一个节点时直接返回。否则第二个节点成为新表头，第一个节点连接剩余链表交换后的表头。每层固定处理两个节点，时间 O(n)，调用栈占 O(n) 空间。题目最多 100 个节点，长链表宜用迭代版。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* swapPairs(ListNode* head) {
        if (head == nullptr || head->next == nullptr) return head;
        ListNode* second = head->next;
        head->next = swapPairs(second->next);
        second->next = head;
        return second;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 先交换这一对，再接上递归处理过的后缀

空链表或仅有一个节点时直接返回。否则第二个节点成为新表头，第一个节点连接剩余链表交换后的表头。每层固定处理两个节点，时间 O(n)，调用栈占 O(n) 空间。题目最多 100 个节点，长链表宜用迭代版。

### Java · 对照解

```java
class Solution {
    public ListNode swapPairs(ListNode head) {
        if (head == null || head.next == null) return head;
        ListNode second = head.next;
        head.next = swapPairs(second.next);
        second.next = head;
        return second;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 4 + 45 组、Python 3 · 对照解 通过 4 + 45 组、C++ · 基础解 通过 4 + 9 组、C++ · 对照解 通过 4 + 9 组、Java · 基础解 通过 4 + 9 组、Java · 对照解 通过 4 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 101 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 24` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
