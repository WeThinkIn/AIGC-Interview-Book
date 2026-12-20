# 19. 删除链表的倒数第 N 个结点

Hot 100 · 第 29 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../2/README.md) · [下一题](../24/README.md)

删除长度为 L 的链表中倒数第 n 个节点，返回可能改变的头节点。

**数据范围与要求**　链长为 1 到 30，节点值为 0 到 100。倒数位置从 1 开始计数，且不超过链长。删除头节点时要返回新的表头。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 91.08 个百分点，内存击败率低 34.71 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764028047/) | 208/208 | 0 ms | 100.00% | 19.1 MB | 46.55% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764229680/) | 208/208 | 1 ms | 8.92% | 19 MB | 81.26% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764167353/) | 208/208 | 0 ms | 100.00% | 14.5 MB | 98.36% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764229743/) | 208/208 | 0 ms | 100.00% | 14.5 MB | 98.28% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764167412/) | 208/208 | 0 ms | 100.00% | 42.9 MB | 47.46% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764229781/) | 208/208 | 0 ms | 100.00% | 43.1 MB | 11.46% |

</div>

## 让快指针先走 n 步

在表头前添加哨兵。快指针先从哨兵走 n 步，两指针再同步前进，直到快指针位于末尾。慢指针此时指向待删节点的前驱。

### 手推一例

输入为 `head = [6,7,8]`，`n = 3`。

结果链表 `[7,8]`。

链长与 n 都是 3，待删节点正是头节点。借助哨兵时，慢指针停在哨兵上，绕过 6 后返回的新表头是 7。

### 为什么成立

快慢指针之间始终相差 n 条边。快指针在下标 L 的尾节点时，慢指针在 L−n，后继就是从后数第 n 个节点。

时间复杂度为 `O(L)`，辅助空间为 `O(1)`。

### 边界条件

删除头节点时前驱是哨兵。返回 dummy.next 可以把单节点和删除头节点归入相同逻辑。

### 如何选解法

快指针领先 n 步时，两个指针一起前进即可定位待删节点的前驱，只需一趟遍历。先求链长再定位要多走一部分路，但可以直接核对下标。若 n 等于链长，待删节点就是头节点，此时哑节点可以统一处理。

### Python 3 · 基础解

```python
class Solution:
    def removeNthFromEnd(self, head, n: int):
        dummy = ListNode(0, head)
        fast = slow = dummy
        for _ in range(n):
            fast = fast.next
        while fast.next:
            fast, slow = fast.next, slow.next
        slow.next = slow.next.next
        return dummy.next
```

## Python 3 · 先计数再定位待删除节点的前驱

长度为 L 时，待删节点的下标是 L−n。下标为零就直接返回第二个节点，其他情况从头走到前驱再绕过待删节点。省去哨兵节点，最多扫描两遍，时间 O(L)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def removeNthFromEnd(self, head, n: int):
        p = head
        length = 0
        while p:
            length += 1
            p = p.next
        if length == n:
            return head.next
        p = head
        for _ in range(length - n - 1):
            p = p.next
        p.next = p.next.next
        return head
```

## C++ 与 Java 的实现细节

快指针从表头先走 n 步，慢指针从哨兵出发同步前进。快指针到空时，慢指针正好位于待删除节点的前一位。时间 O(L)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    ListNode* removeNthFromEnd(ListNode* head, int n) {
        ListNode dummy(0, head);
        auto slow = &dummy;
        auto fast = head;
        while (n--) fast = fast->next;
        while (fast) {
            slow = slow->next;
            fast = fast->next;
        }
        slow->next = slow->next->next;
        return dummy.next;
    }
};
```

## C++ · 先计数再定位待删除节点的前驱

长度为 L 时，待删节点的下标是 L−n。下标为零就直接返回第二个节点，其他情况从头走到前驱再绕过待删节点。省去哨兵节点，最多扫描两遍，时间 O(L)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* removeNthFromEnd(ListNode* head, int n) {
        int length = 0;
        for (ListNode* p = head; p != nullptr; p = p->next)
            ++length;
        if (length == n) return head->next;
        ListNode* p = head;
        for (int i = 1; i < length - n; i++)
            p = p->next;
        p->next = p->next->next;
        return head;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public ListNode removeNthFromEnd(ListNode head, int n) {
        ListNode dummy = new ListNode(0, head), slow = dummy, fast = head;
        while (n-- > 0) fast = fast.next;
        while (fast != null) {
            slow = slow.next;
            fast = fast.next;
        }
        slow.next = slow.next.next;
        return dummy.next;
    }
}
```

## Java · 先计数再定位待删除节点的前驱

长度为 L 时，待删节点的下标是 L−n。下标为零就直接返回第二个节点，其他情况从头走到前驱再绕过待删节点。省去哨兵节点，最多扫描两遍，时间 O(L)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public ListNode removeNthFromEnd(ListNode head, int n) {
        int length = 0;
        for (ListNode p = head; p != null; p = p.next)
            ++length;
        if (length == n) return head.next;
        ListNode p = head;
        for (int i = 1; i < length - n; i++)
            p = p.next;
        p.next = p.next.next;
        return head;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 465 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 19` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
