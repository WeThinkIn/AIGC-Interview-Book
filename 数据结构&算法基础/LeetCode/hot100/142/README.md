# 142. 环形链表 II

Hot 100 · 第 26 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/linked-list-cycle-ii/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../141/README.md) · [下一题](../21/README.md)

若链表中存在环，找出从表头第一次进入这个环的节点。

**数据范围与要求**　有 0 到 10,000 个节点，节点值的绝对值不超过 100,000。函数只收到表头，须返回入环节点本身或空引用，并且不能改动链表。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 38.44 个百分点，内存击败率低 0.66 个百分点。官网显示的内存均为 22 MB，此处按击败率区分。若优先内存，可看[第三解](extended.py)。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 24.92 个百分点，内存击败率低 0.0054 个百分点。官网显示的内存均为 11.2 MB，此处按击败率区分。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764027918/) | 18/18 | 57 ms | 67.41% | 22 MB | 66.62% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764187815/) | 18/18 | 62 ms | 34.61% | 22.4 MB | 6.89% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764237321/) | 18/18 | 63 ms | 28.97% | 22 MB | 67.28% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764172532/) | 18/18 | 7 ms | 81.93% | 11.2 MB | 42.60% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764234852/) | 18/18 | 8 ms | 57.01% | 11.2 MB | 42.61% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764172573/) | 18/18 | 0 ms | 100.00% | 46.1 MB | 13.98% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764234873/) | 18/18 | 0 ms | 100.00% | 45.7 MB | 85.15% |

</div>

## 相遇后从头再走一次定位入口

先让快慢指针相遇。随后一个指针从头重新出发，另一个留在相遇点，两者都以每轮一步前进。

### 手推一例

输入为 `head = [6,3,5,2]`，`pos = 1`。pos 只用于构造链表，函数收到的是头节点。

返回环入口节点，入口下标为 `1`。

尾部 2 的后继是下标 1 的节点 3。快慢指针先在环内相遇，一个指针回到头部后两者同步前进，随后在 3 处相遇。返回的是该节点，示例用入口下标表示。

### 为什么成立

相遇时慢指针已走 t 步，快指针走了 2t 步，所以 t 是环长的整数倍。若头到入口距离为 a，从相遇点再走 a 步，环上位置恰好回到入口。此时从头出发的指针也第一次到达入口。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

第一次相遇处可能位于环的中间。若无环，不能继续执行换头定位。

### 如何选解法

额外存储足够时，集合中第一个被再次访问的节点就是入口。若只能使用常数额外空间，快慢指针相遇后再同步走，或者先求环长再让两指针错开这么多步。三种方式都无需改动原链。

### Python 3 · 基础解

```python
class Solution:
    def detectCycle(self, head):
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if fast is slow:
                entry = head
                while entry is not slow:
                    entry = entry.next
                    slow = slow.next
                return entry
        return None
```

## Python 3 · 记录已经遇到的节点身份

沿 next 依次记录每个节点的对象身份。第一次重复出现的节点必然是环入口，遍历到空指针说明没有环。按值比较会混淆值相同的不同节点。期望时间 O(n)，辅助空间 O(n)，链表保持原样。

### Python 3 · 对照解

```python
class Solution:
    def detectCycle(self, head):
        seen = set()
        while head:
            key = id(head)
            if key in seen:
                return head
            seen.add(key)
            head = head.next
        return None
```

## Python 3 · 用倍增检查点确定环长

Brent 算法让一个指针逐步前进，另一个指针固定在当前区段的起点。每走完一段就把段长翻倍并更新检查点。检查点进入环、且段长至少等于环长后，下一次回到检查点时恰好走过一圈。再让一个指针从表头先走一圈的长度，两个指针同步前进，就会在入口首次重合。若先走到空节点则无环。时间 O(n)，辅助空间 O(1)。检测时每一步只沿 next 前进一次。

### Python 3 · 第三解

```python
class Solution:
    def detectCycle(self, head):
        if not head:
            return None
        anchor = head
        cursor = head.next
        width = length = 1
        while cursor is not anchor:
            if cursor is None:
                return None
            if length == width:
                anchor = cursor
                width *= 2
                length = 0
            length += 1
            cursor = cursor.next
        a = b = head
        for _ in range(length):
            b = b.next
        while a is not b:
            a = a.next
            b = b.next
        return a
```

## C++ 与 Java 的实现细节

相遇时慢指针累计路程是环长的整数倍。让一个指针从头重新出发，两个指针同速前进，首次相遇位置即环入口。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    ListNode* detectCycle(ListNode* head) {
        ListNode* slow = head;
        ListNode* fast = head;
        do {
            if (fast == nullptr || fast->next == nullptr) return nullptr;
            slow = slow->next;
            fast = fast->next->next;
        } while (slow != fast);
        while (head != slow) {
            head = head->next;
            slow = slow->next;
        }
        return head;
    }
};
```

## C++ · 先测量环长，再让指针错开一圈

检测到两指针相遇后，从相遇点再绕一圈得到环长。令一个指针从表头先走这么多步，再让另一个从表头与它一起走，两者首次相遇的位置恰好是环入口。比较的是节点身份，时间 O(n)，辅助空间 O(1)，不修改链表。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* detectCycle(ListNode* head) {
        ListNode* a = head;
        ListNode* b = head;
        do {
            if (!b || !b->next) return nullptr;
            a = a->next;
            b = b->next->next;
        } while (a != b);
        b = head;
        ListNode* walk = a;
        do {
            walk = walk->next;
            b = b->next;
        } while (walk != a);
        while (b != head) {
            b = b->next;
            head = head->next;
        }
        return b;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public ListNode detectCycle(ListNode head) {
        ListNode slow = head;
        ListNode fast = head;
        do {
            if (fast == null || fast.next == null)
                return null;
            slow = slow.next;
            fast = fast.next.next;
        } while (slow != fast);
        while (head != slow) {
            head = head.next;
            slow = slow.next;
        }
        return head;
    }
}
```

## Java · 先测量环长，再让指针错开一圈

检测到两指针相遇后，从相遇点再绕一圈得到环长。令一个指针从表头先走这么多步，再让另一个从表头与它一起走，两者首次相遇的位置恰好是环入口。比较的是节点身份，时间 O(n)，辅助空间 O(1)，不修改链表。

### Java · 对照解

```java
class Solution {
    public ListNode detectCycle(ListNode head) {
        ListNode a = head, b = head;
        do {
            if (b == null || b.next == null) return null;
            a = a.next;
            b = b.next.next;
        } while (a != b);
        b = head;
        ListNode walk = a;
        do {
            walk = walk.next;
            b = b.next;
        } while (walk != a);
        while (b != head) {
            b = b.next;
            head = head.next;
        }
        return b;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,145 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 142` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
