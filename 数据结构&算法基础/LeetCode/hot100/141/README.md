# 141. 环形链表

Hot 100 · 第 25 题 · 链表

简单 · 算法 · [原题](https://leetcode.cn/problems/linked-list-cycle/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../234/README.md) · [下一题](../142/README.md)

判断沿 next 不断前进是否会再次来到同一个节点。

**数据范围与要求**　最多有 10,000 个节点，空链表也合法。节点值在 −100,000 到 100,000 之间。描述尾部连接位置的 pos 不传入函数。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 43.10 个百分点，内存击败率低 0.26 个百分点。官网显示的内存均为 22.2 MB，此处按击败率区分。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 13.92 个百分点，内存击败率低 63.67 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764027885/) | 29/29 | 54 ms | 86.83% | 22.2 MB | 62.76% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764187775/) | 29/29 | 62 ms | 43.74% | 22.2 MB | 63.02% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764172445/) | 29/29 | 9 ms | 78.21% | 11.8 MB | 36.31% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764234791/) | 29/29 | 10 ms | 64.29% | 11.4 MB | 99.98% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764172494/) | 29/29 | 0 ms | 100.00% | 45.9 MB | 73.48% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764234820/) | 29/29 | 0 ms | 100.00% | 46 MB | 52.24% |

</div>

## 在环中比较两指针的相对位移

快指针每次走两步，慢指针每次走一步。如果快指针先到空，链表无环。两者移动后在同一节点相遇则有环。

### 手推一例

输入为 `head = [4,4,4]`，`pos = -1`。pos 只用于构造链表，函数收到的是头节点。

输出 `false`。

第二个参数 −1 表示尾部没有回连。三个值虽然都是 4，但节点各不相同，快指针最终走到空指针。

### 为什么成立

慢指针进入环后，快指针每轮相对前进一格。对环长取模后一定能覆盖两者距离，至多再走一圈就会相遇。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

起步时两个指针都在头节点，应先移动再判断相遇。长度为一且自环的链表也能识别。

### 如何选解法

快慢指针每轮各走一到两步，检测到相遇即可返回。倍增法把其中一个比较位置固定一段时间，让另一个指针每次只走一步。两者都只用 O(1) 空间。节点值可能重复，比较的是同一个节点对象。

### Python 3 · 基础解

```python
class Solution:
    def hasCycle(self, head) -> bool:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if slow is fast:
                return True
        return False
```

## Python 3 · 按倍增区间更新比较节点

只让一个指针每次走一步，另一个节点在长度为 1、2、4 等区间内保持不动。若有环，最终会有一个区间从环内开始，长度至少覆盖整个环。若没有环，移动指针终会到空节点。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def hasCycle(self, head) -> bool:
        if not head:
            return False
        anchor = head
        p = head.next
        size = used = 1
        while p:
            if p is anchor:
                return True
            if used == size:
                anchor = p
                size *= 2
                used = 0
            p = p.next
            used += 1
        return False
```

## C++ 与 Java 的实现细节

快指针每次走两步，慢指针每次走一步。若有环，两者在环内的相对距离每步缩短一格。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    bool hasCycle(ListNode* head) {
        ListNode* slow = head;
        ListNode* fast = head;
        while (fast != nullptr && fast->next != nullptr) {
            slow = slow->next;
            fast = fast->next->next;
            if (slow == fast) return true;
        }
        return false;
    }
};
```

## C++ · 用倍增长度的固定锚点检查链表环

让探针每次前进一步，锚点在长度为 1、2、4 等连续区间内保持不动。存在环时，最终某段从环内开始且长度不小于环长，探针会回到锚点。无环时探针会到达空指针。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    bool hasCycle(ListNode* head) {
        if (!head) return false;
        ListNode* fixed = head;
        ListNode* probe = head->next;
        size_t span = 1, steps = 1;
        while (probe) {
            if (probe == fixed) return true;
            if (steps == span) {
                fixed = probe;
                span *= 2;
                steps = 0;
            }
            probe = probe->next;
            ++steps;
        }
        return false;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean hasCycle(ListNode head) {
        ListNode slow = head;
        ListNode fast = head;
        while (fast != null && fast.next != null) {
            slow = slow.next;
            fast = fast.next.next;
            if (slow == fast)
                return true;
        }
        return false;
    }
}
```

## Java · 用倍增长度的固定锚点检查链表环

让探针每次前进一步，锚点在长度为 1、2、4 等连续区间内保持不动。存在环时，最终某段从环内开始且长度不小于环长，探针会回到锚点。无环时探针会到达空指针。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public boolean hasCycle(ListNode head) {
        if (head == null) return false;
        ListNode fixed = head, probe = head.next;
        int span = 1, steps = 1;
        while (probe != null) {
            if (probe == fixed) return true;
            if (steps == span) {
                fixed = probe;
                span *= 2;
                steps = 0;
            }
            probe = probe.next;
            ++steps;
        }
        return false;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,145 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 141` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
