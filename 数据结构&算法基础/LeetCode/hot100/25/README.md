# 25. K 个一组翻转链表

Hot 100 · 第 31 题 · 链表

困难 · 算法 · [原题](https://leetcode.cn/problems/reverse-nodes-in-k-group/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../24/README.md) · [下一题](../138/README.md)

从表头开始，每 k 个节点为一组，依次反转每个完整的分组。

**数据范围与要求**　链表最多 5,000 个节点，组长 k 满足 1 ≤ k ≤ n。每个节点的值在 0 到 1,000 之间，不能交换值。末尾不足一组的部分保持原序。

Python 3 本次推荐[第三解](variant.py)。与内存击败率最高的版本相比，时间击败率高 54.93 个百分点，内存击败率低 16.64 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 95.34 个百分点，内存击败率低 28.21 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764028130/) | 62/62 | 1 ms | 45.07% | 19.9 MB | 99.59% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764031919/) | 62/62 | 2 ms | 36.28% | 20.1 MB | 66.63% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764186903/) | 62/62 | 0 ms | 100.00% | 20 MB | 82.95% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764167978/) | 62/62 | 0 ms | 100.00% | 16.1 MB | 71.79% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764230349/) | 62/62 | 1 ms | 4.66% | 15.9 MB | 100.00% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764168041/) | 62/62 | 0 ms | 100.00% | 45.5 MB | 77.81% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764230397/) | 62/62 | 1 ms | 11.36% | 45.9 MB | 5.97% |

</div>

## 确认整组存在后再反转

先从组前驱探测第 k 个节点。如果能找到，把组外后继保存在 after 中。以 after 为反转初值，逐个改写本组节点，最后把前驱接到新的组首。

### 手推一例

输入为 `head = [1,2,3,4,5,6,7]`，`k = 3`。

结果链表 `[3,2,1,6,5,4,7]`。

前两组各有三个节点，翻转后第一组的尾节点 1 接向第二组的头节点 6。最后的 7 无法组成完整一组，保持不动。

### 为什么成立

开始反转前已经知道本组完整，长度不足时没有任何连接被修改。以 after 为初始前驱会使原组首自然成为新组尾，并直接指向下一组。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

反转时不能用不断变化的 end.next 充当终点，必须保存固定的 after。k 为 1 时整表无需改动。

### 如何选解法

先探测一组是否齐全，可以保证最后不足 k 个的节点从未被修改。边走边反转时，完整组只扫一遍，但不足一组的尾段要恢复。两种方案均能原地完成。若 k 接近链长，尾段复原的代价需要考虑。

### Python 3 · 基础解

```python
class Solution:
    def reverseKGroup(self, head, k: int):
        if k == 1:
            return head
        before = dummy = ListNode(0, head)
        while True:
            end = before
            for _ in range(k):
                end = end.next
                if end is None:
                    return dummy.next
            after = end.next
            prev, cur = after, before.next
            while cur is not after:
                following = cur.next
                cur.next = prev
                prev, cur = cur, following
            tail = before.next
            before.next = end
            before = tail
```

## 先收齐节点，再逆序接回链表

先把一组的节点引用放入栈中。只有收满 k 个才逐一弹出，接到重排链表的尾端。

一组节点进出栈顺序相反，符合组内反转要求。未收满时不曾修改该组，直接连接原来的头节点即可。

时间为 O(n)，辅助空间为 O(k)。该方法需要 k 个临时引用。若要求常数辅助空间，使用主实现的原地断链与反转。

### Python 3 · 对照解

```python
class Solution:
    def reverseKGroup(self, head, k):
        if k == 1:
            return head
        tail = dummy = ListNode(0)
        while head:
            group = []
            node = head
            for _ in range(k):
                if not node:
                    tail.next = head
                    return dummy.next
                group.append(node)
                node = node.next
            while group:
                tail.next = group.pop()
                tail = tail.next
            tail.next = node
            head = node
        return dummy.next
```

## Python 3 · 边走边反转，尾组不足时恢复原序

把已经反转的整组接在尾指针之后。只要当前还未凑足 k 个节点，就继续摘下链首。若恰好走到表尾且本组不足 k 个，再把这一小段翻回来。完整部分只走一遍，不足一组的部分至多走两遍。时间 O(n)，辅助空间 O(1)。

### Python 3 · 第三解

```python
class Solution:
    def reverseKGroup(self, head, k: int):
        if k == 1:
            return head
        tail = sentinel = ListNode(0)
        while head:
            last = head
            prev = None
            size = 0
            while size < k and head:
                head.next, prev, head = prev, head, head.next
                size += 1
            if size < k:
                while prev:
                    prev.next, head, prev = head, prev, prev.next
                tail.next = head
                break
            tail.next = prev
            tail = last
        return sentinel.next
```

## C++ 与 Java 的实现细节

先找到第 k 个节点，确认整组存在后，将组后的节点作为反转初始前驱。这样旧组头会自动连到下一组，尾部不足 k 个时无需回滚。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    ListNode* reverseKGroup(ListNode* head, int k) {
        ListNode dummy(0, head);
        auto before = &dummy;
        while (true) {
            auto end = before;
            for (int i = 0; i < k && end; i++) end = end->next;
            if (!end) break;
            auto after = end->next, prev = after, p = before->next;
            while (p != after) {
                auto next = p->next;
                p->next = prev;
                prev = p;
                p = next;
            }
            auto tail = before->next;
            before->next = end;
            before = tail;
        }
        return dummy.next;
    }
};
```

## C++ · 预先计算完整组数，在组内连续头插

先统计链长，只对完整的组执行翻转。固定每组第一个节点作为组尾，依次把它后面的 k−1 个节点移到组首。翻转完毕时组尾已经连到下一组，末尾不足 k 个节点的部分无需改动。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* reverseKGroup(ListNode* head, int k) {
        if (k == 1) return head;
        int length = 0;
        for (ListNode* p = head; p; p = p->next)
            ++length;
        ListNode dummy(0, head);
        auto prev = &dummy;
        for (int g = length / k; g > 0; --g) {
            auto tail = prev->next;
            for (int i = 1; i < k; i++) {
                auto x = tail->next;
                tail->next = x->next;
                x->next = prev->next;
                prev->next = x;
            }
            prev = tail;
        }
        return dummy.next;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public ListNode reverseKGroup(ListNode head, int k) {
        ListNode dummy = new ListNode(0, head), before = dummy;
        while (true) {
            ListNode end = before;
            for (int i = 0; i < k && end != null; i++) end = end.next;
            if (end == null)
                break;
            ListNode after = end.next, prev = after, p = before.next;
            while (p != after) {
                ListNode next = p.next;
                p.next = prev;
                prev = p;
                p = next;
            }
            ListNode tail = before.next;
            before.next = end;
            before = tail;
        }
        return dummy.next;
    }
}
```

## Java · 预先计算完整组数，在组内连续头插

先统计链长，只对完整的组执行翻转。固定每组第一个节点作为组尾，依次把它后面的 k−1 个节点移到组首。翻转完毕时组尾已经连到下一组，末尾不足 k 个节点的部分无需改动。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public ListNode reverseKGroup(ListNode head, int k) {
        if (k == 1) return head;
        int length = 0;
        for (ListNode p = head; p != null; p = p.next)
            length++;
        ListNode dummy = new ListNode(0, head), prev = dummy;
        for (int g = length / k; g > 0; g--) {
            ListNode tail = prev.next;
            for (int i = 1; i < k; i++) {
                ListNode x = tail.next;
                tail.next = x.next;
                x.next = prev.next;
                prev.next = x;
            }
            prev = tail;
        }
        return dummy.next;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 378 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 25` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
