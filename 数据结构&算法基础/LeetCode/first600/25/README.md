# 25. K 个一组翻转链表

困难 · 算法 · [原题](https://leetcode.cn/problems/reverse-nodes-in-k-group/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../24/README.md) · [下一题](../26/README.md)

每 k 个节点为一组翻转链表，末尾不足 k 个节点时保持原顺序。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764028130/) | 62/62 | 1 ms | 45.07% | 19.9 MB | 99.59% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764031919/) | 62/62 | 2 ms | 36.28% | 20.1 MB | 66.63% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764167978/) | 62/62 | 0 ms | 100.00% | 16.1 MB | 71.79% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764168041/) | 62/62 | 0 ms | 100.00% | 45.5 MB | 77.81% |

</div>

## 确认整组存在后再反转

先从组前驱探测第 k 个节点。如果能找到，把组外后继保存在 after 中。以 after 为反转初值，逐个改写本组节点，最后把前驱接到新的组首。

### 为什么成立

开始反转前已经知道本组完整，长度不足时没有任何连接被修改。以 after 为初始前驱会使原组首自然成为新组尾，并直接指向下一组。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

反转时不能用不断变化的 end.next 充当终点，必须保存固定的 after。k 为 1 时整表无需改动。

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

## C++ 与 Java 的实现细节

先找到第 k 个节点，确认整组存在后，将组后的节点作为反转初始前驱。这样旧组头会自动连到下一组，尾部不足 k 个时无需回滚。时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
