# 143. 重排链表

中等 · 算法 · [原题](https://leetcode.cn/problems/reorder-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../142/README.md) · [下一题](../144/README.md)

把链表首尾节点交替连接，保持每个节点的值不变。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/reorder-list/submissions/764038135/) | 12/12 | 3 ms | 52.44% | 27.7 MB | 7.65% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reorder-list/submissions/764041754/) | 12/12 | 4 ms | 38.09% | 27.5 MB | 30.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 断开中点、反转后半段再交错合并

使用快慢指针找到前半段的最后一个节点，断链后把后半段原地反转。依次取出两段的首节点并交替连接。

### 为什么成立

第一段从左向右列出首部节点，反转后的第二段按从右向左给出尾部节点。交替合并正好产生目标排列。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

奇数长度时中点应留在前半段。先断开两段之间的连接，否则末尾可能成环。

### Python 3 · 基础解

```python
class Solution:
    def reorderList(self, head):
        if not head or not head.next:
            return
        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        node = slow.next
        slow.next = None
        tail = None
        while node:
            node.next, tail, node = tail, node, node.next
        node = head
        while tail:
            node.next, tail.next, node, tail = tail, node.next, node.next, tail.next
```

## 记录原节点后从两端交替重连

先把每个节点的引用按原顺序存入数组，再用两个下标交替取首端和尾端，直接改写后继。

每次取出的节点恰好是未处理部分最左或最右的节点，下标收拢后只剩最后一个节点。全部连接都指向原节点，满足身份要求。

时间为 O(n)，辅助空间为 O(n)。两端相遇时断开最后一个节点的旧后继，避免形成环。与反转后半链表相比，多保存了 n 个引用。

### Python 3 · 对照解

```python
class Solution:
    def reorderList(self, head):
        items = []
        while head:
            items.append(head)
            head = head.next
        if not items:
            return
        i, j = 0, len(items) - 1
        while i < j:
            items[i].next = items[j]
            i += 1
            if i == j:
                break
            items[j].next = items[i]
            j -= 1
        items[i].next = None
```

## C++ 与 Java 的实现细节

把后半段断开并反转，再逐个穿插到前半段节点之后。奇数长度时前半段恰好多出中间节点。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void reorderList(ListNode* head) {
        if (head == nullptr) return;
        ListNode* slow = head;
        ListNode* fast = head;
        while (fast->next != nullptr && fast->next->next != nullptr) {
            slow = slow->next;
            fast = fast->next->next;
        }
        ListNode* back = nullptr;
        ListNode* cur = slow->next;
        slow->next = nullptr;
        while (cur != nullptr) {
            ListNode* p = cur->next;
            cur->next = back;
            back = cur;
            cur = p;
        }
        while (back != nullptr) {
            ListNode* a = head->next;
            ListNode* b = back->next;
            head->next = back;
            back->next = a;
            head = a;
            back = b;
        }
    }
};
```

### Java

```java
class Solution {
    public void reorderList(ListNode head) {
        if (head == null)
            return;
        ListNode slow = head;
        ListNode fast = head;
        while (fast.next != null && fast.next.next != null) {
            slow = slow.next;
            fast = fast.next.next;
        }
        ListNode back = null;
        ListNode cur = slow.next;
        slow.next = null;
        while (cur != null) {
            ListNode p = cur.next;
            cur.next = back;
            back = cur;
            cur = p;
        }
        while (back != null) {
            ListNode a = head.next;
            ListNode b = back.next;
            head.next = back;
            back.next = a;
            head = a;
            back = b;
        }
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
