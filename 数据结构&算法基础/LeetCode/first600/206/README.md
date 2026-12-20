# 206. 反转链表

简单 · 算法 · [原题](https://leetcode.cn/problems/reverse-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../205/README.md) · [下一题](../207/README.md)

将无环单链表按相反方向连接，返回新的头节点。节点值允许重复，原节点应当保留。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/reverse-linked-list/submissions/764025766/) | 28/28 | 1 ms | 10.95% | 20.3 MB | 43.01% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reverse-linked-list/submissions/764026370/) | 28/28 | 0 ms | 100.00% | 20.4 MB | 14.39% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/reverse-linked-list/submissions/764165757/) | 28/28 | 0 ms | 100.00% | 12.9 MB | 99.99% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-linked-list/submissions/764165817/) | 28/28 | 0 ms | 100.00% | 43.7 MB | 21.57% |

</div>

## 保存后继，再翻转指针

视链表为两段。previous 指向已经翻转的前缀，current 指向尚未处理的后缀。先把 current.next 存到 following，再把当前节点接到已反转段的头部。

从 A → B → C 开始。第一次修改后，前缀是 A → None，未处理段从 B 开始。第二次修改得到 B → A → None，仍然能通过 following 找到 C。

### 为什么成立

每轮恰好从原序后缀移出一个节点，并把它放到反序前缀最前面。两段始终互斥、合起来仍是原来的全部节点。后缀为空时，previous 指向完整反序链表。最初就是空表时直接返回 None。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

只保留三个节点引用。对于长度大于一的链表，每个节点的后继都需要改写，线性时间与常数额外空间在这一模型下同时达到下界。递归版需要线性调用栈，题目允许 5,000 个节点，Python 默认递归深度可能不足。

### 边界条件

若不先保存后继，第一次修改就可能丢失剩余链表。测试逐节点比较对象身份，检查尾部为 None，再反转一次验证原顺序。

### Python 3 · 基础解

```python
class Solution:
    def reverseList(self, head):
        previous = None
        current = head
        while current is not None:
            following = current.next
            current.next = previous
            previous = current
            current = following
        return previous
```

## 多重赋值保持后继引用

右侧表达式先全部求值，保存了旧的 head.next。左侧从左到右写入，先改当前节点的后继，再更新 previous，最后才移动 head。若先给 head 赋新值，后续改写的就会是下一个节点。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def reverseList(self, head):
        previous = None
        while head is not None:
            # 右侧先全部求值，左侧依次改写旧节点的后继、前缀和扫描位置。
            head.next, previous, head = previous, head, head.next
        return previous
```

## C++ 与 Java 的实现细节

每次先保存后继再翻转当前指针，避免丢掉待处理链表。两版都复用原节点，时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* reverseList(ListNode* head) {
        ListNode* previous = nullptr;
        while (head) {
            auto next = head->next;
            head->next = previous;
            previous = head;
            head = next;
        }
        return previous;
    }
};
```

### Java

```java
class Solution {
    public ListNode reverseList(ListNode head) {
        ListNode previous = null;
        while (head != null) {
            ListNode next = head.next;
            head.next = previous;
            previous = head;
            head = next;
        }
        return previous;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
