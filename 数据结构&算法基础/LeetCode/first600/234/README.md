# 234. 回文链表

简单 · 算法 · [原题](https://leetcode.cn/problems/palindrome-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../233/README.md) · [下一题](../235/README.md)

判断单链表中的值从两端读是否相同，检查结束后保留原链表结构。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764027848/) | 93/93 | 33 ms | 71.78% | 52.8 MB | 10.10% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 反转后半段比较，结束后恢复

用快慢指针找到前半段末尾。把后半段翻转后，从头部和反转后的尾部同步比较，只比较后半段长度。最后再次翻转并接回原位置。

### 为什么成立

反转后的后半段顺序恰好是原链表从尾到中点的顺序。奇数长度时中间节点无需比较，偶数长度时正好覆盖所有配对。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

即使第一对就不相等，也必须先恢复链表再返回。只断言布尔结果无法发现链表被截断。

### Python 3

```python
class Solution:
    def isPalindrome(self, head):
        if not head or not head.next:
            return True

        def reverse(node):
            prev = None
            while node:
                after = node.next
                node.next = prev
                prev, node = node, after
            return prev

        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        tail = reverse(slow.next)
        a, b = head, tail
        while b and a.val == b.val:
            a, b = a.next, b.next
        slow.next = reverse(tail)
        return b is None
```

## C++ 与 Java 的实现细节

快慢指针定位后半段，反转它并从两端相向比较。即使发现不匹配，也要在返回前恢复后半段。时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
    ListNode* reversePart(ListNode* p) {
        ListNode* last = nullptr;
        while (p != nullptr) {
            ListNode* next = p->next;
            p->next = last;
            last = p;
            p = next;
        }
        return last;
    }

public:
    bool isPalindrome(ListNode* head) {
        if (head == nullptr) return true;
        ListNode* slow = head;
        ListNode* fast = head;
        while (fast->next != nullptr && fast->next->next != nullptr) {
            slow = slow->next;
            fast = fast->next->next;
        }
        ListNode* right = reversePart(slow->next);
        ListNode* p = right;
        bool ok = true;
        while (p != nullptr) {
            if (p->val != head->val) {
                ok = false;
                break;
            }
            p = p->next;
            head = head->next;
        }
        slow->next = reversePart(right);
        return ok;
    }
};
```

### Java

```java
class Solution {
    ListNode reversePart(ListNode p) {
        ListNode last = null;
        while (p != null) {
            ListNode next = p.next;
            p.next = last;
            last = p;
            p = next;
        }
        return last;
    }

    public boolean isPalindrome(ListNode head) {
        if (head == null)
            return true;
        ListNode slow = head;
        ListNode fast = head;
        while (fast.next != null && fast.next.next != null) {
            slow = slow.next;
            fast = fast.next.next;
        }
        ListNode right = reversePart(slow.next);
        ListNode p = right;
        boolean ok = true;
        while (p != null) {
            if (p.val != head.val) {
                ok = false;
                break;
            }
            p = p.next;
            head = head.next;
        }
        slow.next = reversePart(right);
        return ok;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
