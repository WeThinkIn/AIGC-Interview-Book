# 234. 回文链表

Hot 100 · 第 24 题 · 链表

简单 · 算法 · [原题](https://leetcode.cn/problems/palindrome-linked-list/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../206/README.md) · [下一题](../141/README.md)

判断单链表的节点值序列是否为回文。本书的实现会保留原链表结构。

**数据范围与要求**　链表长度为 1 到 100,000，节点值是 0 到 9 的数字。进阶目标为 O(n) 时间和 O(1) 辅助空间。

Python 3 本次推荐[对照解](variant.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764027848/) | 93/93 | 33 ms | 71.78% | 52.8 MB | 10.10% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764235699/) | 93/93 | 25 ms | 82.62% | 52.7 MB | 14.16% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764173539/) | 93/93 | 1 ms | 82.74% | 118.9 MB | 48.95% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764235716/) | 93/93 | 6 ms | 46.12% | 121.5 MB | 39.64% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764173582/) | 93/93 | 4 ms | 83.95% | 94.6 MB | 39.56% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764235731/) | 93/93 | 3 ms | 99.99% | 94.3 MB | 41.40% |

</div>

## 反转后半段比较，结束后恢复

用快慢指针找到前半段末尾。把后半段翻转后，从头部和反转后的尾部同步比较，只比较后半段长度。最后再次翻转并接回原位置。

### 手推一例

输入为 `head = [1,2,3,2,1]`。

输出 `true`。

快慢指针定位中点 3，反转后两项得到 1 → 2。它与前两项逐个相等，中点无需参与比较。返回前再反转一次后半段，恢复原链。

### 为什么成立

反转后的后半段顺序恰好是原链表从尾到中点的顺序。奇数长度时中间节点无需比较，偶数长度时正好覆盖所有配对。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

即使第一对就不相等，也必须先恢复链表再返回。只断言布尔结果无法发现链表被截断。

### 如何选解法

若有严格的常数额外空间限制，可以把后半段暂时反转，比完后再反转回来。即使第一对就不相等，恢复步骤也要执行。若必须始终保持原链只读，复制节点值所需的 O(n) 空间可以换来更直接的比较。

### Python 3 · 基础解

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

## Python 3 · 把值复制到线性表再进行对称比较

保留所有 next 指针，把节点值依次追加到列表。正序和反序完全一致即为回文。时间 O(n)，辅助空间 O(n)，不会临时断开或反转输入链表。

### Python 3 · 对照解

```python
class Solution:
    def isPalindrome(self, head):
        values = []
        while head:
            values.append(head.val)
            head = head.next
        return values == values[::-1]
```

## C++ 与 Java 的实现细节

快慢指针定位后半段，反转它并从两端相向比较。即使发现不匹配，也要在返回前恢复后半段。时间 O(n)，辅助空间 O(1)。

### C++ · 基础解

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

## C++ · 拷贝节点值后从两端核对

把节点值顺序保存到紧凑数组，首尾同时向中心移动比较。题目值域为 0 到 9，可以用单个字节保存节点值。时间 O(n)，辅助空间 O(n)，遍历期间不改动任何 next 指针。常数空间要求下采用反转后半链并恢复的版本。

### C++ · 对照解

```cpp
class Solution {
public:
    bool isPalindrome(ListNode* head) {
        vector<unsigned char> data;
        for (auto p = head; p; p = p->next)
            data.push_back(static_cast<unsigned char>(p->val));
        for (size_t i = 0; i < data.size() / 2; ++i)
            if (data[i] != data[data.size() - 1 - i]) return false;
        return true;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 拷贝节点值后从两端核对

把节点值顺序保存到紧凑数组，首尾同时向中心移动比较。题目值域为 0 到 9，可以用单个字节保存节点值。时间 O(n)，辅助空间 O(n)，遍历期间不改动任何 next 指针。常数空间要求下采用反转后半链并恢复的版本。

### Java · 对照解

```java
class Solution {
    public boolean isPalindrome(ListNode head) {
        byte[] data = new byte[32];
        int used = 0;
        for (ListNode p = head; p != null; p = p.next) {
            if (used == data.length) data = Arrays.copyOf(data, used * 2);
            data[used++] = (byte) p.val;
        }
        for (int i = 0, j = used - 1; i < j; i++, j--)
            if (data[i] != data[j]) return false;
        return true;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,022 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 234` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
