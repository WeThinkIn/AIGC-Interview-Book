# 142. 环形链表 II

中等 · 算法 · [原题](https://leetcode.cn/problems/linked-list-cycle-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../141/README.md) · [下一题](../143/README.md)

找出链表第一次进入环的位置，无环时返回空。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764027918/) | 18/18 | 57 ms | 67.41% | 22 MB | 66.62% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764172532/) | 18/18 | 7 ms | 81.93% | 11.2 MB | 42.60% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764172573/) | 18/18 | 0 ms | 100.00% | 46.1 MB | 13.98% |

</div>

## 相遇后从头再走一次定位入口

先让快慢指针相遇。随后一个指针从头重新出发，另一个留在相遇点，两者都以每轮一步前进。

### 为什么成立

相遇时慢指针已走 t 步，快指针走了 2t 步，所以 t 是环长的整数倍。若头到入口距离为 a，从相遇点再走 a 步，环上位置恰好回到入口。此时从头出发的指针也第一次到达入口。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

第一次相遇处可能位于环的中间。若无环，不能继续执行换头定位。

### Python 3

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

## C++ 与 Java 的实现细节

相遇时慢指针累计路程是环长的整数倍。让一个指针从头重新出发，两个指针同速前进，首次相遇位置即环入口。时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
