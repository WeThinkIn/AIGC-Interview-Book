# 141. 环形链表

简单 · 算法 · [原题](https://leetcode.cn/problems/linked-list-cycle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../140/README.md) · [下一题](../142/README.md)

判断沿 next 不断前进是否会再次来到同一个节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764027885/) | 29/29 | 54 ms | 86.83% | 22.2 MB | 62.76% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764172445/) | 29/29 | 9 ms | 78.21% | 11.8 MB | 36.31% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764172494/) | 29/29 | 0 ms | 100.00% | 45.9 MB | 73.48% |

</div>

## 在环中比较两指针的相对位移

快指针每次走两步，慢指针每次走一步。如果快指针先到空，链表无环。两者移动后在同一节点相遇则有环。

### 为什么成立

慢指针进入环后，快指针每轮相对前进一格。对环长取模后一定能覆盖两者距离，至多再走一圈就会相遇。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

起步时两个指针都在头节点，应先移动再判断相遇。长度为一且自环的链表也能识别。

### Python 3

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

## C++ 与 Java 的实现细节

快指针每次走两步，慢指针每次走一步。若有环，两者在环内的相对距离每步缩短一格。时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
