# 61. 旋转链表

中等 · 算法 · [原题](https://leetcode.cn/problems/rotate-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../60/README.md) · [下一题](../62/README.md)

将单链表整体向右轮转 k 个位置并返回新表头。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/rotate-list/submissions/764034987/) | 232/232 | 0 ms | 100.00% | 19.3 MB | 22.16% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在倒数第 k 个节点之前断开链表

遍历求出长度和尾节点，先把 k 对长度取余。非零时走到新尾部，保存它的后继作为新表头，断开该边，再把旧尾部连接到旧表头。

### 为什么成立

向右轮转 k 次相当于把最后 k 个节点整体搬到最前。两段的内部次序都保持不变，只需要改变分界处与原尾部的连接。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

空链表不能取模，k 为长度的倍数时直接返回。遗漏断开步骤会让结果成环。

### Python 3

```python
class Solution:
    def rotateRight(self, head, k: int):
        if head is None or head.next is None or not k:
            return head
        n, tail = 1, head
        while tail.next:
            n += 1
            tail = tail.next
        k %= n
        if not k:
            return head
        cut = head
        for _ in range(n - k - 1):
            cut = cut.next
        first = cut.next
        cut.next = None
        tail.next = head
        return first
```

## C++ 与 Java 的实现细节

先求表长并把位移量对表长取模。临时首尾相连，从旧尾部走 n−k 步到达新尾部，再断开链表。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* rotateRight(ListNode* head, int k) {
        if (head == nullptr || k == 0) return head;
        int n = 1;
        ListNode* last = head;
        while (last->next != nullptr) {
            last = last->next;
            n++;
        }
        k %= n;
        if (k == 0) return head;
        last->next = head;
        int steps = n - k;
        while (steps-- > 0) last = last->next;
        head = last->next;
        last->next = nullptr;
        return head;
    }
};
```

### Java

```java
class Solution {
    public ListNode rotateRight(ListNode head, int k) {
        if (head == null || k == 0)
            return head;
        int n = 1;
        ListNode last = head;
        while (last.next != null) {
            last = last.next;
            n++;
        }
        k %= n;
        if (k == 0)
            return head;
        last.next = head;
        int steps = n - k;
        while (steps-- > 0) last = last.next;
        head = last.next;
        last.next = null;
        return head;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
