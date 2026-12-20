# 2. 两数相加

中等 · 算法 · [原题](https://leetcode.cn/problems/add-two-numbers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../1/README.md) · [下一题](../3/README.md)

两个非负整数按低位在前存成链表，返回相同表示下的和。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764028016/) | 1569/1569 | 4 ms | 45.28% | 19.3 MB | 17.09% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764031810/) | 1569/1569 | 3 ms | 69.55% | 19.1 MB | 75.21% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764166624/) | 1569/1569 | 0 ms | 100.00% | 75.4 MB | 59.82% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764166695/) | 1569/1569 | 1 ms | 100.00% | 45.7 MB | 50.32% |

</div>

## 把进位带到下一对节点

从个位向高位同步读取。当前节点不存在就按零处理。将两位与上轮进位相加，用 divmod 拆成新进位和当前位。

### 为什么成立

处理 k 位后，已生成链表表示和的最低 k 位，剩下的溢出量恰为进位。每步做一次十进制分解即可保持这个关系。

时间复杂度为 `O(max(m,n))`，辅助空间为 `O(1) 不含输出`。

### 边界条件

两条链表都结束后仍可能有进位，例如 99 加 1。循环条件必须包含 carry。

### Python 3 · 基础解

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        dummy = tail = ListNode(0)
        carry = 0
        while l1 or l2 or carry:
            if l1:
                carry += l1.val
                l1 = l1.next
            if l2:
                carry += l2.val
                l2 = l2.next
            carry, digit = divmod(carry, 10)
            tail.next = ListNode(digit)
            tail = tail.next
        return dummy.next
```

## 先处理对齐数位，再处理剩余进位

两条链表都有当前数位时直接相加，任意一条用尽后切换到单链表进位循环。每步只比较是否达到十，无需做除法。

任意数位加上低位进位的和不超过十九，进位只能是零或一。每步取出的当前位与进位都和十进制竖式一致。

时间为 O(m+n)，辅助空间为 O(1) 不计结果。即使进位为零也继续新建输出节点。这样修改结果时不会影响较长的输入链表。

### Python 3 · 对照解

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        dummy = tail = ListNode(0)
        carry = 0
        while l1 and l2:
            value = l1.val + l2.val + carry
            carry = 1 if value > 9 else 0
            tail.next = ListNode(value - 10 * carry)
            tail = tail.next
            l1, l2 = l1.next, l2.next
        rest = l1 or l2
        while rest:
            value = rest.val + carry
            carry = 1 if value > 9 else 0
            tail.next = ListNode(value - 10 * carry)
            tail = tail.next
            rest = rest.next
        if carry:
            tail.next = ListNode(1)
        return dummy.next
```

## C++ 与 Java 的实现细节

逐位相加时把进位直接累入下一位。循环条件包含剩余进位，因此两条链都已读完也能正确补最高位。时间 O(m+n)，不计输出的空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
        ListNode dummy;
        auto p = &dummy;
        int carry = 0;
        while (l1 || l2 || carry) {
            if (l1) {
                carry += l1->val;
                l1 = l1->next;
            }
            if (l2) {
                carry += l2->val;
                l2 = l2->next;
            }
            p->next = new ListNode(carry % 10);
            p = p->next;
            carry /= 10;
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode addTwoNumbers(ListNode l1, ListNode l2) {
        ListNode dummy = new ListNode(), p = dummy;
        int carry = 0;
        while (l1 != null || l2 != null || carry > 0) {
            if (l1 != null) {
                carry += l1.val;
                l1 = l1.next;
            }
            if (l2 != null) {
                carry += l2.val;
                l2 = l2.next;
            }
            p.next = new ListNode(carry % 10);
            p = p.next;
            carry /= 10;
        }
        return dummy.next;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
