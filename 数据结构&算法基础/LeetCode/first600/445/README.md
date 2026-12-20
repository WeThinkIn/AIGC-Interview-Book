# 445. 两数相加 II

中等 · 算法 · [原题](https://leetcode.cn/problems/add-two-numbers-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../444/README.md) · [下一题](../446/README.md)

两条链表按从高到低的顺序存储十进制数字，求它们的和并保留原链表。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers-ii/submissions/764049722/) | 1563/1563 | 4 ms | 65.29% | 19.2 MB | 51.61% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers-ii/submissions/764160336/) | 1563/1563 | 3 ms | 82.74% | 19.2 MB | 41.26% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用数位栈完成正序链表加法

先把数位分别推入两个栈。每轮从两个栈顶取最低剩余位，加上进位，把当前结果接到输出头部。

### 为什么成立

从最低位向最高位计算时，进位正好是上一轮产生的商。头插法将后计算的高位放在前面，最终顺序符合要求。

时间复杂度为 `O(m+n)`，辅助空间为 `O(m+n)`。

### 边界条件

一个栈耗尽后按零补齐。最终的进位可能单独成为最高位，零加零也应生成一个节点。

### Python 3 · 基础解

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        a = []
        b = []
        while l1:
            a.append(l1.val)
            l1 = l1.next
        while l2:
            b.append(l2.val)
            l2 = l2.next
        carry = 0
        head = None
        while a or b or carry:
            if a:
                carry += a.pop()
            if b:
                carry += b.pop()
            carry, x = divmod(carry, 10)
            head = ListNode(x, head)
        return head
```

## 正向相加，记录最近一个非九数位

先按长度对齐两条链表，从高位向低位写结果。记住最近一个不是九的结果节点。遇到进位就把它加一，并将其后连续的九清零。

向左传递的一次进位只会穿过末尾的连续九。触发进位时本位减十后至多为八，可以立即成为新的非九节点。每一段九至多重写一次。

时间为 O(m+n)，辅助空间为 O(1)，不计结果链表。头部放一个零节点吸收最高位的进位。原输入链表保持不变，两个数都是零时仍保留一位零。

### Python 3 · 对照解

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        n = m = 0
        p, q = l1, l2
        while p:
            n += 1
            p = p.next
        while q:
            m += 1
            q = q.next
        if n < m:
            n, m, l1, l2 = m, n, l2, l1
        dummy = ListNode(0)
        safe = tail = dummy
        while l1:
            x = l1.val
            l1 = l1.next
            if n > m:
                n -= 1
            else:
                x += l2.val
                l2 = l2.next
            if x >= 10:
                x -= 10
                safe.val += 1
                p = safe.next
                while p:
                    p.val = 0
                    p = p.next
            tail.next = ListNode(x)
            tail = tail.next
            if x != 9:
                safe = tail
        return dummy if dummy.val else dummy.next
```

## C++ 与 Java 的实现细节

把两条链的每一位依次压入各自的栈，弹出时从低位向高位相加。每个新数位都插到结果头部，因此无需翻转输入链。时间和辅助空间 O(m+n)。

### C++

```cpp
class Solution {
public:
    ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
        vector<int> a, b;
        for (; l1; l1 = l1->next)
            a.push_back(l1->val);
        for (; l2; l2 = l2->next)
            b.push_back(l2->val);
        ListNode* ans = nullptr;
        int carry = 0;
        while (!a.empty() || !b.empty() || carry) {
            if (!a.empty()) {
                carry += a.back();
                a.pop_back();
            }
            if (!b.empty()) {
                carry += b.back();
                b.pop_back();
            }
            auto p = new ListNode(carry % 10);
            p->next = ans;
            ans = p;
            carry /= 10;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public ListNode addTwoNumbers(ListNode l1, ListNode l2) {
        Deque<Integer> a = new ArrayDeque<>(), b = new ArrayDeque<>();
        for (; l1 != null; l1 = l1.next)
            a.push(l1.val);
        for (; l2 != null; l2 = l2.next)
            b.push(l2.val);
        ListNode ans = null;
        int carry = 0;
        while (!a.isEmpty() || !b.isEmpty() || carry != 0) {
            if (!a.isEmpty()) carry += a.pop();
            if (!b.isEmpty()) carry += b.pop();
            ListNode p = new ListNode(carry % 10);
            p.next = ans;
            ans = p;
            carry /= 10;
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
