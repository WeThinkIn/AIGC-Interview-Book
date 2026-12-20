# 2. 两数相加

Hot 100 · 第 28 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/add-two-numbers/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../21/README.md) · [下一题](../19/README.md)

把两条链表表示的非负整数相加，用同样的链表格式返回结果。

**数据范围与要求**　两个非负整数各用 1 到 100 个节点存放，个位在前，每项是 0 到 9 的数字。除数字零本身外，没有前导零。结果最多需要 101 个节点。

Python 3 本次推荐[第三解](extended.py)。与内存击败率最高的版本相比，时间击败率高 8.23 个百分点，内存击败率低 9.55 个百分点。官网显示的内存均为 19.1 MB，此处按击败率区分。若优先内存，可看[对照解](alternative.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764028016/) | 1569/1569 | 4 ms | 45.28% | 19.3 MB | 17.09% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764031810/) | 1569/1569 | 3 ms | 69.55% | 19.1 MB | 75.21% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764237342/) | 1569/1569 | 1 ms | 77.77% | 19.1 MB | 65.66% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764166624/) | 1569/1569 | 0 ms | 100.00% | 75.4 MB | 59.82% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764228799/) | 1569/1569 | 4 ms | 21.62% | 75.4 MB | 59.66% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764166695/) | 1569/1569 | 1 ms | 100.00% | 45.7 MB | 50.32% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764228840/) | 1569/1569 | 1 ms | 100.00% | 45.6 MB | 82.84% |

</div>

## 把进位带到下一对节点

从个位向高位同步读取。当前节点不存在就按零处理。将两位与上轮进位相加，用 divmod 拆成新进位和当前位。

### 手推一例

输入为 `l1 = [9,9]`，`l2 = [1]`。

结果链表 `[0,0,1]`。

个位的 9 加 1 得 10，写 0 并进 1。十位仍然得到 10，再写 0。两条链都读完后还有进位，最后补上 1，表示 100。

### 为什么成立

处理 k 位后，已生成链表表示和的最低 k 位，剩下的溢出量恰为进位。每步做一次十进制分解即可保持这个关系。

时间复杂度为 `O(max(m,n))`，辅助空间为 `O(1) 不含输出`。

### 边界条件

两条链表都结束后仍可能有进位，例如 99 加 1。循环条件必须包含 carry。

### 如何选解法

链表从低位开始，进位只可能为 0 或 1。每一位用一次比较减去 10 即可完成进位，也能直接用商和余数。若一条链很短，单独处理剩余部分能省去每轮的双链判空。输出节点独立，后续改写结果不会影响输入。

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

## Python 3 · 先算个位，剩余链无进位时直接复制

输入的两条链表都非空，因此个位可以直接构造结果头节点。对齐的数位只需判断和是否超过 9。较短的链结束后，若还有进位，就把连续的 9 逐个写成 0，并把进位交给下一个数位。进位一旦消失，余下各位可以逐个复制，不再参与计算。即使是这部分也要分配新节点，以免修改结果时连带改变输入。时间 O(max(m,n))，除新链表外的辅助空间 O(1)。

### Python 3 · 第三解

```python
class Solution:
    def addTwoNumbers(self, l1, l2):
        s = l1.val + l2.val
        if s >= 10:
            head = tail = ListNode(s - 10)
            carry = 1
        else:
            head = tail = ListNode(s)
            carry = 0
        a, b = l1.next, l2.next
        while a and b:
            s = a.val + b.val + carry
            if s >= 10:
                tail.next = ListNode(s - 10)
                carry = 1
            else:
                tail.next = ListNode(s)
                carry = 0
            tail = tail.next
            a, b = a.next, b.next
        rest = a or b
        if carry:
            while rest and rest.val == 9:
                tail.next = ListNode(0)
                tail = tail.next
                rest = rest.next
            if not rest:
                tail.next = ListNode(1)
                return head
            tail.next = ListNode(rest.val + 1)
            tail = tail.next
            rest = rest.next
        while rest:
            tail.next = ListNode(rest.val)
            tail = tail.next
            rest = rest.next
        return head
```

## C++ 与 Java 的实现细节

逐位相加时把进位直接累入下一位。循环条件包含剩余进位，因此两条链都已读完也能正确补最高位。时间 O(m+n)，不计输出的空间 O(1)。

### C++ · 基础解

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

## C++ · 分别处理对齐段和剩余高位

两个数都有数字的部分直接相加，用与 10 的比较求进位。只有一个数剩余时单独延续进位，最后若仍有进位再补一位。不会改写两个输入链表，时间 O(max(m,n))，除新答案链表外的辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
        ListNode dummy(0);
        ListNode* tail = &dummy;
        int carry = 0;
        while (l1 != nullptr && l2 != nullptr) {
            int sum = l1->val + l2->val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail->next = new ListNode(sum - 10 * carry);
            tail = tail->next;
            l1 = l1->next;
            l2 = l2->next;
        }
        ListNode* p = l1 != nullptr ? l1 : l2;
        while (p != nullptr) {
            int sum = p->val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail->next = new ListNode(sum - 10 * carry);
            tail = tail->next;
            p = p->next;
        }
        if (carry != 0) tail->next = new ListNode(carry);
        return dummy.next;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 分别处理对齐段和剩余高位

两个数都有数字的部分直接相加，用与 10 的比较求进位。只有一个数剩余时单独延续进位，最后若仍有进位再补一位。不会改写两个输入链表，时间 O(max(m,n))，除新答案链表外的辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public ListNode addTwoNumbers(ListNode l1, ListNode l2) {
        ListNode dummy = new ListNode(0), tail = dummy;
        int carry = 0;
        while (l1 != null && l2 != null) {
            int sum = l1.val + l2.val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail.next = new ListNode(sum - 10 * carry);
            tail = tail.next;
            l1 = l1.next;
            l2 = l2.next;
        }
        for (ListNode p = l1 == null ? l2 : l1; p != null; p = p.next) {
            int sum = p.val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail.next = new ListNode(sum - 10 * carry);
            tail = tail.next;
        }
        if (carry != 0) tail.next = new ListNode(1);
        return dummy.next;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 10,200 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 2` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
