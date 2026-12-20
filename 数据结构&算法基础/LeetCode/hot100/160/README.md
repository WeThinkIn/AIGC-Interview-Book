# 160. 相交链表

Hot 100 · 第 22 题 · 链表

简单 · 算法 · [原题](https://leetcode.cn/problems/intersection-of-two-linked-lists/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../240/README.md) · [下一题](../206/README.md)

找出两条单链表从哪里开始共用同一段尾部，无交点时返回空。

**数据范围与要求**　两条无环链各有 1 到 30,000 个节点，节点值为 1 到 100,000。交点指同一节点对象。返回时两条链的结构都须保持原样。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 37.20 个百分点，内存击败率低 48.01 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 17.33 个百分点，内存击败率低 36.24 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764027811/) | 41/41 | 122 ms | 69.86% | 37.7 MB | 9.88% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764227579/) | 41/41 | 130 ms | 32.66% | 37.3 MB | 57.89% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764237273/) | 41/41 | 124 ms | 60.50% | 37.6 MB | 16.11% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764172936/) | 41/41 | 62 ms | 65.15% | 23.4 MB | 85.47% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764235131/) | 41/41 | 64 ms | 50.41% | 23.4 MB | 85.45% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764237298/) | 41/41 | 59 ms | 82.49% | 23.5 MB | 49.23% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764172986/) | 41/41 | 1 ms | 100.00% | 51.8 MB | 71.31% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764235149/) | 41/41 | 1 ms | 100.00% | 52.2 MB | 5.94% |

</div>

## 换头遍历抵消两段长度差

从两条链表的头各出发一个指针，走到空指针时切换到另一条链表的头。每轮两者各走一步，并按节点身份判断是否相遇。

### 手推一例

输入为 `intersectVal = 7`，`listA = [4,2,7,9]`，`listB = [2,7,9]`，`skipA = 2`，`skipB = 1`。分别跳过 skipA 和 skipB 个节点后，两条链表共用同一段尾部。函数只接收两个表头。

返回两条链表中第一个共享节点，节点值为 `7`。

两条链分别从下标 2、1 开始共用尾部 7 → 9。两条链里的 2 只是值相同的不同节点，不能提前返回。换头后走过相同的总距离，指针在同一个 7 上相遇。

### 为什么成立

若两条独有前缀长度为 a、b，共享尾长为 c，则换头后到达共同入口前都经过 a+b+c 个实际节点和一次换头。若完全不相交，两者最终同时为空。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

节点值相同不代表两条链表相交。不要用 val 相等代替指针相等。

### 如何选解法

共享尾部很长且两条独有前缀等长时，同步前进很早就能相遇。先数完长度的写法仍会读完整个公共尾部。换头与长度对齐都可以做到 O(m+n) 时间、O(1) 空间，并且保持输入链表不变。

### Python 3 · 基础解

```python
class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        while a is not b:
            a = a.next if a else headB
            b = b.next if b else headA
        return a
```

## Python 3 · 按链长差对齐两个表头

分别统计两条链的长度，再让较长的链先走多出来的步数。剩下的节点数相同，因此同步前进时第一次遇到的相同对象就是交点。不存在交点时两者会同时到达空指针。时间 O(m+n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        diff = 0
        while a:
            diff += 1
            a = a.next
        while b:
            diff -= 1
            b = b.next
        if diff < 0:
            headA, headB = headB, headA
            diff = -diff
        for _ in range(diff):
            headA = headA.next
        while headA is not headB:
            headA, headB = headA.next, headB.next
        return headA
```

## Python 3 · 先同步走，再用还没走完的部分抵消长度差

两个指针从表头同步前进，途中相遇就直接返回。如果一起到达空指针且从未相遇，等长的两条链必然不相交。若只有一个指针非空，它尚未走完的节点数恰好等于长度差。用它带动长链的表头前进相同步数，再让两个对齐的表头一起走，首次相同的引用就是交点，或同时为空。时间 O(m+n)，辅助空间 O(1)。当两条链等长时无需重走，节点相同只按身份判断。

### Python 3 · 第三解

```python
class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        while a and b:
            if a is b:
                return a
            a, b = a.next, b.next
        if a is b:
            return None
        if b:
            a = b
            headA, headB = headB, headA
        while a:
            a, headA = a.next, headA.next
        while headA is not headB:
            headA, headB = headA.next, headB.next
        return headA
```

## C++ 与 Java 的实现细节

两指针各自走到链尾后改走另一条链。两条路线长度相等，抵消独有前缀的长度差，最终在公共节点或空指针相遇。时间 O(m+n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    ListNode* getIntersectionNode(ListNode* headA, ListNode* headB) {
        ListNode* a = headA;
        ListNode* b = headB;
        while (a != b) {
            a = a == nullptr ? headB : a->next;
            b = b == nullptr ? headA : b->next;
        }
        return a;
    }
};
```

## C++ · 从两条链的长度差开始对齐

两次遍历分别加、减节点数，得出长度差。较长的链先走相差的节点数，使两个指针到表尾距离相等。此后同步移动，遇到的首个相同对象就是交点，若不相交则同步到达空指针。时间 O(m+n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* getIntersectionNode(ListNode* headA, ListNode* headB) {
        int delta = 0;
        for (auto p = headA; p; p = p->next)
            ++delta;
        for (auto p = headB; p; p = p->next)
            --delta;
        while (delta > 0) {
            headA = headA->next;
            --delta;
        }
        while (delta < 0) {
            headB = headB->next;
            ++delta;
        }
        while (headA != headB) {
            headA = headA->next;
            headB = headB->next;
        }
        return headA;
    }
};
```

## C++ · 同步走到短链末端，用尾节点判断是否相交

同步移动时若指针相等，可以立刻返回。若一条链先结束，就记住它的末节点。继续走完长链的剩余段，同时把长链的表头向前移相同步数。两条无环链相交后必然共用同一末节点，所以末节点不同时可以直接排除相交。否则两边剩余长度已经相同，首次相遇就是交点。最坏时间 O(m+n)，辅助空间 O(1)。当两条链长度不同且不相交时，这种写法省去了重新同步扫描整条短链的工作。

### C++ · 第三解

```cpp
class Solution {
public:
    ListNode* getIntersectionNode(ListNode* headA, ListNode* headB) {
        ListNode* a = headA;
        ListNode* b = headB;
        ListNode* tailA = nullptr;
        ListNode* tailB = nullptr;
        while (a && b) {
            if (a == b) return a;
            tailA = a;
            tailB = b;
            a = a->next;
            b = b->next;
        }
        if (a == b) return nullptr;
        if (b) {
            swap(a, b);
            swap(headA, headB);
            swap(tailA, tailB);
        }
        while (a) {
            tailA = a;
            a = a->next;
            headA = headA->next;
        }
        if (tailA != tailB) return nullptr;
        while (headA != headB) {
            headA = headA->next;
            headB = headB->next;
        }
        return headA;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public ListNode getIntersectionNode(ListNode headA, ListNode headB) {
        ListNode a = headA;
        ListNode b = headB;
        while (a != b) {
            a = a == null ? headB : a.next;
            b = b == null ? headA : b.next;
        }
        return a;
    }
}
```

## Java · 从两条链的长度差开始对齐

两次遍历分别加、减节点数，得出长度差。较长的链先走相差的节点数，使两个指针到表尾距离相等。此后同步移动，遇到的首个相同对象就是交点，若不相交则同步到达空指针。时间 O(m+n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public ListNode getIntersectionNode(ListNode headA, ListNode headB) {
        int delta = 0;
        for (ListNode p = headA; p != null; p = p.next)
            delta++;
        for (ListNode p = headB; p != null; p = p.next)
            delta--;
        while (delta > 0) {
            headA = headA.next;
            delta--;
        }
        while (delta < 0) {
            headB = headB.next;
            delta++;
        }
        while (headA != headB) {
            headA = headA.next;
            headB = headB.next;
        }
        return headA;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 330 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 160` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
