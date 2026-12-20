# 138. 随机链表的复制

Hot 100 · 第 32 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/copy-list-with-random-pointer/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../25/README.md) · [下一题](../148/README.md)

深拷贝带有 next 和 random 两种指针的链表，使新旧节点一一对应。

**数据范围与要求**　链中有 0 到 1,000 个节点，值的绝对值不超过 10,000。随机指针可以为空、指向自己或指向链中其他节点。副本中的指针不得指回原链。

Python 3 本次推荐[第三解](variant.py)。与内存击败率最高的版本相比，时间击败率高 27.62 个百分点，内存击败率低 20.44 个百分点。官网显示的内存均为 19.8 MB，此处按击败率区分。若优先内存，可看[对照解](alternative.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 24.97 个百分点，内存击败率低 4.49 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 93.77 个百分点，内存击败率低 63.35 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764028178/) | 19/19 | 55 ms | 43.57% | 19.9 MB | 28.10% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764032405/) | 19/19 | 57 ms | 30.29% | 19.8 MB | 81.54% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764187679/) | 19/19 | 53 ms | 57.91% | 19.8 MB | 61.10% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764172242/) | 19/19 | 9 ms | 37.04% | 14.5 MB | 99.70% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764187722/) | 19/19 | 10 ms | 23.69% | 15.1 MB | 9.11% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764237368/) | 19/19 | 7 ms | 62.01% | 14.6 MB | 95.20% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764172296/) | 19/19 | 0 ms | 100.00% | 46.1 MB | 5.53% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764234679/) | 19/19 | 1 ms | 6.23% | 45.7 MB | 68.88% |

</div>

## 把副本临时插在原节点之后

第一遍在每个原节点后插入它的副本。第二遍利用原节点的 random.next 直接得到随机目标的副本。第三遍把两条链表拆开，恢复每条原始边。

### 手推一例

输入为 `head = [[5,1],[5,0],[7,null]]`。

深拷贝后的链表 `[[5,1],[5,0],[7,null]]`。

每一项分别给出节点值和 random 指向的下标。前两个 5 相互指向，复制后两个新节点也应相互指向，第三个节点的 random 为空。核对时还要排除副本引用任何原节点的情况。

### 为什么成立

在全部副本创建之后，任一原节点 x 的副本都位于 x.next。这个对应关系在拆表前一直有效，因此自指、后向指针、多个节点指向同一目标都可以统一处理。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

空 random 要单独保留为空。若边创建副本边设置 random，指向后方的目标可能还没有副本。

### 如何选解法

哈希表按原节点身份保存副本，能在复制过程中保持输入只读。把映射关系暂存在原节点指针中可省去这张表，但复制完成前原链结构会暂时变化。若有其他读者同时访问，选择哈希映射更稳妥。两版都要新建 n 个结果节点。

### Python 3 · 基础解

```python
class Solution:
    def copyRandomList(self, head):
        cur = head
        while cur:
            copy = Node(cur.val)
            copy.next = cur.next
            cur.next = copy
            cur = copy.next
        cur = head
        while cur:
            if cur.random:
                cur.next.random = cur.random.next
            cur = cur.next.next
        first = head.next if head else None
        cur = head
        while cur:
            copy = cur.next
            cur.next = copy.next
            cur = cur.next
            copy.next = cur.next if cur else None
        return first
```

## 先创建全部副本，再查表连接

首轮为每个原节点创建新节点，以原节点为字典键。第二轮按映射同时填写 next 和 random。

每个原节点只有一个副本。通过映射恢复的两条边都指向新的节点，包含自环和向前指向的随机边。

时间为 期望 O(n)，辅助空间为 O(n)。提前记录 None 映射可统一处理空指针。原链表全程不被改写，代价是额外的字典。

### Python 3 · 对照解

```python
class Solution:
    def copyRandomList(self, head):
        copies = {None: None}
        node = head
        while node:
            copies[node] = Node(node.val)
            node = node.next
        node = head
        while node:
            replica = copies[node]
            replica.next = copies[node.next]
            replica.random = copies[node.random]
            node = node.next
        return copies[head]
```

## Python 3 · 首次遇到节点时创建副本

让字典在首次查询某个原节点时创建副本。即使随机指针跳向后面的节点，后续沿 next 链走到它时也会复用同一份对象。空节点预置为空，原链表始终不变。期望时间 O(n)，辅助空间 O(n)。

### Python 3 · 第三解

```python
class Solution:
    def copyRandomList(self, head):
        class Clones(dict):
            def __missing__(self, node):
                clone = self[node] = Node(node.val)
                return clone

        clones = Clones({None: None})
        p = head
        while p:
            clone = clones[p]
            clone.random = clones[p.random]
            clone.next = clones[p.next]
            p = p.next
        return clones[head]
```

## C++ 与 Java 的实现细节

把每个复制节点暂时插到原节点后面，随机指针目标的后继就是它的副本。拆链时恢复全部原指针。时间 O(n)，不计新链表的额外空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    Node* copyRandomList(Node* head) {
        for (Node* p = head; p != nullptr;) {
            Node* copy = new Node(p->val);
            copy->next = p->next;
            p->next = copy;
            p = copy->next;
        }
        for (Node* p = head; p != nullptr; p = p->next->next)
            if (p->random != nullptr) p->next->random = p->random->next;
        Node* result = head == nullptr ? nullptr : head->next;
        for (Node* p = head; p != nullptr;) {
            Node* copy = p->next;
            p->next = copy->next;
            copy->next = p->next == nullptr ? nullptr : p->next->next;
            p = p->next;
        }
        return result;
    }
};
```

## C++ · 用原节点地址查找克隆节点

第一遍为每个原节点创建唯一的副本，第二遍把 next 和 random 分别指向映射中的副本。空指针预先映射到空指针，自环和指向前面节点的边都能统一处理。期望 O(n) 时间，辅助空间 O(n)，整个过程中原链表保持可读。

### C++ · 对照解

```cpp
class Solution {
public:
    Node* copyRandomList(Node* head) {
        if (!head) return nullptr;
        unordered_map<Node*, Node*> copy;
        copy.emplace(nullptr, nullptr);
        for (Node* p = head; p; p = p->next)
            copy.emplace(p, new Node(p->val));
        for (Node* p = head; p; p = p->next) {
            Node* q = copy.at(p);
            q->next = copy.at(p->next);
            q->random = copy.at(p->random);
        }
        return copy.at(head);
    }
};
```

## C++ · 借用原节点的 random 保存对应关系

全过程保留原链的 next。第一遍把原 random 保存到副本的 next，让原节点的 random 暂时指向自己的副本。第二遍通过旧目标的 random 找到目标副本。第三遍沿原链向前，在恢复原 random 后读取尚未恢复的下一个节点，串起副本的 next。自指和互指都在第二遍统一处理，不依赖恢复顺序。时间 O(n)，不计副本的辅助空间 O(1)。执行过程中临时改写 random，要求没有其他读者同时访问这条链。

### C++ · 第三解

```cpp
class Solution {
public:
    Node* copyRandomList(Node* head) {
        if (!head) return nullptr;
        for (Node* x = head; x; x = x->next) {
            Node* y = new Node(x->val);
            y->next = x->random;
            x->random = y;
        }
        for (Node* x = head; x; x = x->next) {
            Node* y = x->random;
            y->random = y->next ? y->next->random : nullptr;
        }
        Node* copy = head->random;
        for (Node* x = head; x; x = x->next) {
            Node* y = x->random;
            x->random = y->next;
            y->next = x->next ? x->next->random : nullptr;
        }
        return copy;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public Node copyRandomList(Node head) {
        for (Node p = head; p != null;) {
            Node copy = new Node(p.val);
            copy.next = p.next;
            p.next = copy;
            p = copy.next;
        }
        for (Node p = head; p != null; p = p.next.next)
            if (p.random != null)
                p.next.random = p.random.next;
        Node result = head == null ? null : head.next;
        for (Node p = head; p != null;) {
            Node copy = p.next;
            p.next = copy.next;
            copy.next = p.next == null ? null : p.next.next;
            p = p.next;
        }
        return result;
    }
}
```

## Java · 按原节点身份建立一一对应的副本

第一遍只创建副本，第二遍通过映射复原 next 和 random。使用 IdentityHashMap 按对象身份查找，即便节点值相同或 random 成环也不会混淆。整个过程不改写原链表。平均时间 O(n)，辅助空间 O(n)。

### Java · 对照解

```java
import java.util.IdentityHashMap;
class Solution {
    public Node copyRandomList(Node head) {
        IdentityHashMap<Node, Node> copies = new IdentityHashMap<>();
        for (Node p = head; p != null; p = p.next)
            copies.put(p, new Node(p.val));
        for (Node p = head; p != null; p = p.next) {
            Node q = copies.get(p);
            q.next = copies.get(p.next);
            q.random = copies.get(p.random);
        }
        return copies.get(head);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 8,477 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 138` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
