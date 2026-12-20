# 117. 填充每个节点的下一个右侧节点指针 II

中等 · 算法 · [原题](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../116/README.md) · [下一题](../118/README.md)

为任意二叉树补齐同层向右的 next 指针，允许节点缺少一个或两个孩子。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node-ii/submissions/764037169/) | 55/55 | 57 ms | 55.51% | 19.9 MB | 99.82% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node-ii/submissions/764145063/) | 55/55 | 53 ms | 81.10% | 20.3 MB | 21.20% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按父层顺序串起下一层实际存在的孩子

遍历当前层的 next 链，遇到非空左、右孩子就接到下一层链表尾部。用虚拟头节点记录下一层起点。

### 为什么成立

当前层从左到右排列，孩子按先左后右追加，得到的下一条链自然也是从左到右排列。每个非根节点只追加一次。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

下一层首节点可能来自很靠右的父节点，不能固定从当前最左节点的左孩子下移。

### Python 3 · 基础解

```python
class Solution:
    def connect(self, root):
        start = root
        while start:
            dummy = Node()
            tail = dummy
            while start:
                if start.left:
                    tail.next = start.left
                    tail = tail.next
                if start.right:
                    tail.next = start.right
                    tail = tail.next
                start = start.next
            start = dummy.next
        return root
```

## 用下一层的首尾指针省去辅助节点

沿当前层已经建好的 next 链前进，依次把左、右孩子接在下一层末尾。单独记录该层遇到的第一个孩子。

当前层按从左到右的次序访问，每个父节点先左后右加入孩子，正好形成下一层的水平次序。首节点提供下一轮入口。

时间为 O(n)，辅助空间为 O(1)。空树直接结束。树可以稀疏，只有确认存在孩子后才更新尾指针，最右端以空指针收尾。

### Python 3 · 对照解

```python
class Solution:
    def connect(self, root):
        first = root
        while first:
            node = first
            first = tail = None
            while node:
                if node.left:
                    if tail:
                        tail.next = node.left
                    else:
                        first = node.left
                    tail = node.left
                if node.right:
                    if tail:
                        tail.next = node.right
                    else:
                        first = node.right
                    tail = node.right
                node = node.next
            if tail:
                tail.next = None
        return root
```

## C++ 与 Java 的实现细节

每层只沿已建好的 next 链访问，将存在的孩子按从左到右的顺序追加到下一层链表。空孩子直接跳过，复用同一个哨兵节点。时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    Node* connect(Node* root) {
        Node* level = root;
        Node dummy(0);
        while (level != nullptr) {
            dummy.next = nullptr;
            Node* tail = &dummy;
            for (Node* p = level; p != nullptr; p = p->next) {
                if (p->left != nullptr) {
                    tail->next = p->left;
                    tail = tail->next;
                }
                if (p->right != nullptr) {
                    tail->next = p->right;
                    tail = tail->next;
                }
            }
            tail->next = nullptr;
            level = dummy.next;
        }
        return root;
    }
};
```

### Java

```java
class Solution {
    public Node connect(Node root) {
        Node level = root;
        Node dummy = new Node(0);
        while (level != null) {
            dummy.next = null;
            Node tail = dummy;
            for (Node p = level; p != null; p = p.next) {
                if (p.left != null) {
                    tail.next = p.left;
                    tail = tail.next;
                }
                if (p.right != null) {
                    tail.next = p.right;
                    tail = tail.next;
                }
            }
            tail.next = null;
            level = dummy.next;
        }
        return root;
    }
}
```

## 本地复核

基础解 通过 2 + 64 组、对照解 通过 2 + 64 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
