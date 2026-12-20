# 116. 填充每个节点的下一个右侧节点指针

中等 · 算法 · [原题](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../115/README.md) · [下一题](../117/README.md)

给完美二叉树每个节点补上指向同层右侧相邻节点的 next 指针。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node/submissions/764037108/) | 59/59 | 63 ms | 60.46% | 20.4 MB | 50.88% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node/submissions/764158636/) | 59/59 | 61 ms | 73.28% | 20.4 MB | 71.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 利用已连通的父层填充完美二叉树的下一层

从根开始按层处理。每个父节点的左孩子连到右孩子，右孩子连到相邻父节点的左孩子。当前层沿已经建立的 next 链向右走。

### 为什么成立

层内相邻的两种关系恰好是同父兄弟和相邻父节点的边界孩子。父层连接完整时，一次遍历就能建立子层的全部连接。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

依赖完美二叉树的条件，末层之前每个节点都有两个孩子。同层最后一个节点的 next 初始为空。

### Python 3 · 基础解

```python
class Solution:
    def connect(self, root):
        start = root
        while start and start.left:
            node = start
            while node:
                node.left.next = node.right
                if node.next:
                    node.right.next = node.next.left
                node = node.next
            start = start.left
        return root
```

## 逐层收集并串起下一层节点

按从左到右的顺序依次收集每个父节点的左右孩子，在同一个列表内直接把相邻节点连接起来。

完美二叉树每个非叶节点都有两个孩子。父节点有序时，下层列表正好是下一层从左到右的全部节点，覆盖同父与跨父的连接。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。每层最右节点置空。对照版用一层的额外存储，主版则能复用已建立的连接。

### Python 3 · 对照解

```python
class Solution:
    def connect(self, root):
        if not root:
            return None
        level = [root]
        while level and level[0].left:
            nxt = []
            for p in level:
                nxt.extend((p.left, p.right))
            for i in range(len(nxt) - 1):
                nxt[i].next = nxt[i + 1]
            nxt[-1].next = None
            level = nxt
        return root
```

## C++ 与 Java 的实现细节

完全填满的每层已经由 next 串联，左孩子连接同父右孩子，右孩子再连接下个父节点的左孩子。时间 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    Node* connect(Node* root) {
        for (Node* left = root; left != nullptr && left->left != nullptr; left = left->left) {
            for (Node* p = left; p != nullptr; p = p->next) {
                p->left->next = p->right;
                p->right->next = p->next == nullptr ? nullptr : p->next->left;
            }
        }
        return root;
    }
};
```

### Java

```java
class Solution {
    public Node connect(Node root) {
        for (Node left = root; left != null && left.left != null; left = left.left) {
            for (Node p = left; p != null; p = p.next) {
                p.left.next = p.right;
                p.right.next = p.next == null ? null : p.next.left;
            }
        }
        return root;
    }
}
```

## 本地复核

基础解 通过 2 + 64 组、对照解 通过 2 + 64 组、C++ 通过 2 + 5 组、Java 通过 2 + 5 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
