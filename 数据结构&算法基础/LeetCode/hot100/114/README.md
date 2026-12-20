# 114. 二叉树展开为链表

Hot 100 · 第 46 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../199/README.md) · [下一题](../105/README.md)

把二叉树展开为一条由原树节点串成的单链。

**数据范围与要求**　最多 2,000 个节点，空树也合法，值在 −100 到 100 之间。按先序排列原节点，将左指针全部置空，用右指针连接下一项。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764028827/) | 225/225 | 0 ms | 100.00% | 19.2 MB | 88.50% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764234103/) | 225/225 | 0 ms | 100.00% | 19.3 MB | 54.99% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764171558/) | 225/225 | 0 ms | 100.00% | 17.1 MB | 76.79% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764234133/) | 225/225 | 0 ms | 100.00% | 17.2 MB | 49.91% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764171592/) | 225/225 | 0 ms | 100.00% | 43.5 MB | 20.55% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764234163/) | 225/225 | 1 ms | 31.30% | 43.6 MB | 5.72% |

</div>

## 把旧右子树接到左子树的最右端

若当前节点有左子树，找到左子树沿右指针走到的末端，把原右子树接在那里。然后把左子树移到右边并清空左引用，沿新的右边继续。

### 手推一例

输入为 `root = [1,2,5,3,4,null,6]`。树按层列出，null 表示空位。

原地展开后的树（按层列出） `[1,null,2,null,3,null,4,null,5,null,6]`。

左子树的最右节点是 4，把原右子树 5 → 6 接在它后面。将左子树移到右边后继续处理节点 2，最终沿右指针读出 1、2、3、4、5、6。所有左指针均为空。

### 为什么成立

先序要求先完整访问左子树，再访问原右子树。把后者挂在左子树右侧末端的空位上，可以让原左子树中的节点都先出现。寻找前驱时，每条被扫描的原右边只属于一段这样的右链。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

先覆盖右指针会丢失原右子树。测试要检查所有左指针都为空且节点对象顺序与原先序一致。

### 如何选解法

若只允许常量辅助空间，可把原右子树接到左子树最右节点之后，再把左子树移到右边。使用显式栈时则先保存原孩子，再让右指针指向先序遍历的下一个节点。两种方式都需要把所有左指针清空。

### Python 3 · 基础解

```python
class Solution:
    def flatten(self, root) -> None:
        node = root
        while node:
            if node.left:
                tail = node.left
                while tail.right:
                    tail = tail.right
                tail.right = node.right
                node.right, node.left = node.left, None
            node = node.right
```

## Python 3 · 沿先序顺序连接相邻节点

先把右孩子再把左孩子压栈，这样出栈顺序就是先序。保存好两个孩子之后，当前节点的右指针指向下一个将出栈的节点，左指针清空。每个节点只入栈一次，时间 O(n)，辅助空间 O(h)，h 是树高。

### Python 3 · 对照解

```python
class Solution:
    def flatten(self, root) -> None:
        stack = [root] if root else []
        while stack:
            p = stack.pop()
            if p.right:
                stack.append(p.right)
            if p.left:
                stack.append(p.left)
            p.left = None
            p.right = stack[-1] if stack else None
```

## C++ 与 Java 的实现细节

把原右子树挂到左子树最右节点之后，再把左子树整体搬到右侧，沿右链继续。每条边被扫描常数次，时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    void flatten(TreeNode* root) {
        while (root != nullptr) {
            if (root->left != nullptr) {
                TreeNode* tail = root->left;
                while (tail->right != nullptr) tail = tail->right;
                tail->right = root->right;
                root->right = root->left;
                root->left = nullptr;
            }
            root = root->right;
        }
    }
};
```

## C++ · 沿先序顺序连接相邻节点

先把右孩子再把左孩子压栈，这样出栈顺序就是先序。保存好两个孩子之后，当前节点的右指针指向下一个将出栈的节点，左指针清空。每个节点只入栈一次，时间 O(n)，辅助空间 O(h)，h 是树高。

### C++ · 对照解

```cpp
class Solution {
public:
    void flatten(TreeNode* root) {
        if (!root) return;
        vector<TreeNode*> path{root};
        while (!path.empty()) {
            auto p = path.back();
            path.pop_back();
            if (p->right) path.push_back(p->right);
            if (p->left) path.push_back(p->left);
            p->left = nullptr;
            p->right = path.empty() ? nullptr : path.back();
        }
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public void flatten(TreeNode root) {
        while (root != null) {
            if (root.left != null) {
                TreeNode tail = root.left;
                while (tail.right != null) tail = tail.right;
                tail.right = root.right;
                root.right = root.left;
                root.left = null;
            }
            root = root.right;
        }
    }
}
```

## Java · 沿先序顺序连接相邻节点

先把右孩子再把左孩子压栈，这样出栈顺序就是先序。保存好两个孩子之后，当前节点的右指针指向下一个将出栈的节点，左指针清空。每个节点只入栈一次，时间 O(n)，辅助空间 O(h)，h 是树高。

### Java · 对照解

```java
class Solution {
    public void flatten(TreeNode root) {
        if (root == null) return;
        Deque<TreeNode> path = new ArrayDeque<>();
        path.push(root);
        while (!path.isEmpty()) {
            TreeNode p = path.pop();
            if (p.right != null) path.push(p.right);
            if (p.left != null) path.push(p.left);
            p.left = null;
            p.right = path.peek();
        }
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 626 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 114` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
