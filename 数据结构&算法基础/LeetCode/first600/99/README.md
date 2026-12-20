# 99. 恢复二叉搜索树

中等 · 算法 · [原题](https://leetcode.cn/problems/recover-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../98/README.md) · [下一题](../100/README.md)

一棵二叉搜索树中两个节点的值被交换，要求恢复原来的值并保留树结构。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/recover-binary-search-tree/submissions/764036427/) | 1919/1919 | 2 ms | 71.82% | 19.2 MB | 93.18% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用 Morris 中序遍历找错位的两个值

借助左子树最右节点的空右指针返回父节点。中序扫描时，首次出现降序对就记录较大的前项，每次出现降序对都更新较小的后项。最后交换这两个值。

### 为什么成立

原中序序列严格升序。交换相邻位置只产生一处降序，交换不相邻位置则在两端各产生一处降序。首次降序的前项和末次降序的后项正好是被交换的值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

不能在找到第二处降序后立即返回。必须完成遍历并拆除所有临时指针，才能保证树结构不变。

### Python 3

```python
class Solution:
    def recoverTree(self, root) -> None:
        first = second = previous = None
        node = root
        while node:
            if node.left:
                pred = node.left
                while pred.right and pred.right is not node:
                    pred = pred.right
                if pred.right is None:
                    pred.right = node
                    node = node.left
                    continue
                pred.right = None
            if previous and previous.val > node.val:
                if first is None:
                    first = previous
                second = node
            previous = node
            node = node.right
        first.val, second.val = second.val, first.val
```

## C++ 与 Java 的实现细节

Morris 中序遍历时记录第一次逆序的前项和最后一次逆序的后项。恢复所有临时指针后交换这两个键，兼容相邻与不相邻的错位。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void recoverTree(TreeNode* root) {
        TreeNode *first = nullptr, *last = nullptr, *prev = nullptr;
        auto visit = [&](TreeNode* p) {
            if (prev && prev->val > p->val) {
                if (!first) first = prev;
                last = p;
            }
            prev = p;
        };
        while (root) {
            if (!root->left) {
                visit(root);
                root = root->right;
            } else {
                auto tail = root->left;
                while (tail->right && tail->right != root) tail = tail->right;
                if (!tail->right) {
                    tail->right = root;
                    root = root->left;
                } else {
                    tail->right = nullptr;
                    visit(root);
                    root = root->right;
                }
            }
        }
        if (first) swap(first->val, last->val);
    }
};
```

### Java

```java
class Solution {
    public void recoverTree(TreeNode root) {
        TreeNode first = null, last = null, prev = null;
        while (root != null) {
            if (root.left != null) {
                TreeNode tail = root.left;
                while (tail.right != null && tail.right != root) tail = tail.right;
                if (tail.right == null) {
                    tail.right = root;
                    root = root.left;
                    continue;
                }
                tail.right = null;
            }
            if (prev != null && prev.val > root.val) {
                if (first == null)
                    first = prev;
                last = root;
            }
            prev = root;
            root = root.right;
        }
        if (first != null) {
            int v = first.val;
            first.val = last.val;
            last.val = v;
        }
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
