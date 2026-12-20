# 114. 二叉树展开为链表

中等 · 算法 · [原题](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../113/README.md) · [下一题](../115/README.md)

按照先序遍历的节点次序，把二叉树原地改成仅使用右指针的单链。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764028827/) | 225/225 | 0 ms | 100.00% | 19.2 MB | 88.50% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764171558/) | 225/225 | 0 ms | 100.00% | 17.1 MB | 76.79% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764171592/) | 225/225 | 0 ms | 100.00% | 43.5 MB | 20.55% |

</div>

## 把旧右子树接到左子树的最右端

若当前节点有左子树，找到左子树沿右指针走到的末端，把原右子树接在那里。然后把左子树移到右边并清空左引用，沿新的右边继续。

### 为什么成立

先序要求先完整访问左子树，再访问原右子树。把后者挂在左子树右侧末端的空位上，可以让原左子树中的节点都先出现。寻找前驱时，每条被扫描的原右边只属于一段这样的右链。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

先覆盖右指针会丢失原右子树。测试要检查所有左指针都为空且节点对象顺序与原先序一致。

### Python 3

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

## C++ 与 Java 的实现细节

把原右子树挂到左子树最右节点之后，再把左子树整体搬到右侧，沿右链继续。每条边被扫描常数次，时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
