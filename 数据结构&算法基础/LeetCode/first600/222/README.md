# 222. 完全二叉树的节点个数

中等 · 算法 · [原题](https://leetcode.cn/problems/count-complete-tree-nodes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../221/README.md) · [下一题](../223/README.md)

求完全二叉树的节点总数，避免遍历每个节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/count-complete-tree-nodes/submissions/764042683/) | 18/18 | 0 ms | 100.00% | 23.4 MB | 63.40% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每次排除一棵满二叉树

用最左路径的长度确定高度 h。若右子树有 h−1 层，左子树已满，否则右子树是高 h−2 的满树。一次计入满树和当前根，只向另一边继续。

### 为什么成立

完全二叉树的末层节点从左向右填入。右侧一旦进入末层，左侧必已填满。若右侧没有进入末层，它的此前各层都已填满。

时间复杂度为 `O(log² n)`，辅助空间为 `O(1)`。

### 边界条件

高度按节点层数计。单节点时右侧为空，仍会进入第一个分支，恰好计入根。

### Python 3

```python
class Solution:
    def countNodes(self, root):
        def height(node):
            h = 0
            while node:
                h += 1
                node = node.left
            return h

        ans = 0
        h = height(root)
        while root:
            if height(root.right) == h - 1:
                ans += 1 << (h - 1)
                root = root.right
            else:
                ans += 1 << (h - 2)
                root = root.left
            h -= 1
        return ans
```

## C++ 与 Java 的实现细节

比较左右子树的最左深度。相等时左边是满树，否则右边是满树。计入满树和根之后只走另一边。完全二叉树上耗时 O(log² n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int countNodes(TreeNode* root) {
        int total = 0;
        while (root != nullptr) {
            int a = 0, b = 0;
            for (TreeNode* p = root->left; p != nullptr; p = p->left)
                a++;
            for (TreeNode* p = root->right; p != nullptr; p = p->left)
                b++;
            if (a == b) {
                total += 1 << a;
                root = root->right;
            } else {
                total += 1 << b;
                root = root->left;
            }
        }
        return total;
    }
};
```

### Java

```java
class Solution {
    public int countNodes(TreeNode root) {
        int total = 0;
        while (root != null) {
            int a = 0, b = 0;
            for (TreeNode p = root.left; p != null; p = p.left)
                a++;
            for (TreeNode p = root.right; p != null; p = p.left)
                b++;
            if (a == b) {
                total += 1 << a;
                root = root.right;
            } else {
                total += 1 << b;
                root = root.left;
            }
        }
        return total;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
