# 101. 对称二叉树

Hot 100 · 第 39 题 · 二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/symmetric-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../226/README.md) · [下一题](../543/README.md)

判断一棵二叉树能否沿根节点的中轴镜像重合。

**数据范围与要求**　树非空，最多 1,000 个节点，节点值在 −100 到 100 之间。镜像位置既要值相同，也要同时存在或同时为空。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 88.39 个百分点，内存击败率低 19.59 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764028486/) | 201/201 | 0 ms | 100.00% | 19.1 MB | 85.94% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764233778/) | 201/201 | 0 ms | 100.00% | 19.3 MB | 18.97% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764171133/) | 201/201 | 0 ms | 100.00% | 18.1 MB | 64.05% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764233810/) | 201/201 | 1 ms | 4.42% | 18.4 MB | 11.10% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764171183/) | 201/201 | 0 ms | 100.00% | 43.1 MB | 19.67% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764233843/) | 201/201 | 1 ms | 11.61% | 43 MB | 39.26% |

</div>

## 成对比较镜像位置

用栈保存需要互为镜像的节点对。两者都为空可以继续，只有一个为空就失败。值相同的非空节点再拆成外侧一对和内侧一对。

### 手推一例

输入为 `root = [1,2,2,null,3,null,3]`。树按层列出，null 表示空位。

输出 `false`。

根的两个孩子同为 2，下一步应比较左边 2 的右孩子和右边 2 的左孩子。一个是 3，另一个为空，所以这棵树不对称。

### 为什么成立

两棵非空子树互为镜像，当且仅当根值相同且两对交叉子树分别互为镜像。逐层检查正好覆盖这些必要且充分的条件。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

只检查每层的值是否回文，会忽略空孩子方向。两个值相同的右孩子未必互为镜像。

### 如何选解法

成对比较镜像节点时，某对只有一个为空就能立即返回。只保存各层的非空数值会丢失形状信息。例如左右两棵子树都只有左孩子，即使值完全相同，整棵树也不对称。

### Python 3 · 基础解

```python
class Solution:
    def isSymmetric(self, root):
        stack = [(root.left, root.right)] if root else []
        while stack:
            a, b = stack.pop()
            if a is None or b is None:
                if a is not b:
                    return False
                continue
            if a.val != b.val:
                return False
            stack.append((a.left, b.right))
            stack.append((a.right, b.left))
        return True
```

## Python 3 · 逐层检查镜像位置

每次取出一对互为镜像的节点。两个空位彼此匹配，只有一个空位或值不同就立即失败。检查通过后，外侧孩子配成一对，内侧孩子配成另一对。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### Python 3 · 对照解

```python
from collections import deque


class Solution:
    def isSymmetric(self, root):
        if not root:
            return True
        q = deque([(root.left, root.right)])
        while q:
            a, b = q.popleft()
            if a is b:
                continue
            if a is None or b is None or a.val != b.val:
                return False
            q.append((a.left, b.right))
            q.append((a.right, b.left))
        return True
```

## C++ 与 Java 的实现细节

成对访问左右对称的两个位置，先比较空值与键值，再交叉比较内、外两对子树。时间 O(n)，栈空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
    bool mirror(TreeNode* a, TreeNode* b) {
        if (!a || !b) return a == b;
        return a->val == b->val && mirror(a->left, b->right) && mirror(a->right, b->left);
    }

public:
    bool isSymmetric(TreeNode* root) { return !root || mirror(root->left, root->right); }
};
```

## C++ · 逐层检查镜像位置

每次取出一对互为镜像的节点。两个空位彼此匹配，只有一个空位或值不同就立即失败。检查通过后，外侧孩子配成一对，内侧孩子配成另一对。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### C++ · 对照解

```cpp
class Solution {
public:
    bool isSymmetric(TreeNode* root) {
        if (!root) return true;
        queue<pair<TreeNode*, TreeNode*>> q;
        q.emplace(root->left, root->right);
        while (!q.empty()) {
            auto [a, b] = q.front();
            q.pop();
            if (a == b) continue;
            if (!a || !b || a->val != b->val) return false;
            q.emplace(a->left, b->right);
            q.emplace(a->right, b->left);
        }
        return true;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private boolean mirror(TreeNode a, TreeNode b) {
        if (a == null || b == null)
            return a == b;
        return a.val == b.val && mirror(a.left, b.right) && mirror(a.right, b.left);
    }
    public boolean isSymmetric(TreeNode root) {
        return root == null || mirror(root.left, root.right);
    }
}
```

## Java · 逐层检查镜像位置

每次取出一对互为镜像的节点。两个空位彼此匹配，只有一个空位或值不同就立即失败。检查通过后，外侧孩子配成一对，内侧孩子配成另一对。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### Java · 对照解

```java
class Solution {
    public boolean isSymmetric(TreeNode root) {
        if (root == null) return true;
        Deque<TreeNode[]> q = new ArrayDeque<>();
        q.add(new TreeNode[] {root.left, root.right});
        while (!q.isEmpty()) {
            TreeNode[] pair = q.remove();
            TreeNode a = pair[0], b = pair[1];
            if (a == b) continue;
            if (a == null || b == null || a.val != b.val) return false;
            q.add(new TreeNode[] {a.left, b.right});
            q.add(new TreeNode[] {a.right, b.left});
        }
        return true;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,250 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 101` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
