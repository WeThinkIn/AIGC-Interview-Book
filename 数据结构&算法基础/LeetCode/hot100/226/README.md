# 226. 翻转二叉树

Hot 100 · 第 38 题 · 二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/invert-binary-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../104/README.md) · [下一题](../101/README.md)

原地把二叉树翻转成镜像，返回原根节点。

**数据范围与要求**　有 0 到 100 个节点，节点值在 −100 到 100 之间。每个节点都要交换自己的左右子树，空子树也参与交换。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764028448/) | 77/77 | 0 ms | 100.00% | 19.2 MB | 20.36% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764235566/) | 77/77 | 0 ms | 100.00% | 18.9 MB | 96.11% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764173391/) | 77/77 | 0 ms | 100.00% | 12.1 MB | 90.53% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764235595/) | 77/77 | 0 ms | 100.00% | 12.2 MB | 55.10% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764173430/) | 77/77 | 0 ms | 100.00% | 42.2 MB | 66.88% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764235622/) | 77/77 | 0 ms | 100.00% | 42.4 MB | 19.55% |

</div>

## 逐个节点交换两棵子树

用栈遍历所有非空节点。弹出节点后把左右引用同时交换，再把两个孩子依次压栈。

### 手推一例

输入为 `root = [1,2,3,4,null,null,5]`。树按层列出，null 表示空位。

结果树（按层列出） `[1,3,2,5,null,null,4]`。

根节点先交换 2 与 3。原本在 3 右边的 5 随后成为它的左孩子，原本在 2 左边的 4 成为它的右孩子。只交换第一层还不够。

### 为什么成立

一棵树的镜像由根、右子树的镜像和左子树的镜像组成。先交换根处两条边，再对子树做相同操作，归纳可知得到整树镜像。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

不要先赋值给左指针再从它读旧值。两次连续翻转应恢复每一条原始边。

### 如何选解法

交换左右子树的次序不影响最终结果，但会影响待访问节点的存储量。逐层处理的队列受最大层宽限制，沿路径处理的栈受树高限制。直接交换孩子引用可以保留每个原节点的身份。

### Python 3 · 基础解

```python
class Solution:
    def invertTree(self, root):
        stack = [root] if root else []
        while stack:
            node = stack.pop()
            node.left, node.right = node.right, node.left
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        return root
```

## Python 3 · 按层交换左右子树

从根开始，每次取出一个节点就交换它的左右孩子，再把非空孩子放入队列。交换不改变父子关系，每个节点恰好被处理一次。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### Python 3 · 对照解

```python
from collections import deque


class Solution:
    def invertTree(self, root):
        if not root:
            return None
        q = deque([root])
        while q:
            p = q.popleft()
            p.left, p.right = p.right, p.left
            if p.left:
                q.append(p.left)
            if p.right:
                q.append(p.right)
        return root
```

## C++ 与 Java 的实现细节

先反转左右子树，再交换两侧引用。只需要保存已反转的左子树根，全部节点都在原树上重接。时间 O(n)，递归空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
public:
    TreeNode* invertTree(TreeNode* root) {
        if (root == nullptr) return nullptr;
        TreeNode* left = invertTree(root->left);
        root->left = invertTree(root->right);
        root->right = left;
        return root;
    }
};
```

## C++ · 按层交换左右子树

从根开始，每次取出一个节点就交换它的左右孩子，再把非空孩子放入队列。交换不改变父子关系，每个节点恰好被处理一次。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### C++ · 对照解

```cpp
class Solution {
public:
    TreeNode* invertTree(TreeNode* root) {
        if (!root) return root;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            auto node = q.front();
            q.pop();
            swap(node->left, node->right);
            if (node->left) q.push(node->left);
            if (node->right) q.push(node->right);
        }
        return root;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public TreeNode invertTree(TreeNode root) {
        if (root == null)
            return null;
        TreeNode left = invertTree(root.left);
        root.left = invertTree(root.right);
        root.right = left;
        return root;
    }
}
```

## Java · 按层交换左右子树

从根开始，每次取出一个节点就交换它的左右孩子，再把非空孩子放入队列。交换不改变父子关系，每个节点恰好被处理一次。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### Java · 对照解

```java
class Solution {
    public TreeNode invertTree(TreeNode root) {
        if (root == null) return root;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            TreeNode node = q.remove();
            TreeNode old = node.left;
            node.left = node.right;
            node.right = old;
            if (node.left != null) q.add(node.left);
            if (node.right != null) q.add(node.right);
        }
        return root;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 626 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 226` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
