# 94. 二叉树的中序遍历

Hot 100 · 第 36 题 · 二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-inorder-traversal/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../146/README.md) · [下一题](../104/README.md)

按左子树、根节点、右子树的顺序返回二叉树节点值。

**数据范围与要求**　有 0 到 100 个节点，节点值在 −100 到 100 之间。空树应得到空序列。进阶要求用迭代完成。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764028347/) | 71/71 | 0 ms | 100.00% | 19.1 MB | 46.91% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764233641/) | 71/71 | 0 ms | 100.00% | 19.1 MB | 50.26% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764170933/) | 71/71 | 0 ms | 100.00% | 10.4 MB | 99.93% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764233681/) | 71/71 | 0 ms | 100.00% | 10.5 MB | 98.32% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764170981/) | 71/71 | 0 ms | 100.00% | 42.4 MB | 85.65% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764233717/) | 71/71 | 0 ms | 100.00% | 42.5 MB | 68.02% |

</div>

## 用中序前驱的空右指针保存回程

当前节点没有左子树时直接访问。否则找左子树最右节点。第一次到达时借用它的空右指针指向当前节点，再进入左子树。沿这条临时边回来时删除它并访问根。

### 手推一例

输入为 `root = [3,1,4,null,2]`。树按层列出，null 表示空位。

输出 `[1,2,3,4]`。

从 3 到左子树，先访问 1，再访问它的右孩子 2，然后回到 3，最后访问 4。使用 Morris 遍历时，2 指回 3 的临时连线必须在返回时拆除。

### 为什么成立

临时边只在原本为空的右指针上建立，第二次遇到同一前驱时必然已经走完左子树。每条原始边只被扫描常数次，所有临时边最终都会拆除。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

遍历过程中树会暂时形成回路。若需要提前返回或并发读树，显式栈通常更合适。

### 如何选解法

显式栈最多保留树高 h 个祖先，树退化成单链时可能达到 n 个。Morris 遍历只借用前驱节点空闲的右指针，额外空间为常数。若使用这种方法，遍历过程必须完整解除临时连接。

### Python 3 · 基础解

```python
class Solution:
    def inorderTraversal(self, root):
        result = []
        node = root
        while node:
            if node.left is None:
                result.append(node.val)
                node = node.right
                continue
            prev = node.left
            while prev.right and prev.right is not node:
                prev = prev.right
            if prev.right is None:
                prev.right = node
                node = node.left
            else:
                prev.right = None
                result.append(node.val)
                node = node.right
        return result
```

## Python 3 · 显式保存还未访问的祖先

先沿左边一直下降，将待访问的祖先放入栈。没有左孩子时，栈顶的左子树已经处理完毕，访问它后转向右子树。每个节点进出栈各一次，时间 O(n)，辅助空间 O(h)，h 为树高。全程不修改树。

### Python 3 · 对照解

```python
class Solution:
    def inorderTraversal(self, root):
        out = []
        stack = []
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            out.append(root.val)
            root = root.right
        return out
```

## C++ 与 Java 的实现细节

Morris 遍历让左子树最右节点临时指回根，第二次遇到这条线索时先拆除再访问根。结束后恢复原树，时间 O(n)，不计输出空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> inorderTraversal(TreeNode* root) {
        vector<int> out;
        while (root != nullptr) {
            if (root->left == nullptr) {
                out.push_back(root->val);
                root = root->right;
            } else {
                TreeNode* p = root->left;
                while (p->right != nullptr && p->right != root) p = p->right;
                if (p->right == nullptr) {
                    p->right = root;
                    root = root->left;
                } else {
                    p->right = nullptr;
                    out.push_back(root->val);
                    root = root->right;
                }
            }
        }
        return out;
    }
};
```

## C++ · 显式保存还未访问的祖先

先沿左边一直下降，将待访问的祖先放入栈。没有左孩子时，栈顶的左子树已经处理完毕，访问它后转向右子树。每个节点进出栈各一次，时间 O(n)，辅助空间 O(h)，h 为树高。全程不修改树。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> inorderTraversal(TreeNode* root) {
        vector<int> out;
        vector<TreeNode*> path;
        while (root || !path.empty()) {
            while (root) {
                path.push_back(root);
                root = root->left;
            }
            root = path.back();
            path.pop_back();
            out.push_back(root->val);
            root = root->right;
        }
        return out;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public List<Integer> inorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        while (root != null) {
            if (root.left == null) {
                out.add(root.val);
                root = root.right;
            } else {
                TreeNode p = root.left;
                while (p.right != null && p.right != root) p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                } else {
                    p.right = null;
                    out.add(root.val);
                    root = root.right;
                }
            }
        }
        return out;
    }
}
```

## Java · 显式保存还未访问的祖先

先沿左边一直下降，将待访问的祖先放入栈。没有左孩子时，栈顶的左子树已经处理完毕，访问它后转向右子树。每个节点进出栈各一次，时间 O(n)，辅助空间 O(h)，h 为树高。全程不修改树。

### Java · 对照解

```java
class Solution {
    public List<Integer> inorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        Deque<TreeNode> path = new ArrayDeque<>();
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            out.add(root.val);
            root = root.right;
        }
        return out;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 4 + 45 组、Python 3 · 对照解 通过 4 + 45 组、C++ · 基础解 通过 4 + 9 组、C++ · 对照解 通过 4 + 9 组、Java · 基础解 通过 4 + 9 组、Java · 对照解 通过 4 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 626 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 94` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
