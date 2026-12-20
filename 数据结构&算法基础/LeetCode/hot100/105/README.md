# 105. 从前序与中序遍历序列构造二叉树

Hot 100 · 第 47 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../114/README.md) · [下一题](../437/README.md)

根据同一棵树的前序遍历和中序遍历重建这棵二叉树。

**数据范围与要求**　两个长度相同的序列各有 1 到 3,000 项，取值在 −3,000 到 3,000 之间。给定遍历合法且值互不重复，根在中序序列中的位置唯一。

Python 3 本次推荐[对照解](variant.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764028877/) | 203/203 | 2 ms | 90.52% | 20.1 MB | 98.81% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764233942/) | 203/203 | 2 ms | 90.62% | 20.1 MB | 98.89% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764171326/) | 203/203 | 0 ms | 100.00% | 26.2 MB | 99.81% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764233981/) | 203/203 | 2 ms | 80.79% | 26.6 MB | 81.26% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764171375/) | 203/203 | 2 ms | 99.11% | 44.7 MB | 91.96% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764234015/) | 203/203 | 3 ms | 35.50% | 45.9 MB | 40.09% |

</div>

## 用中序游标判断何时从左子树返回

前序依次创建节点，栈记录尚未匹配中序位置的祖先。栈顶若不等于中序当前值，下个前序节点属于它的左侧。若相等，连续弹出已完成左子树的祖先，再把新节点接到最后弹出的祖先右侧。

### 手推一例

输入为 `preorder = [4,2,1,3,7]`，`inorder = [1,2,3,4,7]`。

结果树（按层列出） `[4,2,7,1,3]`。

先序首项 4 是根。中序中 4 左边有三个数，所以接下来的先序片段 [2,1,3] 全部属于左子树。右子树只剩 7，左子树继续以 2 为根拆分。

### 为什么成立

中序访问根之前必须完成左子树，因而游标首次指向栈顶值就标志着该节点的左侧已经结束。每个节点只压栈一次且最多弹出一次。

时间复杂度为 `O(n)`，辅助空间为 `O(h) 不含输出`。

### 边界条件

重复值会使游标无法唯一识别祖先。对于单链形状，用迭代重建可以避免 Python 递归深度限制。

### 如何选解法

中序下标表能在常数期望时间定位子树的分界，前提是节点值互异。若沿着前序建树、按中序依次关闭已经完成的左子树，只需保存仍可能接入右孩子的祖先。倾斜树上使用迭代方式能避开深递归。

### Python 3 · 基础解

```python
class Solution:
    def buildTree(self, preorder, inorder):
        if not preorder:
            return None
        root = TreeNode(preorder[0])
        stack = [root]
        pos = 0
        for i in range(1, len(preorder)):
            node = TreeNode(preorder[i])
            if stack[-1].val != inorder[pos]:
                stack[-1].left = node
            else:
                while stack and stack[-1].val == inorder[pos]:
                    parent = stack.pop()
                    pos += 1
                parent.right = node
            stack.append(node)
        return root
```

## Python 3 · 借助中序下标显式划分左右子树

题目保证节点值互不相同。先建立值到中序下标的映射，栈中每个待建子树记录根的先序下标和中序区间。若左侧有 L 个节点，左子树的根紧随当前根，右子树的根在先序中向后跳 L+1 位即可找到。使用哈希表，平均时间 O(n)，辅助空间 O(n)，无需依靠递归深度。

### Python 3 · 对照解

```python
class Solution:
    def buildTree(self, preorder, inorder):
        if not preorder:
            return None
        idx = {x: i for i, x in enumerate(inorder)}
        root = TreeNode(preorder[0])
        todo = [(root, 0, 0, len(inorder))]
        while todo:
            p, start, lo, hi = todo.pop()
            mid = idx[p.val]
            if mid + 1 < hi:
                j = start + mid - lo + 1
                p.right = TreeNode(preorder[j])
                todo.append((p.right, j, mid + 1, hi))
            if lo < mid:
                p.left = TreeNode(preorder[start + 1])
                todo.append((p.left, start + 1, lo, mid))
        return root
```

## C++ 与 Java 的实现细节

按前序创建节点。当栈顶与当前中序值相等时，连续弹出已经处理完左侧的祖先，下个节点应接到最后弹出的祖先右侧。时间 O(n)，辅助空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
public:
    TreeNode* buildTree(vector<int>& preorder, vector<int>& inorder) {
        if (preorder.empty()) return nullptr;
        auto root = new TreeNode(preorder[0]);
        vector<TreeNode*> stack{root};
        int j = 0;
        for (int i = 1; i < preorder.size(); i++) {
            auto parent = stack.back();
            auto child = new TreeNode(preorder[i]);
            if (parent->val != inorder[j])
                parent->left = child;
            else {
                while (!stack.empty() && stack.back()->val == inorder[j]) {
                    parent = stack.back();
                    stack.pop_back();
                    j++;
                }
                parent->right = child;
            }
            stack.push_back(child);
        }
        return root;
    }
};
```

## C++ · 借助中序下标显式划分左右子树

题目保证节点值互不相同。先建立值到中序下标的映射，栈中每个待建子树记录根的先序下标和中序区间。若左侧有 L 个节点，左子树的根紧随当前根，右子树的根在先序中向后跳 L+1 位即可找到。使用哈希表，平均时间 O(n)，辅助空间 O(n)，无需依靠递归深度。

### C++ · 对照解

```cpp
class Solution {
public:
    TreeNode* buildTree(vector<int>& preorder, vector<int>& inorder) {
        if (preorder.empty()) return nullptr;
        unordered_map<int, int> pos;
        int n = inorder.size();
        pos.reserve(n);
        for (int i = 0; i < n; i++)
            pos[inorder[i]] = i;
        TreeNode* root = new TreeNode(preorder[0]);
        struct Part {
            TreeNode* node;
            int start, lo, hi;
        };
        vector<Part> todo{{root, 0, 0, n}};
        while (!todo.empty()) {
            auto [node, start, lo, hi] = todo.back();
            todo.pop_back();
            int mid = pos.at(node->val);
            if (mid + 1 < hi) {
                int j = start + mid - lo + 1;
                node->right = new TreeNode(preorder[j]);
                todo.push_back({node->right, j, mid + 1, hi});
            }
            if (lo < mid) {
                node->left = new TreeNode(preorder[start + 1]);
                todo.push_back({node->left, start + 1, lo, mid});
            }
        }
        return root;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public TreeNode buildTree(int[] preorder, int[] inorder) {
        if (preorder.length == 0)
            return null;
        TreeNode root = new TreeNode(preorder[0]);
        Deque<TreeNode> stack = new ArrayDeque<>();
        stack.push(root);
        int j = 0;
        for (int i = 1; i < preorder.length; i++) {
            TreeNode parent = stack.peek(), child = new TreeNode(preorder[i]);
            if (parent.val != inorder[j])
                parent.left = child;
            else {
                while (!stack.isEmpty() && stack.peek().val == inorder[j]) {
                    parent = stack.pop();
                    j++;
                }
                parent.right = child;
            }
            stack.push(child);
        }
        return root;
    }
}
```

## Java · 借助中序下标显式划分左右子树

题目保证节点值互不相同。先建立值到中序下标的映射，栈中每个待建子树记录根的先序下标和中序区间。若左侧有 L 个节点，左子树的根紧随当前根，右子树的根在先序中向后跳 L+1 位即可找到。使用哈希表，平均时间 O(n)，辅助空间 O(n)，无需依靠递归深度。

### Java · 对照解

```java
class Solution {
    private static class Part {
        TreeNode node;
        int start, lo, hi;
        Part(TreeNode node, int start, int lo, int hi) {
            this.node = node;
            this.start = start;
            this.lo = lo;
            this.hi = hi;
        }
    }
    public TreeNode buildTree(int[] preorder, int[] inorder) {
        int n = preorder.length;
        if (n == 0) return null;
        Map<Integer, Integer> pos = new HashMap<>(n * 2);
        for (int i = 0; i < n; i++)
            pos.put(inorder[i], i);
        TreeNode root = new TreeNode(preorder[0]);
        Deque<Part> todo = new ArrayDeque<>();
        todo.push(new Part(root, 0, 0, n));
        while (!todo.isEmpty()) {
            Part part = todo.pop();
            TreeNode node = part.node;
            int mid = pos.get(node.val), lo = part.lo, hi = part.hi, start = part.start;
            if (mid + 1 < hi) {
                int j = start + mid - lo + 1;
                node.right = new TreeNode(preorder[j]);
                todo.push(new Part(node.right, j, mid + 1, hi));
            }
            if (lo < mid) {
                node.left = new TreeNode(preorder[start + 1]);
                todo.push(new Part(node.left, start + 1, lo, mid));
            }
        }
        return root;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 625 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 105` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
