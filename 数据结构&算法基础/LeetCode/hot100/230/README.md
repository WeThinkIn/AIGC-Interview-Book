# 230. 二叉搜索树中第 K 小的元素

Hot 100 · 第 44 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../98/README.md) · [下一题](../199/README.md)

返回二叉搜索树中第 k 小的值。

**数据范围与要求**　二叉搜索树有 1 到 10,000 个节点，节点值为 0 到 10,000。k 从 1 开始，保证不超过节点总数。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 66.67 个百分点，内存击败率低 12.04 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 58.59 个百分点，内存击败率低 17.00 个百分点。若优先内存，可看[第三解](Extended.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764028712/) | 94/94 | 0 ms | 100.00% | 22.2 MB | 11.13% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764235638/) | 94/94 | 2 ms | 33.33% | 22.1 MB | 23.17% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764173458/) | 94/94 | 0 ms | 100.00% | 23.8 MB | 98.45% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764235657/) | 94/94 | 1 ms | 13.01% | 24 MB | 43.46% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764173505/) | 94/94 | 1 ms | 41.23% | 46.2 MB | 22.29% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764235675/) | 94/94 | 0 ms | 100.00% | 46.2 MB | 19.93% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764237502/) | 94/94 | 1 ms | 41.41% | 46.1 MB | 36.94% |

</div>

## 中序访问第 k 次立即停止

压入整条左链，每弹出一个节点就将 k 减一。第一次减到零时返回节点值，尚未访问的右侧部分无需继续遍历。

### 手推一例

输入为 `root = [5,2,8,1,3]`，`k = 3`。树按层列出，null 表示空位。

输出 `3`。

中序访问依次得到 1、2、3、5、8。读到 3 时计数器从 1 变为 0，显式栈版本此时即可结束。

### 为什么成立

中序遍历恰好按升序弹出节点。停止时已经弹出 k 个节点，尚留在栈里的节点数至多为 h，所以所有压栈和出栈操作合计为 O(h+k)。

时间复杂度为 `O(h+k)`，辅助空间为 `O(h)`。

### 边界条件

树可能退化成链，h 不一定是对数级。若需频繁查询，可以为每个节点额外维护子树大小。

### 如何选解法

单次查询可用中序栈，访问到第 k 项就结束，时间 O(h+k)，辅助空间 O(h)。Morris 遍历可以节省栈，但命中后仍要恢复未拆除的临时连接。若频繁查询并更新树，可维护平衡搜索树的子树大小，按左子树节点数决定下一步方向。

### Python 3 · 基础解

```python
class Solution:
    def kthSmallest(self, root, k: int):
        stack = []
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            k -= 1
            if not k:
                return root.val
            root = root.right
```

## Python 3 · 用 Morris 遍历省去显式栈

中序遍历的第 k 个节点就是第 k 小的值。借用左子树最右节点的空右指针记录返回路径。即使已经找到答案也必须继续走完，才能恢复每一条临时连线。时间 O(n)，辅助空间 O(1)。k 较小时，允许提前退出的栈版本往往更快。

### Python 3 · 对照解

```python
class Solution:
    def kthSmallest(self, root, k: int):
        answer = None
        while root:
            if root.left:
                p = root.left
                while p.right and p.right is not root:
                    p = p.right
                if not p.right:
                    p.right = root
                    root = root.left
                    continue
                p.right = None
            k -= 1
            if k == 0:
                answer = root.val
            root = root.right
        return answer
```

## C++ 与 Java 的实现细节

二叉搜索树的中序遍历按值递增，弹出第 k 个节点即可提前返回。时间 O(h+k)，栈空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
public:
    int kthSmallest(TreeNode* root, int k) {
        vector<TreeNode*> stack;
        while (root || !stack.empty()) {
            while (root) {
                stack.push_back(root);
                root = root->left;
            }
            root = stack.back();
            stack.pop_back();
            if (--k == 0) return root->val;
            root = root->right;
        }
        return 0;
    }
};
```

## C++ · 用 Morris 遍历省去显式栈

中序遍历的第 k 个节点就是第 k 小的值。借用左子树最右节点的空右指针记录返回路径。即使已经找到答案也必须继续走完，才能恢复每一条临时连线。时间 O(n)，辅助空间 O(1)。k 较小时，允许提前退出的栈版本往往更快。

### C++ · 对照解

```cpp
class Solution {
public:
    int kthSmallest(TreeNode* root, int k) {
        int answer = 0;
        while (root) {
            if (root->left) {
                auto p = root->left;
                while (p->right && p->right != root)
                    p = p->right;
                if (!p->right) {
                    p->right = root;
                    root = root->left;
                    continue;
                }
                p->right = nullptr;
            }
            if (--k == 0) answer = root->val;
            root = root->right;
        }
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int kthSmallest(TreeNode root, int k) {
        Deque<TreeNode> path = new ArrayDeque<>();
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            if (--k == 0)
                return root.val;
            root = root.right;
        }
        throw new IllegalArgumentException();
    }
}
```

## Java · 用可增长的引用数组实现中序栈

一路压入左子树后，栈顶就是下一个最小值。通过下标移动栈顶，找到第 k 项便停止，无需改动输入树。栈满时按容量翻倍扩展，时间 O(h+k)，辅助空间 O(h)。

### Java · 对照解

```java
class Solution {
    public int kthSmallest(TreeNode root, int k) {
        TreeNode[] stack = new TreeNode[32];
        int top = 0;
        while (root != null || top != 0) {
            while (root != null) {
                if (top == stack.length) stack = Arrays.copyOf(stack, 2 * top);
                stack[top++] = root;
                root = root.left;
            }
            TreeNode current = stack[--top];
            if (--k == 0) return current.val;
            root = current.right;
        }
        throw new IllegalArgumentException("Invalid rank");
    }
}
```

## Java · 用中序线索代替栈，并在返回前恢复树

遇到有左孩子的节点，先找左子树的最右节点。第一次到达时，把这个前驱空闲的右指针临时接回当前节点，随后进入左子树。第二次到达时解除连接，访问当前节点。没有左孩子时立即访问。第 k 个被访问的值就是答案。命中时若上层仍有临时连接，继续遍历直到这些指针都已复原。最坏时间 O(n)，辅助空间 O(1)。临时改写指针的版本适用于可以独占这棵树的场景。

### Java · 第三解

```java
class Solution {
    public int kthSmallest(TreeNode root, int k) {
        int remaining = k, result = 0, open = 0;
        while (root != null) {
            if (root.left != null) {
                TreeNode pred = root.left;
                while (pred.right != null && pred.right != root)
                    pred = pred.right;
                if (pred.right == null) {
                    pred.right = root;
                    ++open;
                    root = root.left;
                    continue;
                }
                pred.right = null;
                --open;
            }
            if (remaining > 0 && --remaining == 0) result = root.val;
            if (remaining == 0 && open == 0) return result;
            root = root.right;
        }
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组、Java · 第三解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 4,081 组输入用于[专项测试](../check_trees.py)。在 Hot 100 目录运行 `python3 -B check_trees.py --only 230` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
