# 199. 二叉树的右视图

Hot 100 · 第 45 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-right-side-view/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../230/README.md) · [下一题](../114/README.md)

从二叉树的右侧望过去，依次列出能看到的节点值。

**数据范围与要求**　树中有 0 到 100 个节点，值在 −100 到 100 之间。按深度从上到下输出各层最右边的节点，空树返回空序列。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764028780/) | 217/217 | 0 ms | 100.00% | 18.9 MB | 99.62% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764235418/) | 217/217 | 0 ms | 100.00% | 19.1 MB | 55.01% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764173261/) | 217/217 | 0 ms | 100.00% | 14.5 MB | 96.98% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764235438/) | 217/217 | 0 ms | 100.00% | 14.5 MB | 96.93% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764173290/) | 217/217 | 1 ms | 81.69% | 42.9 MB | 67.00% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764235467/) | 217/217 | 0 ms | 100.00% | 42.9 MB | 78.34% |

</div>

## 每层保留右侧优先遍历时的第一个节点

栈中先压左孩子再压右孩子，保证右孩子先被弹出。若当前深度等于已保存的层数，说明第一次来到这一层，把节点值加入结果。

### 手推一例

输入为 `root = [1,2,3,null,4,null,null,5]`。树按层列出，null 表示空位。

输出 `[1,3,4,5]`。

第 2 层最右节点是 3。它没有孩子，第 3 层只能从左子树看到 4，第 4 层看到 5。沿右指针一直向下会漏掉后两层。

### 为什么成立

在相同深度上，右侧优先的深度遍历会先访问路径上第一个分歧处选择右分支的节点，因此首个访问节点正是这一层的最右节点。

时间复杂度为 `O(n)`，辅助空间为 `O(h) 不含输出`。

### 边界条件

不能只沿根的右孩子走到底。较深一层可能只有左子树里还有节点。

### 如何选解法

从右侧优先做深度优先遍历，每一层遇到的第一个节点就是答案。若从左到右逐层遍历，就取每层最后一个节点。仅沿右孩子一路走会错过右子树比左子树更早结束的情况。

### Python 3 · 基础解

```python
class Solution:
    def rightSideView(self, root):
        stack = [(root, 0)] if root else []
        result = []
        while stack:
            node, d = stack.pop()
            if len(result) == d:
                result.append(node.val)
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return result
```

## Python 3 · 从左到右按层保留最后一个值

每轮开始时，当前列表从左向右列出这一层的全部节点。记录最后一个值，再按相同次序加入各节点的左右孩子。每层最后一个节点恰好是从右侧看到的节点。时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### Python 3 · 对照解

```python
class Solution:
    def rightSideView(self, root):
        layer = [root] if root else []
        right = []
        while layer:
            right.append(layer[-1].val)
            layer = [
                child for node in layer for child in (node.left, node.right) if child
            ]
        return right
```

## C++ 与 Java 的实现细节

从左到右逐层入队，每层开始时队尾即为最右节点。要等整层处理完才读取下一次队尾。时间 O(n)，空间 O(w)，w 为最大层宽。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> rightSideView(TreeNode* root) {
        vector<int> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            out.push_back(q.back()->val);
            for (int size = q.size(); size; size--) {
                auto p = q.front();
                q.pop();
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
        }
        return out;
    }
};
```

## C++ · 按根、右、左的顺序优先访问右侧

在每一层，第一次到达的节点一定最靠右。出栈时先压左孩子，再压右孩子，实现右侧优先的深度优先遍历。当深度恰好等于结果长度时才记录当前值。时间 O(n)，辅助空间 O(h)，h 为树高。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> rightSideView(TreeNode* root) {
        vector<int> result;
        if (!root) return result;
        vector<pair<TreeNode*, int>> stack{{root, 0}};
        while (!stack.empty()) {
            auto [p, d] = stack.back();
            stack.pop_back();
            if (result.size() == d) result.push_back(p->val);
            if (p->left) stack.emplace_back(p->left, d + 1);
            if (p->right) stack.emplace_back(p->right, d + 1);
        }
        return result;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public List<Integer> rightSideView(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        if (root == null)
            return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            out.add(q.getLast().val);
            for (int size = q.size(); size > 0; size--) {
                TreeNode p = q.remove();
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
        }
        return out;
    }
}
```

## Java · 优先访问右子树，按深度记录首个节点

先右后左的深度优先遍历中，同一层最先看到的就是这一层的最右节点。只有当前深度等于已记录的层数时才添加结果。题设节点数不超过 100，递归深度有界。时间 O(n)，辅助空间 O(h)。

### Java · 对照解

```java
class Solution {
    private void scan(TreeNode node, int depth, List<Integer> result) {
        if (node == null) return;
        if (depth == result.size()) result.add(node.val);
        scan(node.right, depth + 1, result);
        scan(node.left, depth + 1, result);
    }
    public List<Integer> rightSideView(TreeNode root) {
        List<Integer> result = new ArrayList<>();
        scan(root, 0, result);
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 4 + 45 组、Python 3 · 对照解 通过 4 + 45 组、C++ · 基础解 通过 4 + 9 组、C++ · 对照解 通过 4 + 9 组、Java · 基础解 通过 4 + 9 组、Java · 对照解 通过 4 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 626 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 199` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
