# 98. 验证二叉搜索树

Hot 100 · 第 43 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/validate-binary-search-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../108/README.md) · [下一题](../230/README.md)

判断二叉树是否满足严格的二叉搜索树性质，重复值不合法。

**数据范围与要求**　有 1 到 10,000 个节点，节点值可以等于有符号 32 位整数的上下界。左子树所有值都要严格小于当前值，右子树则要严格大于它。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 52.00 个百分点，内存击败率低 33.28 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764028649/) | 87/87 | 1 ms | 48.00% | 20.6 MB | 68.13% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764032308/) | 87/87 | 0 ms | 100.00% | 20.8 MB | 34.85% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764171020/) | 87/87 | 0 ms | 100.00% | 21.4 MB | 86.67% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764233747/) | 87/87 | 1 ms | 10.03% | 21.9 MB | 5.14% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764171077/) | 87/87 | 1 ms | 23.90% | 44.6 MB | 30.86% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764187395/) | 87/87 | 0 ms | 100.00% | 44.5 MB | 41.95% |

</div>

## 检查中序遍历是否严格递增

使用显式栈沿左侧下降。每次弹出节点时检查它是否严格大于前一次访问的值，完成后转向右子树。

### 手推一例

输入为 `root = [5,3,9,null,6]`。树按层列出，null 表示空位。

输出 `false`。

6 是 3 的右孩子，局部看满足大小关系。但它仍在 5 的左子树中，中序遍历出现 6、5 的下降，违反整棵树的搜索性质。

### 为什么成立

对于任一节点，整棵左子树在它之前被访问，整棵右子树在它之后被访问。全序列严格递增等价于每棵子树都满足全局大小关系。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

只把节点与父亲比较会漏掉越过祖先边界的值。使用 None 标记尚无前驱，避免最小整数与哨兵相撞。

### 如何选解法

中序遍历可以只保留前一个值，发现当前值小于或等于它就停止。沿路径传递上下界也能提前排除非法节点。若节点值可能取到有符号整数上下限，边界应当使用更宽的类型，或单独表示还没有边界。

### Python 3 · 基础解

```python
class Solution:
    def isValidBST(self, root):
        stack = []
        prev = None
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            if prev is not None and root.val <= prev:
                return False
            prev = root.val
            root = root.right
        return True
```

## 在栈中携带祖先给出的开区间

每个节点带有由祖先约束得到的开区间。访问左孩子时替换上界，访问右孩子时替换下界，某个值落在区间外即可返回。

当前节点通过检查后，其值会收紧对应一侧的原有边界。沿任一路径传递的两个边界已经覆盖全部祖先限制。

时间为 O(n)，辅助空间为 O(h)。边界必须严格排除相等值。h 为树高，显式栈可处理单边长链。

### Python 3 · 对照解

```python
class Solution:
    def isValidBST(self, root):
        stack = [(root, None, None)]
        while stack:
            node, lo, hi = stack.pop()
            x = node.val
            if (lo is not None and x <= lo) or (hi is not None and x >= hi):
                return False
            if node.right:
                stack.append((node.right, x, hi))
            if node.left:
                stack.append((node.left, lo, x))
        return True
```

## C++ 与 Java 的实现细节

中序遍历必须严格递增。用比 32 位有符号整数更小的 64 位初值保留最小整数作为合法节点。时间 O(n)，空间 O(h)，h 为树高。

### C++ · 基础解

```cpp
class Solution {
public:
    bool isValidBST(TreeNode* root) {
        vector<TreeNode*> path;
        long long prev = LLONG_MIN;
        while (root || !path.empty()) {
            while (root) {
                path.push_back(root);
                root = root->left;
            }
            root = path.back();
            path.pop_back();
            if (root->val <= prev) return false;
            prev = root->val;
            root = root->right;
        }
        return true;
    }
};
```

## C++ · 为每个节点保留所有祖先施加的开区间

从根到当前节点的每次左转都会收紧上界，右转会收紧下界。当前节点必须严格位于上下界之间，因而能发现和远祖相冲突的值。用比 int 宽的边界容纳极端节点值。时间 O(n)，辅助空间 O(h)，h 是树高。

### C++ · 对照解

```cpp
class Solution {
public:
    bool isValidBST(TreeNode* root) {
        if (!root) return true;
        struct Range {
            TreeNode* p;
            long long lo, hi;
        };
        vector<Range> todo{{root, LLONG_MIN, LLONG_MAX}};
        while (!todo.empty()) {
            auto [p, lo, hi] = todo.back();
            todo.pop_back();
            if (p->val <= lo || p->val >= hi) return false;
            if (p->left) todo.push_back({p->left, lo, p->val});
            if (p->right) todo.push_back({p->right, p->val, hi});
        }
        return true;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean isValidBST(TreeNode root) {
        Deque<TreeNode> path = new ArrayDeque<>();
        long prev = Long.MIN_VALUE;
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            if (root.val <= prev)
                return false;
            prev = root.val;
            root = root.right;
        }
        return true;
    }
}
```

## Java · 把祖先施加的上下界沿路径传下去

在区间 (low, high) 内检查当前值，再以它收紧子树边界。上下界用 long，避免把最小或最大的 int 节点误判为越界。单孩子链按循环推进，超过限定的分叉深度后改用带上下界的显式栈。每个节点处理一次，时间 O(n)，辅助空间 O(h)。

### Java · 对照解

```java
class Solution {
    private boolean valid(TreeNode node, long low, long high, int limit) {
        while (node != null) {
            int value = node.val;
            if (value <= low || value >= high) return false;
            if (node.left == null) {
                low = value;
                node = node.right;
            } else if (node.right == null) {
                high = value;
                node = node.left;
            } else {
                if (limit == 0) return iterative(node, low, high);
                if (!valid(node.left, low, value, limit - 1)) return false;
                low = value;
                node = node.right;
            }
        }
        return true;
    }
    private static class Bound {
        TreeNode node;
        long low, high;
        Bound(TreeNode n, long lo, long hi) {
            node = n;
            low = lo;
            high = hi;
        }
    }
    private boolean iterative(TreeNode root, long low, long high) {
        Deque<Bound> todo = new ArrayDeque<>();
        todo.push(new Bound(root, low, high));
        while (!todo.isEmpty()) {
            Bound b = todo.pop();
            int v = b.node.val;
            if (v <= b.low || v >= b.high) return false;
            if (b.node.left != null) todo.push(new Bound(b.node.left, b.low, v));
            if (b.node.right != null) todo.push(new Bound(b.node.right, v, b.high));
        }
        return true;
    }
    public boolean isValidBST(TreeNode root) {
        return valid(root, Long.MIN_VALUE, Long.MAX_VALUE, 128);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 46 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 4,081 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 98` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
