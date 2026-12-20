# 108. 将有序数组转换为二叉搜索树

Hot 100 · 第 42 题 · 二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../102/README.md) · [下一题](../98/README.md)

根据给定有序数组构造一棵高度平衡的二叉搜索树。

**数据范围与要求**　数组含 1 到 10,000 个严格递增的整数，每项的绝对值不超过 10,000。各节点的左右子树高度差不能超过 1，合法树形可以有多种。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 30.84 个百分点，内存击败率低 4.38 个百分点。官网显示的内存均为 20.1 MB，此处按击败率区分。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764028599/) | 31/31 | 0 ms | 100.00% | 20.1 MB | 34.09% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764234039/) | 31/31 | 1 ms | 69.16% | 20.1 MB | 38.47% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764171438/) | 31/31 | 6 ms | 16.61% | 22.5 MB | 53.08% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764187441/) | 31/31 | 3 ms | 85.24% | 22.4 MB | 87.86% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764171503/) | 31/31 | 0 ms | 100.00% | 44.2 MB | 75.83% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764234072/) | 31/31 | 2 ms | 0.66% | 44.3 MB | 45.18% |

</div>

## 每次取有序区间中点

对半开区间 [lo,hi) 取下标中点。用该元素建根，左半开区间构造左子树，右侧从 mid+1 开始构造右子树。

### 手推一例

输入为 `nums = [-4,-2,1,5]`。

一种合法结果（按层列出） `[1,-2,5,-4]`。

用 1 作根，左侧的 −4、−2 建成左子树，右侧的 5 独立成叶。也可以用 −2 作根。合法答案须同时满足中序遍历等于原数组，且每个节点的两侧高度差至多为一。

### 为什么成立

中点左侧都更小、右侧都更大，保证搜索树性质。左右子问题规模至多相差一，按相同方式递归得到的子树高度至多相差一。

时间复杂度为 `O(n)`，辅助空间为 `O(log n) 不含输出`。

### 边界条件

不要切片复制子数组。测试应同时检验中序还原原数组和每个节点的平衡条件，不强求某种固定根值。

### 如何选解法

递归与显式区间栈都可以只传左右下标，避免每层切出新数组。子区间长度为偶数时，选左中点或右中点都能平衡。验收时应当同时检查中序序列与每个节点的高度差，不能只对照某一棵样例树。

### Python 3 · 基础解

```python
class Solution:
    def sortedArrayToBST(self, nums):
        def build(lo, hi):
            if lo >= hi:
                return None
            mid = (lo + hi) // 2
            node = TreeNode(nums[mid])
            node.left = build(lo, mid)
            node.right = build(mid + 1, hi)
            return node

        return build(0, len(nums))
```

## Python 3 · 用区间栈从上向下建树

栈中每项记录一个待填节点及它对应的闭区间。取区间靠左的中点作为根，再给非空的左右区间各建一个孩子。两个子区间的长度最多相差一，递归地保证整棵树高度平衡。时间 O(n)，不计返回树的辅助空间 O(log n)。

### Python 3 · 对照解

```python
class Solution:
    def sortedArrayToBST(self, nums):
        if not nums:
            return None
        root = TreeNode(0)
        stack = [(root, 0, len(nums) - 1)]
        while stack:
            p, lo, hi = stack.pop()
            mid = (lo + hi) // 2
            p.val = nums[mid]
            if lo < mid:
                p.left = TreeNode(0)
                stack.append((p.left, lo, mid - 1))
            if mid < hi:
                p.right = TreeNode(0)
                stack.append((p.right, mid + 1, hi))
        return root
```

## C++ 与 Java 的实现细节

每次取半开区间中点为根，左右区间的长度差至多为一。只传递下标，避免复制数组。时间 O(n)，递归空间 O(log n)。

### C++ · 基础解

```cpp
class Solution {
    TreeNode* build(const vector<int>& a, int l, int r) {
        if (l >= r) return nullptr;
        int m = (l + r) / 2;
        return new TreeNode(a[m], build(a, l, m), build(a, m + 1, r));
    }

public:
    TreeNode* sortedArrayToBST(vector<int>& nums) { return build(nums, 0, nums.size()); }
};
```

## C++ · 按中序顺序消费有序数组

建树时只传递子树大小和数组游标。先用前一半元素建左子树，下一个未读元素便是根，其余元素建右子树。两个子树的节点数相差至多一。单元素直接建叶子，省去空孩子的函数调用。总时间 O(n)，不计结果树的辅助空间 O(log n)。

### C++ · 对照解

```cpp
class Solution {
    TreeNode* build(const int*& next, int size) {
        if (size == 1) return new TreeNode(*next++);
        int left = size / 2;
        TreeNode* a = build(next, left);
        TreeNode* root = new TreeNode(*next++);
        root->left = a;
        int right = size - left - 1;
        if (right) root->right = build(next, right);
        return root;
    }

public:
    TreeNode* sortedArrayToBST(vector<int>& nums) {
        if (nums.empty()) return nullptr;
        const int* next = nums.data();
        return build(next, nums.size());
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private TreeNode build(int[] a, int l, int r) {
        if (l >= r)
            return null;
        int m = (l + r) / 2;
        return new TreeNode(a[m], build(a, l, m), build(a, m + 1, r));
    }
    public TreeNode sortedArrayToBST(int[] nums) {
        return build(nums, 0, nums.length);
    }
}
```

## Java · 用区间栈从上向下建树

栈中每项记录一个待填节点及它对应的闭区间。取区间靠左的中点作为根，再给非空的左右区间各建一个孩子。两个子区间的长度最多相差一，递归地保证整棵树高度平衡。时间 O(n)，不计返回树的辅助空间 O(log n)。

### Java · 对照解

```java
class Solution {
    private static class Part {
        TreeNode node;
        int lo, hi;
        Part(TreeNode node, int lo, int hi) {
            this.node = node;
            this.lo = lo;
            this.hi = hi;
        }
    }
    public TreeNode sortedArrayToBST(int[] nums) {
        if (nums.length == 0) return null;
        TreeNode root = new TreeNode(0);
        Deque<Part> pending = new ArrayDeque<>();
        pending.push(new Part(root, 0, nums.length - 1));
        while (!pending.isEmpty()) {
            Part a = pending.pop();
            int mid = (a.lo + a.hi) / 2;
            TreeNode p = a.node;
            p.val = nums[mid];
            if (a.lo < mid) {
                p.left = new TreeNode(0);
                pending.push(new Part(p.left, a.lo, mid - 1));
            }
            if (mid < a.hi) {
                p.right = new TreeNode(0);
                pending.push(new Part(p.right, mid + 1, a.hi));
            }
        }
        return root;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 128 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 108` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
