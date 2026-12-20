# 98. 验证二叉搜索树

中等 · 算法 · [原题](https://leetcode.cn/problems/validate-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../97/README.md) · [下一题](../99/README.md)

判断二叉树是否满足严格的二叉搜索树性质，重复值不合法。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764028649/) | 87/87 | 1 ms | 48.00% | 20.6 MB | 68.13% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764032308/) | 87/87 | 0 ms | 100.00% | 20.8 MB | 34.85% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764171020/) | 87/87 | 0 ms | 100.00% | 21.4 MB | 86.67% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764171077/) | 87/87 | 1 ms | 23.90% | 44.6 MB | 30.86% |

</div>

## 检查中序遍历是否严格递增

使用显式栈沿左侧下降。每次弹出节点时检查它是否严格大于前一次访问的值，完成后转向右子树。

### 为什么成立

对于任一节点，整棵左子树在它之前被访问，整棵右子树在它之后被访问。全序列严格递增等价于每棵子树都满足全局大小关系。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

只把节点与父亲比较会漏掉越过祖先边界的值。使用 None 标记尚无前驱，避免最小整数与哨兵相撞。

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

### C++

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

### Java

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

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
