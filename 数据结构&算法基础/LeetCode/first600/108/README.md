# 108. 将有序数组转换为二叉搜索树

简单 · 算法 · [原题](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../107/README.md) · [下一题](../109/README.md)

把严格递增数组变成高度平衡的二叉搜索树，允许多个合法形状。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764028599/) | 31/31 | 0 ms | 100.00% | 20.1 MB | 34.09% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764171438/) | 31/31 | 6 ms | 16.61% | 22.5 MB | 53.08% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764171503/) | 31/31 | 0 ms | 100.00% | 44.2 MB | 75.83% |

</div>

## 每次取有序区间中点

对半开区间 [lo,hi) 取下标中点。用该元素建根，左半开区间构造左子树，右侧从 mid+1 开始构造右子树。

### 为什么成立

中点左侧都更小、右侧都更大，保证搜索树性质。左右子问题规模至多相差一，按相同方式递归得到的子树高度至多相差一。

时间复杂度为 `O(n)`，辅助空间为 `O(log n) 不含输出`。

### 边界条件

不要切片复制子数组。测试应同时检验中序还原原数组和每个节点的平衡条件，不强求某种固定根值。

### Python 3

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

## C++ 与 Java 的实现细节

每次取半开区间中点为根，左右区间的长度差至多为一。只传递下标，避免复制数组。时间 O(n)，递归空间 O(log n)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
