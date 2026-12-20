# 95. 不同的二叉搜索树 II

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-binary-search-trees-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../94/README.md) · [下一题](../96/README.md)

列出用 1 到 n 各一次构成的所有不同二叉搜索树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/unique-binary-search-trees-ii/submissions/764036230/) | 8/8 | 3 ms | 81.80% | 20.6 MB | 6.26% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 共享不可变树形，再创建独立节点

先按节点总数缓存所有树形。选择左子树大小后，右子树大小也随之确定。组合两边树形，最后按中序范围为每棵树分配新的节点和值。

### 为什么成立

根节点左边有 k 个节点时，根值必然是当前范围中第 k+1 小的值。每棵树都有唯一的左右规模和子树形状，枚举不会重复或遗漏。Cₙ 为第 n 个卡特兰数。

时间复杂度为 `O(n·Cₙ)`，辅助空间为 `O(Cₙ + n)，不含输出`。

### 边界条件

空子树对应一种可组合的选择。若直接复用带值的可变节点，多棵输出树可能共享子树，修改一棵会影响其他树。

### Python 3

```python
from functools import cache


class Solution:
    def generateTrees(self, n: int):
        @cache
        def shapes(size):
            if size == 0:
                return (None,)
            found = []
            for left in range(size):
                for a in shapes(left):
                    for b in shapes(size - 1 - left):
                        found.append((left, a, b))
            return tuple(found)

        def create(shape, start):
            if shape is None:
                return None
            count, a, b = shape
            value = start + count
            return TreeNode(value, create(a, start), create(b, value + 1))

        return [create(shape, 1) for shape in shapes(n)]
```

## C++ 与 Java 的实现细节

逐个枚举根值，再对左右区间生成的子树做笛卡尔积。空区间提供一个空选择，结果可共享只读子树。若把所有结果按独立树展开，规模为 O(nCₙ)，递归深度 O(n)。

### C++

```cpp
class Solution {
    vector<TreeNode*> build(int l, int r) {
        if (l > r) return {nullptr};
        vector<TreeNode*> ans;
        for (int i = l; i <= r; i++) {
            auto left = build(l, i - 1), right = build(i + 1, r);
            for (auto a : left)
                for (auto b : right) ans.push_back(new TreeNode(i, a, b));
        }
        return ans;
    }

public:
    vector<TreeNode*> generateTrees(int n) { return build(1, n); }
};
```

### Java

```java
class Solution {
    private List<TreeNode> build(int l, int r) {
        List<TreeNode> out = new ArrayList<>();
        if (l > r) {
            out.add(null);
            return out;
        }
        for (int i = l; i <= r; i++) {
            List<TreeNode> left = build(l, i - 1), right = build(i + 1, r);
            for (TreeNode a : left)
                for (TreeNode b : right) out.add(new TreeNode(i, a, b));
        }
        return out;
    }
    public List<TreeNode> generateTrees(int n) {
        return build(1, n);
    }
}
```

## 本地复核

Python 3 通过 2 + 8 组、C++ 通过 2 + 6 组、Java 通过 2 + 6 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
