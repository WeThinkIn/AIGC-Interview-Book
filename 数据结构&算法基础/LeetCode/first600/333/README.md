# 333. 最大二叉搜索子树

中等 · 算法 · [原题](https://leetcode.cn/problems/largest-bst-subtree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../332/README.md) · [下一题](../334/README.md)

求二叉树中本身满足二叉搜索树性质的最大完整子树节点数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0333.Largest%20BST%20Subtree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 后序合并子树的最小值、最大值与规模

对每个子树记录最小值、最大值和节点数。若左侧最大值小于根且右侧最小值大于根，就合并信息，否则写入阻止祖先继续合并的无效边界。

### 为什么成立

合法子树必须两侧各自合法并满足严格的根值界限。无效边界会让父层比较失败，已发现的合法后代仍通过全局最大值保留。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

空子树的最小值取正无穷、最大值取负无穷，与无效子树的界限正好相反。

### Python 3

```python
class Solution:
    def largestBSTSubtree(self, root):
        if not root:
            return 0
        q = [root]
        for u in q:
            if u.left:
                q.append(u.left)
            if u.right:
                q.append(u.right)
        inf = float("inf")
        empty = (inf, -inf, 0)
        cache = {}
        best = 0
        for u in reversed(q):
            a, b, c = cache.pop(u.left, empty)
            x, y, z = cache.pop(u.right, empty)
            if b < u.val < x:
                size = c + z + 1
                best = max(best, size)
                cache[u] = (min(a, u.val), max(y, u.val), size)
            else:
                cache[u] = (-inf, inf, 0)
        return best
```

## C++ 与 Java 的实现细节

每个节点向上返回整棵子树的最小值、最大值和合法节点数。左右任一无效或越过当前键时把节点数置为负，合法时更新全局最大值。使用宽整数哨兵表示空树。时间 O(n)，递归栈 O(h)。

### C++

```cpp
class Solution {
public:
    int largestBSTSubtree(TreeNode* root) {
        struct State {
            long long lo, hi;
            int size;
        };
        int best = 0;
        auto dfs = [&](auto&& self, TreeNode* p) -> State {
            if (!p) return {LLONG_MAX, LLONG_MIN, 0};
            State l = self(self, p->left), r = self(self, p->right);
            if (l.size < 0 || r.size < 0 || l.hi >= p->val || r.lo <= p->val) return {0, 0, -1};
            int count = 1 + l.size + r.size;
            best = max(count, best);
            return {min(l.lo, (long long)p->val), max(r.hi, (long long)p->val), count};
        };
        dfs(dfs, root);
        return best;
    }
};
```

### Java

```java
class Solution {
    private long[] dfs(TreeNode p, int[] best) {
        if (p == null) return new long[] {Long.MAX_VALUE, Long.MIN_VALUE, 0};
        long[] l = dfs(p.left, best), r = dfs(p.right, best);
        if (l[2] < 0 || r[2] < 0 || l[1] >= p.val || r[0] <= p.val) return new long[] {0, 0, -1};
        int count = (int) (l[2] + r[2] + 1);
        best[0] = Math.max(best[0], count);
        return new long[] {Math.min(l[0], p.val), Math.max(r[1], p.val), count};
    }
    public int largestBSTSubtree(TreeNode root) {
        int[] best = new int[1];
        dfs(root, best);
        return best[0];
    }
}
```

## 本地复核

Python 3 通过 3 项断言、C++ 通过 0 + 3 组、Java 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
