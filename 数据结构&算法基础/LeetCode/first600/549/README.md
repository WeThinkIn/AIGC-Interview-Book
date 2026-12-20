# 549. 二叉树最长连续序列 II

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-longest-consecutive-sequence-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../548/README.md) · [下一题](../550/README.md)

寻找二叉树中每步恰好加一或始终减一的最长简单路径，允许经过父节点转向另一支。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0549.Binary%20Tree%20Longest%20Consecutive%20Sequence%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 后序合并递增和递减两条链

后序求从每个节点向下的最长递增链与递减链。孩子值大一时只接递增链，小一时只接递减链，处理完即释放孩子状态。

### 为什么成立

任意路径都有唯一的最高节点。以它为中心，一端向下递减，另一端向下递增，反转前一端再拼接即可得到连续路径。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

两侧相加要扣掉一次中心节点。相等的值不能接入任一链，长链用显式栈处理。

### Python 3

```python
class Solution:
    def longestConsecutive(self, root):
        if root is None:
            return 0
        stack = [(root, False)]
        length = {}
        best = 1
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                for c in (node.left, node.right):
                    if c:
                        stack.append((c, False))
                continue
            up = down = 1
            for c in (node.left, node.right):
                if not c:
                    continue
                a, b = length.pop(id(c))
                if c.val == node.val + 1:
                    up = max(up, a + 1)
                if c.val == node.val - 1:
                    down = max(down, b + 1)
            length[id(node)] = (up, down)
            best = max(best, up + down - 1)
        return best
```

## C++ 与 Java 的实现细节

每个节点计算两条向下的链，一条步长为正一，另一条步长为负一，拼接后扣除重复的根。显式后序遍历在父节点处理完时释放孩子记录，避免深链递归。期望时间 O(n)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    int longestConsecutive(TreeNode* root) {
        if (!root) return 0;
        vector<pair<TreeNode*, bool>> st{{root, false}};
        unordered_map<TreeNode*, pair<int, int>> dp;
        int best = 1;
        while (!st.empty()) {
            auto [p, done] = st.back();
            st.pop_back();
            if (!done) {
                st.emplace_back(p, true);
                if (p->left) st.emplace_back(p->left, false);
                if (p->right) st.emplace_back(p->right, false);
                continue;
            }
            int up = 1, down = 1;
            for (auto child : {p->left, p->right})
                if (child) {
                    auto [a, b] = dp.at(child);
                    dp.erase(child);
                    long long d = (long long)child->val - p->val;
                    if (d == 1)
                        up = max(up, a + 1);
                    else if (d == -1)
                        down = max(down, b + 1);
                }
            best = max(best, up + down - 1);
            dp[p] = {up, down};
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int longestConsecutive(TreeNode root) {
        if (root == null) return 0;
        Deque<TreeNode> st = new ArrayDeque<>();
        Map<TreeNode, int[]> dp = new IdentityHashMap<>();
        st.push(root);
        int best = 1;
        while (!st.isEmpty()) {
            TreeNode p = st.peek();
            if (p.left != null && !dp.containsKey(p.left)) {
                st.push(p.left);
                continue;
            }
            if (p.right != null && !dp.containsKey(p.right)) {
                st.push(p.right);
                continue;
            }
            st.pop();
            int up = 1, down = 1;
            for (TreeNode child : new TreeNode[] {p.left, p.right})
                if (child != null) {
                    int[] v = dp.remove(child);
                    long d = (long) child.val - p.val;
                    if (d == 1)
                        up = Math.max(up, v[0] + 1);
                    else if (d == -1)
                        down = Math.max(down, v[1] + 1);
                }
            dp.put(p, new int[] {up, down});
            best = Math.max(best, up + down - 1);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 150 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
