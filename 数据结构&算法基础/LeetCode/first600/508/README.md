# 508. 出现次数最多的子树元素和

中等 · 算法 · [原题](https://leetcode.cn/problems/most-frequent-subtree-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../507/README.md) · [下一题](../509/README.md)

求所有子树和中出现最频繁的值。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/most-frequent-subtree-sum/submissions/764053005/) | 58/58 | 9 ms | 7.26% | 21.4 MB | 22.11% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/most-frequent-subtree-sum/submissions/764147475/) | 58/58 | 5 ms | 37.21% | 21.9 MB | 5.32% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 后序合并子树和并计数

显式栈区分进入与退出节点。退出时取走两个孩子的子树和，加上当前值并更新频次表。

### 为什么成立

孩子的退出一定在父节点之前，且每棵非空子树只由它的根代表一次，汇总频次因此与实际出现次数相符。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(n)`。

### 边界条件

空孩子贡献零，但它不算一棵需要计数的子树。显式栈也适用于退化的长链。

### Python 3 · 基础解

```python
from collections import Counter


class Solution:
    def findFrequentTreeSum(self, root):
        if not root:
            return []
        todo = [(root, False)]
        sums = {}
        freq = Counter()
        while todo:
            node, done = todo.pop()
            if done:
                s = node.val + sums.pop(node.left, 0) + sums.pop(node.right, 0)
                freq[s] += 1
                sums[node] = s
            else:
                todo.append((node, True))
                if node.right:
                    todo.append((node.right, False))
                if node.left:
                    todo.append((node.left, False))
        top = max(freq.values())
        return [s for s, k in freq.items() if k == top]
```

## 逆序汇总子树并集中计数

先把孩子追加到列表尾部，保证父节点在孩子之前。再反向处理，保存每个节点的子树和，统一统计频次。

逆序遍历时两个孩子的和均已确定。左右子树不相交，连同当前值相加就得到整棵子树的和。每个节点恰好贡献一次。

时间为 O(n) 期望，辅助空间为 O(n)。空孩子贡献零，但空树本身不写入频次表。相同子树和可能来自不同结构。

### Python 3 · 对照解

```python
from collections import Counter


class Solution:
    def findFrequentTreeSum(self, root):
        if not root:
            return []
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        totals = {None: 0}
        sums = []
        for node in reversed(order):
            value = node.val + totals[node.left] + totals[node.right]
            totals[node] = value
            sums.append(value)
        counts = Counter(sums)
        best = max(counts.values())
        return [v for v, f in counts.items() if f == best]
```

## C++ 与 Java 的实现细节

后序遍历先得到两棵子树之和，再加当前节点值作为哈希表的键。每棵子树投一票，第二遍扫描频次表取并列最高项。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> findFrequentTreeSum(TreeNode* root) {
        unordered_map<int, int> count;
        int best = 0;
        auto dfs = [&](auto&& self, TreeNode* p) -> int {
            if (!p) return 0;
            int left = self(self, p->left), right = self(self, p->right);
            int s = left + right + p->val;
            best = max(best, ++count[s]);
            return s;
        };
        dfs(dfs, root);
        vector<int> out;
        for (auto [sum, num] : count)
            if (num == best) out.push_back(sum);
        return out;
    }
};
```

### Java

```java
class Solution {
    private int dfs(TreeNode p, Map<Integer, Integer> count) {
        if (p == null) return 0;
        int sum = p.val + dfs(p.left, count) + dfs(p.right, count);
        count.merge(sum, 1, Integer::sum);
        return sum;
    }
    public int[] findFrequentTreeSum(TreeNode root) {
        Map<Integer, Integer> count = new HashMap<>();
        dfs(root, count);
        int best = 0;
        for (int x : count.values())
            best = Math.max(best, x);
        int size = 0;
        for (int x : count.values())
            if (x == best) size++;
        int[] out = new int[size];
        int k = 0;
        for (var p : count.entrySet())
            if (p.getValue() == best) out[k++] = p.getKey();
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
