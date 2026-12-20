# 437. 路径总和 III

中等 · 算法 · [原题](https://leetcode.cn/problems/path-sum-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../436/README.md) · [下一题](../438/README.md)

统计树中向下延伸、节点值之和等于目标的路径条数，起点和终点都可以在树内部。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764028930/) | 130/130 | 5 ms | 68.93% | 19.6 MB | 89.47% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只统计当前根路径上的前缀和

沿根到当前节点维护前缀和 S。进入节点时，查找前缀 S−target 在当前祖先路径上的出现次数，再登记 S。退出节点时撤销这次登记。

### 为什么成立

每个满足条件的祖先前缀都唯一确定一个以当前节点结尾的区间。退出时减回计数，保证其他分支的前缀不会被误用。删除归零键后，字典只保留当前路径的信息。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(h)`。

### 边界条件

初始前缀和零必须计一次，才能覆盖从根出发的路径。全零链上长度为 n 时应有 n(n+1)/2 条目标为零的路径。

### Python 3

```python
class Solution:
    def pathSum(self, root, targetSum):
        prefixes = {0: 1}
        result = 0
        stack = [(root, 0, False)] if root else []
        while stack:
            node, total, leave = stack.pop()
            if leave:
                prefixes[total] -= 1
                if prefixes[total] == 0:
                    del prefixes[total]
                continue
            total += node.val
            result += prefixes.get(total - targetSum, 0)
            prefixes[total] = prefixes.get(total, 0) + 1
            stack.append((node, total, True))
            if node.right:
                stack.append((node.right, total, False))
            if node.left:
                stack.append((node.left, total, False))
        return result
```

## C++ 与 Java 的实现细节

哈希表只保留当前祖先路径上的 64 位前缀和。进入节点前先查差值，离开时撤销本次计数，避免串到兄弟子树。期望时间 O(n)，空间 O(h)。

### C++

```cpp
class Solution {
    int visit(TreeNode* p, long long sum, int target, unordered_map<long long, int>& count) {
        if (!p) return 0;
        sum += p->val;
        auto it = count.find(sum - target);
        int ans = it == count.end() ? 0 : it->second;
        ++count[sum];
        ans += visit(p->left, sum, target, count);
        ans += visit(p->right, sum, target, count);
        if (--count[sum] == 0) count.erase(sum);
        return ans;
    }

public:
    int pathSum(TreeNode* root, int targetSum) {
        unordered_map<long long, int> count{{0, 1}};
        return visit(root, 0, targetSum, count);
    }
};
```

### Java

```java
class Solution {
    private int visit(TreeNode p, long sum, int target, Map<Long, Integer> count) {
        if (p == null)
            return 0;
        sum += p.val;
        int ans = count.getOrDefault(sum - target, 0);
        count.merge(sum, 1, Integer::sum);
        ans += visit(p.left, sum, target, count);
        ans += visit(p.right, sum, target, count);
        int v = count.get(sum) - 1;
        if (v == 0)
            count.remove(sum);
        else
            count.put(sum, v);
        return ans;
    }
    public int pathSum(TreeNode root, int targetSum) {
        Map<Long, Integer> count = new HashMap<>();
        count.put(0L, 1);
        return visit(root, 0L, targetSum, count);
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
