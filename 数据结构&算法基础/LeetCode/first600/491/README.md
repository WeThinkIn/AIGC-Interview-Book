# 491. 非递减子序列

中等 · 算法 · [原题](https://leetcode.cn/problems/non-decreasing-subsequences/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../490/README.md) · [下一题](../492/README.md)

列出长度至少为二的所有不同非递减子序列。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/non-decreasing-subsequences/submissions/764052111/) | 58/58 | 18 ms | 69.73% | 25.2 MB | 9.18% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/non-decreasing-subsequences/submissions/764160600/) | 58/58 | 24 ms | 17.99% | 28.3 MB | 5.04% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 同层按值去重的子序列回溯

固定已选前缀，从后方依次寻找不小于末尾的元素。同一递归层中，相同值只在第一次出现时展开。

### 为什么成立

前缀相同且下一值相同时，使用更早的位置能够保留更长的后缀，因此涵盖所有较晚选法。每层按值去重便不会重复输出同一个数值序列。

时间复杂度为 `O(n·2ⁿ)`，辅助空间为 `O(n²)，不计输出`。

### 边界条件

去重集合只在同一层生效。进入下一层后仍可继续选择同值元素。

### Python 3 · 基础解

```python
class Solution:
    def findSubsequences(self, nums):
        out = []
        path = []

        def visit(start):
            if len(path) >= 2:
                out.append(path[:])
            used = set()
            for i in range(start, len(nums)):
                x = nums[i]
                if x in used or (path and x < path[-1]):
                    continue
                used.add(x)
                path.append(x)
                visit(i + 1)
                path.pop()

        visit(0)
        return out
```

## 按末尾值扩展不同序列集合

从只含空序列的集合开始。每读一个数，从末项不超过它的已有序列生成新序列，批量加入集合。

每个非递减子序列可以按是否使用当前位置分成两类。未使用的保留在原集合，使用的由合法前缀追加当前数得到，元组集合自动合并相同结果。

时间为 O(n²·2ⁿ) 上界，辅助空间为 O(n·2ⁿ)。必须先生成本轮候选再更新集合，防止一个下标被重复使用。最终排除空串和单项。

### Python 3 · 对照解

```python
class Solution:
    def findSubsequences(self, nums):
        seq = {()}
        for x in nums:
            seq.update([p + (x,) for p in seq if not p or p[-1] <= x])
        return [list(p) for p in seq if len(p) > 1]
```

## C++ 与 Java 的实现细节

在每个递归深度内只选取每个值的第一次出现。更早的下标拥有所有后续选择，因而不会漏解。长度至少二就复制当前路径。含输出时间 O(n·2^n)，固定值域下辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> findSubsequences(vector<int>& nums) {
        vector<vector<int>> ans;
        vector<int> path;
        auto dfs = [&](auto&& self, int start) -> void {
            if (path.size() >= 2) ans.push_back(path);
            bool seen[201] = {};
            for (int i = start; i < nums.size(); i++) {
                int x = nums[i];
                if ((!path.empty() && x < path.back()) || seen[x + 100]) continue;
                seen[x + 100] = true;
                path.push_back(x);
                self(self, i + 1);
                path.pop_back();
            }
        };
        dfs(dfs, 0);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private void dfs(int[] a, int start, List<Integer> path, List<List<Integer>> ans) {
        if (path.size() >= 2) ans.add(new ArrayList<>(path));
        boolean[] seen = new boolean[201];
        for (int i = start; i < a.length; i++) {
            int x = a[i];
            if ((!path.isEmpty() && x < path.get(path.size() - 1)) || seen[x + 100]) continue;
            seen[x + 100] = true;
            path.add(x);
            dfs(a, i + 1, path, ans);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> findSubsequences(int[] nums) {
        List<List<Integer>> ans = new ArrayList<>();
        dfs(nums, 0, new ArrayList<>(), ans);
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
