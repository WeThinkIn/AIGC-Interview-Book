# 216. 组合总和 III

中等 · 算法 · [原题](https://leetcode.cn/problems/combination-sum-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../215/README.md) · [下一题](../217/README.md)

从一到九中选出 k 个互异正整数，找出和为 n 的所有组合。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/combination-sum-iii/submissions/764042401/) | 19/19 | 0 ms | 100.00% | 19.1 MB | 54.80% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 枚举固定长度的递增组合

按递增下标依次生成 k 元组，计算总和，只将命中目标的元组转成列表。

### 为什么成立

每个合法集合都有唯一的严格递增排列，组合枚举恰好生成一次这种排列。总和筛选保留所有且仅有符合条件的结果。

时间复杂度为 `O(k · C(9,k))`，辅助空间为 `O(k)，不计答案`。

### 边界条件

候选数字总共九个，中间组合至多 126 种。即使目标不在可行区间，结果也自然为空。

### Python 3

```python
from itertools import combinations


class Solution:
    def combinationSum3(self, k, n):
        return [list(c) for c in combinations(range(1, 10), k) if sum(c) == n]
```

## C++ 与 Java 的实现细节

只向更大的数字递归。若最小可取和已超限，或最大的若干数仍凑不够，就立即回退。最多考察 2^9 个子集，复制每个结果还需 O(k)，递归和路径占 O(k)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> combinationSum3(int k, int n) {
        vector<vector<int>> out;
        vector<int> path;
        auto dfs = [&](auto&& self, int start, int left, int sum) -> void {
            if (!left) {
                if (!sum) out.push_back(path);
                return;
            }
            if (left * (2 * start + left - 1) > 2 * sum || left * (19 - left) < 2 * sum) return;
            for (int x = start; x <= 10 - left && x <= sum; x++) {
                path.push_back(x);
                self(self, x + 1, left - 1, sum - x);
                path.pop_back();
            }
        };
        dfs(dfs, 1, k, n);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(int start, int left, int sum, List<Integer> path, List<List<Integer>> out) {
        if (left == 0) {
            if (sum == 0) out.add(new ArrayList<>(path));
            return;
        }
        if (left * (2 * start + left - 1) > 2 * sum || left * (19 - left) < 2 * sum) return;
        for (int x = start; x <= 10 - left && x <= sum; x++) {
            path.add(x);
            dfs(x + 1, left - 1, sum - x, path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> combinationSum3(int k, int n) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(1, k, n, new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 480 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
