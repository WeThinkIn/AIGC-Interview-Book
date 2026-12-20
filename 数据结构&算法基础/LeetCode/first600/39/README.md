# 39. 组合总和

中等 · 算法 · [原题](https://leetcode.cn/problems/combination-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../38/README.md) · [下一题](../40/README.md)

给定不同的正整数，每个数可重复使用，找和为目标的所有不同组合。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764029317/) | 160/160 | 3 ms | 92.46% | 19.3 MB | 76.21% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764168704/) | 160/160 | 0 ms | 100.00% | 13.8 MB | 92.43% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764168754/) | 160/160 | 4 ms | 32.83% | 45.3 MB | 19.64% |

</div>

## 只沿不下降的候选下标搜索

候选排序后递归维护剩余目标。选中下标 j 时，下一层仍从 j 开始。当前数超过剩余目标时，后面更大的数也不可能选，直接停止这一层。

### 为什么成立

每种组合都能写成唯一的非降序列。下标不回退排除了换序重复，允许停在原下标则保留了重复选取。m 是候选数，T 是实际搜索节点数，Z 是结果中总元素数。第一项计入候选数组的排序成本。

时间复杂度为 `O(m log m + m·T + Z) 上界`，辅助空间为 `O(m + target/min(candidates))`。

### 边界条件

若下一层从 j+1 开始会漏掉重复使用同一个数的答案。正数条件保证递归深度不超过目标除以最小候选值。

### Python 3

```python
class Solution:
    def combinationSum(self, candidates, target):
        candidates.sort()
        path, result = [], []

        def search(start, remaining):
            if not remaining:
                result.append(path.copy())
                return
            for j in range(start, len(candidates)):
                x = candidates[j]
                if x > remaining:
                    break
                path.append(x)
                search(j, remaining - x)
                path.pop()

        search(0, target)
        return result
```

## C++ 与 Java 的实现细节

对排好序的候选值按非降顺序选取。递归时允许继续使用当前下标，值超过剩余目标后结束该层。时间取决于搜索节点和结果总长，递归深度至多为目标值除以最小候选值。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> combinationSum(vector<int>& candidates, int target) {
        sort(candidates.begin(), candidates.end());
        vector<vector<int>> ans;
        vector<int> stack;
        auto dfs = [&](auto&& self, int start, int left) -> void {
            if (!left) {
                ans.push_back(stack);
                return;
            }
            for (int i = start; i < candidates.size() && candidates[i] <= left; ++i) {
                stack.push_back(candidates[i]);
                self(self, i, left - candidates[i]);
                stack.pop_back();
            }
        };
        dfs(dfs, 0, target);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private void search(int[] a, int i, int left, List<Integer> path, List<List<Integer>> out) {
        if (left == 0) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int j = i; j < a.length && a[j] <= left; ++j) {
            path.add(a[j]);
            search(a, j, left - a[j], path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> ans = new ArrayList<>();
        search(candidates, 0, target, new ArrayList<>(), ans);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
