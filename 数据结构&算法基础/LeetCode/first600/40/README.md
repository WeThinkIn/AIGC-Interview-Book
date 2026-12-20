# 40. 组合总和 II

中等 · 算法 · [原题](https://leetcode.cn/problems/combination-sum-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../39/README.md) · [下一题](../41/README.md)

给定可能含重复值的正数数组，找出所有和为目标的不同组合，每个位置至多使用一次。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/combination-sum-ii/submissions/764033939/) | 176/176 | 1 ms | 90.14% | 19.5 MB | 9.46% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只跳过同一层的重复候选

排序后从左到右选择，选中 j 后只递归到 j+1 及更右边的位置。同一层若这个数与前一个已试过的数相同，就跳过它。

### 为什么成立

同层选择较早的相同值可以使用更靠后的全部元素，已覆盖较晚选择可能产生的结果。下层仍可选择下一份相同值。T 为搜索节点数，Z 为输出元素总数。

时间复杂度为 `O(n log n + n·T + Z) 上界`，辅助空间为 `O(n)，不含输出`。

### 边界条件

比较条件要用 j 大于当前起点。无条件跳过重复值会漏掉 [1, 1, 6] 这类结果。

### Python 3

```python
class Solution:
    def combinationSum2(self, candidates: list[int], target: int) -> list[list[int]]:
        candidates.sort()
        path, answer = [], []

        def visit(start, left):
            if left == 0:
                answer.append(path.copy())
                return
            for j in range(start, len(candidates)):
                x = candidates[j]
                if x > left:
                    break
                if j > start and x == candidates[j - 1]:
                    continue
                path.append(x)
                visit(j + 1, left - x)
                path.pop()

        visit(0, target)
        return answer
```

## C++ 与 Java 的实现细节

排序后只跳过同一递归层重复的值。进入下一层从后一个下标开始，既能选取多个相同数，又不会重复使用同一位置。最坏时间 O(n·2ⁿ)，辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> combinationSum2(vector<int>& candidates, int target) {
        sort(candidates.begin(), candidates.end());
        vector<vector<int>> ans;
        vector<int> path;
        auto search = [&](auto&& self, int start, int balance) -> void {
            if (!balance) {
                ans.push_back(path);
                return;
            }
            for (int i = start; i < candidates.size() && candidates[i] <= balance; i++) {
                if (i > start && candidates[i] == candidates[i - 1]) continue;
                path.push_back(candidates[i]);
                self(self, i + 1, balance - candidates[i]);
                path.pop_back();
            }
        };
        search(search, 0, target);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private void dfs(
        int[] a, int first, int goal, List<Integer> path, List<List<Integer>> out) {
        if (goal == 0) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int i = first; i < a.length && a[i] <= goal; i++) {
            if (i > first && a[i] == a[i - 1])
                continue;
            path.add(a[i]);
            dfs(a, i + 1, goal - a[i], path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> combinationSum2(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> out = new ArrayList<>();
        dfs(candidates, 0, target, new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
