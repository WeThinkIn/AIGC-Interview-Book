# 39. 组合总和

Hot 100 · 第 58 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/combination-sum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../17/README.md) · [下一题](../22/README.md)

从候选数中选若干项，使总和恰好等于目标值，列出所有不同组合。

**数据范围与要求**　有 1 到 30 个互不相同的候选数，每个都在 2 到 40 之间，可重复使用。目标为 1 到 40，题目保证有效组合少于 150 个。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 19.77 个百分点，内存击败率低 11.52 个百分点。官网显示的内存均为 19.3 MB，此处按击败率区分。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[第三解](Extended.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764029317/) | 160/160 | 3 ms | 92.46% | 19.3 MB | 76.21% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764231295/) | 160/160 | 4 ms | 72.69% | 19.3 MB | 87.73% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764168704/) | 160/160 | 0 ms | 100.00% | 13.8 MB | 92.43% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764231336/) | 160/160 | 6 ms | 22.43% | 15.4 MB | 25.81% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764168754/) | 160/160 | 4 ms | 32.83% | 45.3 MB | 19.64% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764187001/) | 160/160 | 3 ms | 74.01% | 45.1 MB | 61.84% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764237659/) | 160/160 | 1 ms | 100.00% | 44.9 MB | 82.90% |

</div>

## 只沿不下降的候选下标搜索

候选排序后递归维护剩余目标。选中下标 j 时，下一层仍从 j 开始。当前数超过剩余目标时，后面更大的数也不可能选，直接停止这一层。

### 手推一例

输入为 `candidates = [2,3,5]`，`target = 8`。

一种合法输出 `[[2,2,2,2],[2,3,3],[3,5]]`。

选入 2 后允许继续选 2，因而能得到四个 2。若先选了 3，后面只选不小于 3 的数，这样 [3,5] 与 [5,3] 不会重复出现。

### 为什么成立

每种组合都能写成唯一的非降序列。下标不回退排除了换序重复，允许停在原下标则保留了重复选取。m 是候选数，T 是实际搜索节点数，Z 是结果中总元素数。第一项计入候选数组的排序成本。

时间复杂度为 `O(m log m + m·T + Z) 上界`，辅助空间为 `O(m + target/min(candidates))`。

### 边界条件

若下一层从 j+1 开始会漏掉重复使用同一个数的答案。正数条件保证递归深度不超过目标除以最小候选值。

### 如何选解法

只需要目标和的答案时，按递增下标搜索可以减少重复路径，遇到剩余量过小就停止。按和保存组合便于复用较小目标的结果，但要同时保存中间组合。候选数均为正数是两种方法能够终止的关键。

### Python 3 · 基础解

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

## Python 3 · 按总和保存已经构成的组合

先按候选数递增处理，每一轮再按总和递增。把当前数接到更小总和的所有组合之后，既允许重复使用它，又保证每个组合只按一种顺序生成。若候选数有 m 个，目标为 T，所有中间组合与答案的总长度为 S，时间 O(m log m + mT + S)，含中间结果的空间 O(m+T+S)。

### Python 3 · 对照解

```python
class Solution:
    def combinationSum(self, candidates, target):
        ways = [[] for _ in range(target + 1)]
        ways[0] = [[]]
        for x in sorted(candidates):
            for total in range(x, target + 1):
                ways[total].extend(row + [x] for row in ways[total - x])
        return ways[-1]
```

## C++ 与 Java 的实现细节

对候选数组原地排序，每次递归继续使用当前下标，遇到超过剩余目标的数就结束本层。设 m 为候选数，T 为实际访问的递归节点数，Z 为输出的元素总数，D 为目标值除以最小候选值后向下取整的结果。时间上界为 O(m log m + m·T + Z)，路径及递归栈占 O(D) 空间，另需计入排序的工作空间。

### C++ · 基础解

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

## C++ · 按总和保存已经构成的组合

先按候选数递增处理，每一轮再按总和递增。把当前数接到更小总和的所有组合之后，既允许重复使用它，又保证每个组合只按一种顺序生成。若候选数有 m 个，目标为 T，所有中间组合与答案的总长度为 S，时间 O(m log m + mT + S)，含中间结果的空间 O(m+T+S)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> combinationSum(vector<int>& candidates, int target) {
        sort(candidates.begin(), candidates.end());
        vector<vector<vector<int>>> ways(target + 1);
        ways[0].emplace_back();
        for (int x : candidates) {
            for (int s = x; s <= target; s++) {
                for (const auto& row : ways[s - x]) {
                    auto& output = ways[s].emplace_back();
                    output.reserve(row.size() + 1);
                    output.insert(output.end(), row.begin(), row.end());
                    output.push_back(x);
                }
            }
        }
        return std::move(ways[target]);
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 优先枚举可用的大数，末尾用整除判定

候选数互不相同，按降序决定每个数使用多少次，路径天然没有排列重复。剩下最小数时，只需看余量能否整除它。数组保存当前路径，输出时才创建列表。设最小数为 m，有 k 个候选数，访问 S 个搜索状态，输出共 L 个元素，时间 O(k log k + S + L)，辅助空间 O(k + target/m)。

### Java · 对照解

```java
class Solution {
    private void collect(int[] a, int i, int left, int[] path, int size, List<List<Integer>> out) {
        if (left == 0 || i == 0) {
            if (left % a[0] != 0) return;
            int copies = left / a[0];
            List<Integer> row = new ArrayList<>(size + copies);
            for (int j = 0; j < size; j++)
                row.add(path[j]);
            for (int j = 0; j < copies; j++)
                row.add(a[0]);
            out.add(row);
            return;
        }
        for (;;) {
            collect(a, i - 1, left, path, size, out);
            if (left < a[i]) break;
            left -= a[i];
            path[size++] = a[i];
        }
    }
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> out = new ArrayList<>();
        collect(candidates, candidates.length - 1, target, new int[target / candidates[0]], 0, out);
        return out;
    }
}
```

## Java · 先标记每个后缀能组成哪些和，再枚举有效路径

目标最多为 40。用一个 long 的第 s 位表示当前候选后缀能否组成总和 s。倒序处理候选，把每个可达和加上当前数，按和递增更新就能重复使用这个数。回溯只进入仍能组成余量的分支，同一条路径下标不减，因此不会重复。设 m 为候选数，T 为目标，P 为实际访问的前缀数，Z 为写入结果的数字总数。时间 O(mT+mP+Z)，不含输出的辅助空间 O(m+T)。这个做法使用了题面的目标上界。

### Java · 第三解

```java
class Solution {
    private void emit(int[] a, long[] reach, int first, int rest, int[] path, int depth,
        List<List<Integer>> out) {
        if (rest == 0) {
            List<Integer> row = new ArrayList<>(depth);
            for (int i = 0; i < depth; i++)
                row.add(path[i]);
            out.add(row);
            return;
        }
        for (int i = first; i < a.length; i++) {
            int after = rest - a[i];
            if (after >= 0 && (reach[i] & (1L << after)) != 0) {
                path[depth] = a[i];
                emit(a, reach, i, after, path, depth + 1, out);
            }
        }
    }
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        int n = candidates.length;
        long[] reach = new long[n + 1];
        reach[n] = 1L;
        for (int i = n - 1; i >= 0; i--) {
            int x = candidates[i];
            long bits = reach[i + 1];
            for (int j = x; j <= target; j++)
                bits |= ((bits >>> (j - x)) & 1L) << j;
            reach[i] = bits;
        }
        List<List<Integer>> result = new ArrayList<>();
        if ((reach[0] & (1L << target)) != 0)
            emit(candidates, reach, 0, target, new int[target / 2], 0, result);
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组、Java · 第三解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 160 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 39` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
