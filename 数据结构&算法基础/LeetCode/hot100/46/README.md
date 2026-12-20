# 46. 全排列

Hot 100 · 第 55 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/permutations/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../208/README.md) · [下一题](../78/README.md)

列出给定整数数组的全部排列。

**数据范围与要求**　有 1 到 6 个互不相同的数，取值为 −10 到 10。最多有 6! = 720 个全排列，返回次序不限。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 71.49 个百分点，内存击败率低 10.26 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764029178/) | 26/26 | 0 ms | 100.00% | 19.5 MB | 12.80% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764231716/) | 26/26 | 0 ms | 100.00% | 19.2 MB | 88.43% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764169128/) | 26/26 | 0 ms | 100.00% | 10 MB | 99.78% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764231755/) | 26/26 | 0 ms | 100.00% | 10.1 MB | 99.52% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764169177/) | 26/26 | 0 ms | 100.00% | 44.9 MB | 42.09% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764231800/) | 26/26 | 2 ms | 28.51% | 44.8 MB | 52.35% |

</div>

## 交换一个候选到当前位置再递归

递归深度 start 表示前 start 个位置已经确定。依次把未使用区间中的每个值交换到 start，递归填下一位，返回后交换复原。

### 手推一例

输入为 `nums = [1,2,3]`。

一种合法输出 `[[1,2,3],[1,3,2],[2,1,3],[2,3,1],[3,1,2],[3,2,1]]`。

第一位有 3 种选择，余下两位有 2 种顺序，共得到 6 种排列。固定首项 2 时，需要同时生成 [2,1,3] 和 [2,3,1]。

### 为什么成立

每个排列的当前位只有一种选择能与它匹配，对剩余位置重复这个推理，就得到覆盖全部排列且没有重复的搜索树。叶节点复制 n 个元素构成输出。

时间复杂度为 `O(n·n!)`，辅助空间为 `O(n) 不含输出`。

### 边界条件

加入结果时需要复制列表。若保存同一个可变列表的引用，最后所有结果都会被后续交换改写。

### 如何选解法

给定 n 个互不相同的数，一定有 n! 种排列。仅把它们写入结果就需要 O(n·n!) 时间。优化重点是避免每层复制剩余数组，只在输出时保存路径副本。若改成含重复元素的输入，则要额外制定同层去重规则。

### Python 3 · 基础解

```python
class Solution:
    def permute(self, nums):
        result = []

        def visit(start):
            if start == len(nums):
                result.append(nums.copy())
                return
            for j in range(start, len(nums)):
                nums[start], nums[j] = nums[j], nums[start]
                visit(start + 1)
                nums[start], nums[j] = nums[j], nums[start]

        visit(0)
        return result
```

## Python 3 · 使用标准库按位置枚举全排列

permutations 枚举所有不重复的位置排列。题目保证各元素互不相同，因此每个位置排列恰好对应一个值排列。逐个把元组转成题目要求的列表。输出规模为 n·n!，时间 O(n·n!)，不计输出的辅助空间 O(n)。

### Python 3 · 对照解

```python
from itertools import permutations


class Solution:
    def permute(self, nums):
        return [list(row) for row in permutations(nums)]
```

## C++ 与 Java 的实现细节

C++ 先原地排序，再逐次取字典序的下一个排列。Java 用交换和回溯依次固定当前位置，返回时撤销交换。写出 n! 个长度为 n 的排列需要 O(n·n!) 时间。除输出外，C++ 枚举阶段只用常数空间，初始排序一般使用 O(log n) 栈空间。Java 递归栈占 O(n) 空间。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<vector<int>> permute(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> ans;
        do {
            ans.push_back(nums);
        } while (next_permutation(nums.begin(), nums.end()));
        return ans;
    }
};
```

## C++ · 按尚可用的位置逐一构造排列

位集合中的 1 表示该位置仍未使用。每次取最低置位作为本层选择，将其移除后进入下一层。每条根到叶的路径恰好选遍全部位置，叶子处再复制完整排列。时间 O(n·n!)，除答案外的辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> permute(vector<int>& nums) {
        vector<vector<int>> out;
        vector<int> path;
        path.reserve(nums.size());
        auto visit = [&](auto&& self, unsigned available) -> void {
            if (!available) {
                out.push_back(path);
                return;
            }
            for (unsigned bits = available; bits; bits &= bits - 1) {
                unsigned bit = bits & -bits;
                path.push_back(nums[__builtin_ctz(bit)]);
                self(self, available ^ bit);
                path.pop_back();
            }
        };
        visit(visit, (1u << nums.size()) - 1);
        return out;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private void visit(int[] a, int i, List<List<Integer>> out) {
        if (i == a.length) {
            List<Integer> row = new ArrayList<>(a.length);
            for (int x : a) row.add(x);
            out.add(row);
            return;
        }
        for (int j = i; j < a.length; j++) {
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
            visit(a, i + 1, out);
            a[j] = a[i];
            a[i] = t;
        }
    }
    public List<List<Integer>> permute(int[] nums) {
        List<List<Integer>> out = new ArrayList<>();
        visit(nums, 0, out);
        return out;
    }
}
```

## Java · 按尚可用的位置逐一构造排列

位集合中的 1 表示该位置仍未使用。每次取最低置位作为本层选择，将其移除后进入下一层。每条根到叶的路径恰好选遍全部位置，叶子处再复制完整排列。时间 O(n·n!)，除答案外的辅助空间 O(n)。

### Java · 对照解

```java
class Solution {
    private void fill(int[] nums, int remaining, List<Integer> path, List<List<Integer>> result) {
        if (remaining == 0) {
            result.add(new ArrayList<>(path));
            return;
        }
        for (int b = remaining; b != 0; b &= b - 1) {
            int bit = b & -b;
            path.add(nums[Integer.numberOfTrailingZeros(bit)]);
            fill(nums, remaining ^ bit, path, result);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> permute(int[] nums) {
        List<List<Integer>> result = new ArrayList<>();
        fill(nums, (1 << nums.length) - 1, new ArrayList<>(nums.length), result);
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 11 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 46` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
