# 78. 子集

Hot 100 · 第 56 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/subsets/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../46/README.md) · [下一题](../17/README.md)

列出给定整数数组的全部子集。

**数据范围与要求**　有 1 到 10 个互不相同的整数，取值为 −10 到 10。包含空集在内应有 2ⁿ 个子集，至多 1,024 个。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 60.15 个百分点，内存击败率低 5.10 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[第三解](Extended.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764029227/) | 10/10 | 1 ms | 12.30% | 19.2 MB | 52.67% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764032251/) | 10/10 | 0 ms | 100.00% | 19.2 MB | 52.67% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764170662/) | 10/10 | 0 ms | 100.00% | 9.6 MB | 94.89% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764233393/) | 10/10 | 1 ms | 39.85% | 9.4 MB | 99.99% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764170705/) | 10/10 | 1 ms | 47.71% | 43.7 MB | 22.34% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764187343/) | 10/10 | 1 ms | 47.71% | 43.6 MB | 39.56% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764237646/) | 10/10 | 1 ms | 48.26% | 43.2 MB | 98.34% |
| [Java · 第四解](Focused.java) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764238121/) | 10/10 | 1 ms | 48.26% | 43.4 MB | 70.09% |

</div>

## 每读一个元素就把已有子集扩充一份

初始只有空集。读到 x 时先固定现有结果数量，再为每个已有子集追加一份含 x 的新列表。旧子集原样保留。

### 手推一例

输入为 `nums = [2,5]`。

一种合法输出 `[[],[2],[5],[2,5]]`。

先保留空集。读到 2 时多出 [2]，读到 5 时将原来的两项分别加上 5，得到 [5] 和 [2,5]。每一步都把总数翻倍。

### 为什么成立

任意子集按是否包含 x 可以唯一分为两类。原来的结果覆盖不含 x 的部分，追加操作一一覆盖含 x 的部分。所有结果总共存放 n·2ⁿ⁻¹ 个元素。

时间复杂度为 `O(n·2ⁿ)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

不能对正在不断增长的列表直接做无限制迭代。固定原长度可防止本轮新增的集合再次加入同一个 x。

### 如何选解法

每个元素恰好出现在一半子集中，因此输出一共包含 n·2ⁿ⁻¹ 个元素。按掩码从小到大枚举时，可以先算置位数再为这一行分配容量。按递增下标递归时，当前路径就确定了一个合法子集。两种实现都应保留空集。

### Python 3 · 基础解

```python
class Solution:
    def subsets(self, nums):
        result = [[]]
        for x in nums:
            size = len(result)
            for i in range(size):
                result.append(result[i] + [x])
        return result
```

## 按子集大小枚举组合

遍历要选取的元素个数，对每个大小使用组合迭代器，最后将元组转换成列表。

任一子集有唯一大小和唯一的递增下标序列，因此既无遗漏也无重复。

时间为 O(n·2ⁿ)，辅助空间为 O(n) 不含输出。零个元素的组合恰好产生一次空元组。总时间由所有子集的元素总数决定。

### Python 3 · 对照解

```python
from itertools import combinations


class Solution:
    def subsets(self, nums):
        return [
            list(p) for size in range(len(nums) + 1) for p in combinations(nums, size)
        ]
```

## C++ 与 Java 的实现细节

从空集开始，遇到新元素就复制已有子集并追加它。固定本轮开始时的长度，确保一个元素只出现一次。时间及结果空间均为 O(n·2ⁿ)。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        vector<vector<int>> ans(1);
        ans.reserve(1 << nums.size());
        for (int x : nums) {
            int k = ans.size();
            for (int j = 0; j < k; ++j) {
                ans.push_back(ans[j]);
                ans.back().push_back(x);
            }
        }
        return ans;
    }
};
```

## C++ · 按掩码提前分配每个子集的容量

每一位表示是否选入对应元素。置位数恰好是该子集长度，提前分配空间后只访问置位。所有子集共包含 n·2ⁿ⁻¹ 个元素。时间 O(n·2ⁿ)，除结果以外只需 O(1) 辅助空间。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        unsigned count = 1u << nums.size();
        vector<vector<int>> sets(count);
        for (unsigned mask = 1; mask < count; ++mask) {
            auto& row = sets[mask];
            row.reserve(__builtin_popcount(mask));
            for (unsigned bits = mask; bits; bits &= bits - 1)
                row.push_back(nums[__builtin_ctz(bits)]);
        }
        return sets;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> ans = new ArrayList<>(1 << nums.length);
        ans.add(new ArrayList<>());
        for (int x : nums) {
            int k = ans.size();
            for (int i = 0; i < k; i++) {
                List<Integer> row = new ArrayList<>(ans.get(i));
                row.add(x);
                ans.add(row);
            }
        }
        return ans;
    }
}
```

## Java · 递归枚举递增下标

每个搜索节点对应一个子集，下一次只能选更靠右的元素。进入节点时复制一次路径，不需要为上轮每个子集先扩容再追加。共写出 n·2^(n−1) 个元素，时间 O(n·2^n)，除结果外空间 O(n)。

### Java · 对照解

```java
class Solution {
    private void extend(int[] nums, int from, ArrayList<Integer> path, List<List<Integer>> out) {
        out.add(new ArrayList<>(path));
        for (int i = from; i < nums.length; i++) {
            path.add(nums[i]);
            extend(nums, i + 1, path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> out = new ArrayList<>(1 << nums.length);
        extend(nums, 0, new ArrayList<>(nums.length), out);
        return out;
    }
}
```

## Java · 枚举掩码中的置位，按子集大小一次分配

每个掩码唯一对应一个子集。先数置位，按这个大小分配结果行。每次取最低置位的下标，再用 bits & (bits - 1) 清掉该位，因此内循环一次就能填入一个结果元素。空掩码自然产生空集。时间 O(n·2ⁿ)，除输出外的辅助空间 O(1)。题目限制 n 不超过 10，掩码可放入 int。

### Java · 第三解

```java
class Solution {
    public List<List<Integer>> subsets(int[] nums) {
        int limit = 1 << nums.length;
        List<List<Integer>> result = new ArrayList<>(limit);
        for (int mask = 0; mask < limit; ++mask) {
            List<Integer> row = new ArrayList<>(Integer.bitCount(mask));
            for (int bits = mask; bits != 0; bits &= bits - 1)
                row.add(nums[Integer.numberOfTrailingZeros(bits)]);
            result.add(row);
        }
        return result;
    }
}
```

## Java · 直接给每个子集分配独立的定长数组

从空集开始，下一项只允许选用更靠后的下标，所以每个子集都对应一条唯一的上升下标序列。扩展时先把当前子集复制到长度加一的新数组中，再填入末项。父数组直接作为结果行的存储，子调用从不修改它。这样省去了可变路径的入栈、回退和结果行扩容，代价是会创建很多小数组。Arrays.asList 返回固定大小的列表，调用方不能向该行追加元素。总共写入 n·2ⁿ⁻¹ 个元素，时间 O(n·2ⁿ)。除已经交给输出的各行外，调用栈占 O(n) 辅助空间。

### Java · 第四解

```java
class Solution {
    private void visit(int[] nums, int start, Integer[] row, List<List<Integer>> result) {
        result.add(Arrays.asList(row));
        for (int i = start; i < nums.length; ++i) {
            Integer[] next = Arrays.copyOf(row, row.length + 1);
            next[row.length] = nums[i];
            visit(nums, i + 1, next, result);
        }
    }

    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> result = new ArrayList<>(1 << nums.length);
        visit(nums, 0, new Integer[0], result);
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组、Java · 第三解 通过 2 + 9 组、Java · 第四解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 19 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 78` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
