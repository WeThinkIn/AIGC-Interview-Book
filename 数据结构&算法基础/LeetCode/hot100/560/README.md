# 560. 和为 K 的子数组

Hot 100 · 第 10 题 · 子串

中等 · 算法 · [原题](https://leetcode.cn/problems/subarray-sum-equals-k/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../438/README.md) · [下一题](../239/README.md)

求连续子数组中，元素和恰好等于 k 的非空区间数量。

**数据范围与要求**　数组长度为 1 到 20,000，元素在 −1,000 到 1,000 之间，目标绝对值不超过 10⁷。只统计非空的连续区间。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 13.35 个百分点，内存击败率低 4.68 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764027253/) | 93/93 | 27 ms | 97.00% | 21.6 MB | 72.42% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764236690/) | 93/93 | 31 ms | 88.41% | 21.6 MB | 72.37% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764186237/) | 93/93 | 38 ms | 87.75% | 43.1 MB | 86.01% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764236713/) | 93/93 | 8 ms | 99.9952% | 39.4 MB | 86.16% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764186283/) | 93/93 | 22 ms | 86.65% | 48.5 MB | 9.69% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764236725/) | 93/93 | 5 ms | 100.00% | 48.9 MB | 5.01% |

</div>

## 按出现次数记录前缀和

设当前前缀和为 S。若某个更早的前缀和等于 S−k，中间这段和就等于 k。因此先累加此前 S−k 的出现次数，再登记 S。

### 手推一例

输入为 `nums = [1,-1,1,1]`，`k = 1`。

输出 `5`。

把空前缀也算上，前缀和依次为 0、1、0、1、2。在四个右端点之前，比当前前缀和小 1 的旧值各出现 1、0、2、2 次，因此共有五段。

### 为什么成立

每个区间由唯一的一对前缀位置确定，在扫描到右端时恰好计数一次。初始前缀和 0 出现一次，对应从数组开头起算的区间。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

当 k 为 0 时，先登记再查表会多算空区间。含负数时，向右扩展也可能减小区间和。

### 如何选解法

有负数时，窗口扩张后总和可能变小，不能凭当前和大于 k 就丢掉左端。保存历史前缀的出现次数需要 O(n) 空间，却能一次查出所有可用起点。全零数组是个好检验，目标为 0 时应得到 n(n+1)/2 个子数组。

### Python 3 · 基础解

```python
class Solution:
    def subarraySum(self, nums: list[int], k: int) -> int:
        count = {0: 1}
        prefix = answer = 0
        for value in nums:
            prefix += value
            answer += count.get(prefix - k, 0)
            count[prefix] = count.get(prefix, 0) + 1
        return answer
```

## Python 3 · 将每个起点所需的终点前缀和提前入表

起点之前的前缀和为 x，能配对的终点前缀和必为 x+k。初始的空前缀登记目标 k。每读到一个新前缀和，先统计已经在等待它的起点，再登记新目标，这样 k 为零时也不会误计空区间。哈希表平均时间 O(n)，辅助空间 O(n)。

### Python 3 · 对照解

```python
from itertools import accumulate


class Solution:
    def subarraySum(self, nums: list[int], k: int) -> int:
        want = {k: 1}
        answer = 0
        lookup = want.get
        for total in accumulate(nums):
            answer += lookup(total, 0)
            target = total + k
            want[target] = lookup(target, 0) + 1
        return answer
```

## C++ 与 Java 的实现细节

记录每种前缀和在当前位置之前出现的次数，先查询当前和减 k，再加入当前和，避免把空区间计入。期望时间 O(n)，空间 O(n)。

### C++ · 基础解

```cpp
class Solution {
public:
    int subarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> count;
        count.reserve(nums.size() + 1);
        count[0] = 1;
        int s = 0, ans = 0;
        for (int x : nums) {
            s += x;
            auto pos = count.find(s - k);
            if (pos != count.end()) ans += pos->second;
            ++count[s];
        }
        return ans;
    }
};
```

## C++ · 在连续数组里查询历史前缀频率

前缀和取值允许为负，槽位用无符号混合后的低位选择。频数为零代表空槽，遇到冲突仍要比较完整键值。先查当前前缀减 k 的出现次数，再登记当前值，避免 k 为零时计入空区间。均匀散列时期望时间 O(n)，冲突集中时最坏 O(n²)，辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    int subarraySum(vector<int>& nums, int k) {
        int size = 4;
        while (size < 2 * (nums.size() + 1))
            size *= 2;
        vector<pair<int, int>> table(size);
        auto get = [&](int key) -> int& {
            unsigned h = (unsigned)key * 2654435769u;
            int pos = (h ^ (h >> 16)) & (size - 1);
            while (table[pos].second && table[pos].first != key)
                pos = (pos + 1) & (size - 1);
            table[pos].first = key;
            return table[pos].second;
        };
        int sum = 0, ans = 0;
        get(0) = 1;
        for (int x : nums) {
            sum += x;
            ans += get(sum - k);
            ++get(sum);
        }
        return ans;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int subarraySum(int[] nums, int k) {
        Map<Integer, Integer> count = new HashMap<>();
        count.put(0, 1);
        int sum = 0, ans = 0;
        for (int x : nums) {
            sum += x;
            ans += count.getOrDefault(sum - k, 0);
            count.merge(sum, 1, Integer::sum);
        }
        return ans;
    }
}
```

## Java · 在连续数组里查询历史前缀频率

前缀和取值允许为负，槽位用无符号混合后的低位选择。频数为零代表空槽，遇到冲突仍要比较完整键值。先查当前前缀减 k 的出现次数，再登记当前值，避免 k 为零时计入空区间。均匀散列时期望时间 O(n)，冲突集中时最坏 O(n²)，辅助空间 O(n)。

### Java · 对照解

```java
class Solution {
    public int subarraySum(int[] nums, int k) {
        int size = 4;
        while (size < 2 * (nums.length + 1))
            size *= 2;
        int[] keys = new int[size], freq = new int[size];
        int mask = size - 1, sum = 0, ans = 0;
        freq[0] = 1;
        for (int x : nums) {
            sum += x;
            int want = sum - k;
            int h = want * 0x9e3779b9;
            int pos = (h ^ (h >>> 16)) & mask;
            while (freq[pos] != 0 && keys[pos] != want)
                pos = (pos + 1) & mask;
            ans += freq[pos];
            h = sum * 0x9e3779b9;
            pos = (h ^ (h >>> 16)) & mask;
            while (freq[pos] != 0 && keys[pos] != sum)
                pos = (pos + 1) & mask;
            keys[pos] = sum;
            freq[pos]++;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 13,116 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 560` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
