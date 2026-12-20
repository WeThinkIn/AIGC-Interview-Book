# 347. 前 K 个高频元素

Hot 100 · 第 75 题 · 堆

中等 · 算法 · [原题](https://leetcode.cn/problems/top-k-frequent-elements/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../215/README.md) · [下一题](../295/README.md)

找出数组中出现次数最多的 k 个不同值，返回顺序不限。

**数据范围与要求**　数组有 1 到 100,000 项，元素在 −10,000 到 10,000 之间。k 至少为 1 且不超过不同值个数。答案集合唯一，顺序不限，进阶要求优于 O(n log n)。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 0.01 个百分点，内存击败率低 38.66 个百分点。官网显示的耗时均为 3 ms，此处按击败率区分。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764030078/) | 26/26 | 3 ms | 85.75% | 22.4 MB | 91.67% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764236355/) | 26/26 | 3 ms | 85.76% | 22.6 MB | 53.01% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764185647/) | 26/26 | 3 ms | 65.98% | 17.5 MB | 95.73% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764236375/) | 26/26 | 1 ms | 79.72% | 17.4 MB | 99.36% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764185690/) | 26/26 | 9 ms | 98.72% | 46.7 MB | 83.94% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764236393/) | 26/26 | 1 ms | 100.00% | 46.4 MB | 99.70% |

</div>

## 按出现次数分桶后从高到低取值

先用 Counter 统计每个值的出现次数。以频次为下标建立桶，仅对实际出现的频次创建列表。倒序扫描频次，积累至少 k 个值时停止。

### 手推一例

输入为 `nums = [4,4,1,2,2,2,3]`，`k = 2`。

一种合法输出 `[2,4]`。

频次表中，2 出现三次，4 出现两次，1 和 3 各一次。从高频桶开始取，前两项正好是 2 与 4，顺序不限。

### 为什么成立

频次上限是数组长度，且每个不同值只进入一个桶。遍历时已经收集的元素出现次数都不低于未遍历部分，取满 k 项后不会被后面的元素替代。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

同一频次可能有多个值，不能让一个值覆盖另一个。测试应检查返回项互异及其频次排序，避免依赖某个固定顺序。

### 如何选解法

频率不会超过数组长度 n，可以把不同元素按出现次数放进桶，从高频开始取足 k 个。按不同值做快速选择只需划分到第 k 个位置，平均线性，最坏可能退化。若想明确避开 O(n log n) 的全排序，频率桶在哈希计数后只需一次线性扫描。

### Python 3 · 基础解

```python
from collections import Counter


class Solution:
    def topKFrequent(self, nums, k):
        freq = Counter(nums)
        buckets = [None] * (max(freq.values()) + 1)
        for x, count in freq.items():
            if buckets[count] is None:
                buckets[count] = []
            buckets[count].append(x)
        result = []
        for group in reversed(buckets):
            if group:
                result.extend(group)
                if len(result) >= k:
                    return result[:k]
```

## Python 3 · 对不同元素做三路快速选择

先统计频数，再把不同元素按频数分到高、相等、低三个区间。答案分界落在等值区内就可以返回，否则只处理分界所在的一侧。随机选枢轴降低特定输入次序的影响。设不同元素数为 d，期望时间 O(n)，最坏 O(n+d²)，辅助空间 O(d)。

### Python 3 · 对照解

```python
from collections import Counter
from random import randrange


class Solution:
    def topKFrequent(self, nums, k):
        freq = Counter(nums)
        keys = list(freq)
        left, right = 0, len(keys)
        if k == right:
            return keys
        while left < right:
            pivot = freq[keys[randrange(left, right)]]
            a = i = left
            b = right
            while i < b:
                f = freq[keys[i]]
                if f > pivot:
                    keys[a], keys[i] = keys[i], keys[a]
                    i += 1
                    a += 1
                elif f < pivot:
                    b -= 1
                    keys[b], keys[i] = keys[i], keys[b]
                else:
                    i += 1
            if k < a:
                right = a
            elif k > b:
                left = b
            else:
                break
        return keys[:k]
```

## C++ 与 Java 的实现细节

C++ 对去重后的键按频率用 nth_element 分区，Java 将相同频次的值挂入同一桶并从高到低提取。两版期望 O(n) 时间，空间 O(n)。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> topKFrequent(vector<int>& nums, int k) {
        unordered_map<int, int> freq;
        for (int x : nums) ++freq[x];
        vector<int> out;
        out.reserve(freq.size());
        for (auto& p : freq) out.push_back(p.first);
        if (k < out.size()) {
            nth_element(out.begin(), out.begin() + k, out.end(),
                        [&](int a, int b) { return freq[a] > freq[b]; });
            out.resize(k);
        }
        return out;
    }
};
```

## C++ · 通过取值偏移建表再选前 k 项

利用题目的数值范围，把元素映射到数组下标。在第一次遇到某个值时才写入候选列表，根据实际频率对不同值做一次部分选择。若值域宽度为 U、不同值为 d，平均时间 O(n+U)，辅助空间 O(U+d)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> topKFrequent(vector<int>& nums, int k) {
        if (nums.empty()) return {};
        auto [lo, hi] = minmax_element(nums.begin(), nums.end());
        int offset = *lo;
        vector<int> count(*hi - offset + 1), keys;
        for (int v : nums)
            if (count[v - offset]++ == 0) keys.push_back(v);
        if (k < keys.size())
            nth_element(keys.begin(), keys.begin() + k, keys.end(),
                        [&](int a, int b) { return count[a - offset] > count[b - offset]; });
        keys.resize(k);
        return keys;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int[] topKFrequent(int[] nums, int k) {
        Map<Integer, Integer> freq = new HashMap<>();
        for (int x : nums) freq.merge(x, 1, Integer::sum);
        int[] head = new int[nums.length + 1], next = new int[freq.size() + 1],
              values = new int[freq.size() + 1];
        int index = 0;
        for (var e : freq.entrySet()) {
            int count = e.getValue();
            values[++index] = e.getKey();
            next[index] = head[count];
            head[count] = index;
        }
        int[] out = new int[k];
        int size = 0;
        for (int c = nums.length; c > 0 && size < k; c--)
            for (int j = head[c]; j != 0 && size < k; j = next[j]) out[size++] = values[j];
        return out;
    }
}
```

## Java · 在值域内计数，把高频值按桶取出

在题设的有限值域上直接计数，使用平移后的下标表示元素。把出现过的元素串到各自的频次桶，再从最高频开始收集 k 项。辅助数组代替散列表和装箱对象。设值域宽度为 U，时间 O(n+U)，辅助空间 O(n+U)。

### Java · 对照解

```java
class Solution {
    public int[] topKFrequent(int[] nums, int k) {
        int lo = nums[0], hi = lo;
        for (int x : nums) {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        int[] count = new int[hi - lo + 1];
        int maxFreq = 0;
        for (int x : nums)
            maxFreq = Math.max(maxFreq, ++count[x - lo]);
        int[] head = new int[maxFreq + 1], next = new int[count.length];
        for (int i = 0; i < count.length; i++) {
            int c = count[i];
            if (c == 0) continue;
            next[i] = head[c];
            head[c] = i + 1;
        }
        int[] ans = new int[k];
        int size = 0;
        for (int f = maxFreq; f > 0 && size < k; f--) {
            for (int p = head[f]; p > 0 && size < k; p = next[p - 1])
                ans[size++] = lo + p - 1;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 7,347 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 347` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
