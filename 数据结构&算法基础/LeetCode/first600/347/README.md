# 347. 前 K 个高频元素

中等 · 算法 · [原题](https://leetcode.cn/problems/top-k-frequent-elements/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../346/README.md) · [下一题](../348/README.md)

找出数组中出现次数最多的 k 个不同值，返回顺序不限。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764030078/) | 26/26 | 3 ms | 85.75% | 22.4 MB | 91.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按出现次数分桶后从高到低取值

先用 Counter 统计每个值的出现次数。以频次为下标建立桶，仅对实际出现的频次创建列表。倒序扫描频次，积累至少 k 个值时停止。

### 为什么成立

频次上限是数组长度，且每个不同值只进入一个桶。遍历时已经收集的元素出现次数都不低于未遍历部分，取满 k 项后不会被后面的元素替代。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

同一频次可能有多个值，不能让一个值覆盖另一个。测试应检查返回项互异及其频次排序，避免依赖某个固定顺序。

### Python 3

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

## C++ 与 Java 的实现细节

C++ 对去重后的键按频率用 nth_element 分区，Java 将相同频次的值挂入同一桶并从高到低提取。两版期望 O(n) 时间，空间 O(n)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
