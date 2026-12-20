# 532. 数组中的 k-diff 数对

中等 · 算法 · [原题](https://leetcode.cn/problems/k-diff-pairs-in-an-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../531/README.md) · [下一题](../533/README.md)

统计绝对差等于 k 的不同数值对。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/k-diff-pairs-in-an-array/submissions/764054047/) | 60/60 | 3 ms | 90.38% | 20.6 MB | 34.62% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按数对的较小端点计数

差为正时先去重，只检查每个数加 k 后是否存在。差为零则统计至少出现两次的值。

### 为什么成立

每个正差数对都有唯一较小端点，因而不会正反各计一次。零差时两个下标必须不同，频次至少为二恰是必要且充分条件。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(d)，d 为不同数值个数`。

### 边界条件

不能把数对出现的次数直接累加，同一个值对只算一组。

### Python 3

```python
from collections import Counter


class Solution:
    def findPairs(self, nums, k):
        if k == 0:
            return sum(v > 1 for v in Counter(nums).values())
        distinct = set(nums)
        return sum(x + k in distinct for x in distinct)
```

## C++ 与 Java 的实现细节

先按值计数，差值为零时只计算至少出现两次的值。差值为正时只从较小值向上查找，每对只计一次。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int findPairs(vector<int>& nums, int k) {
        unordered_map<int, int> freq;
        for (int x : nums)
            ++freq[x];
        int ans = 0;
        for (auto [x, c] : freq)
            if (k == 0 ? c >= 2 : freq.count(x + k) != 0) ans++;
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findPairs(int[] nums, int k) {
        Map<Integer, Integer> freq = new HashMap<>();
        for (int x : nums)
            freq.merge(x, 1, Integer::sum);
        int ans = 0;
        for (var p : freq.entrySet())
            if (k == 0 ? p.getValue() >= 2 : freq.containsKey(p.getKey() + k)) ans++;
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
