# 325. 和等于 k 的最长子数组长度

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-size-subarray-sum-equals-k/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../324/README.md) · [下一题](../326/README.md)

求元素和等于 k 的最长连续子数组长度。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0325.Maximum%20Size%20Subarray%20Sum%20Equals%20k/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 每种前缀和只记最早下标

累加前缀和，并用字典记录每个前缀和第一次出现的下标。在每个右端检查是否出现过当前前缀和减去 k。

### 为什么成立

区间和等于两端前缀之差。固定右端后，满足等式的旧前缀出现得越早，形成的区间越长。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(n)`。

### 边界条件

空前缀在负一下标。数组含负数时前缀和没有单调性，仍可按等式查询。

### Python 3

```python
class Solution:
    def maxSubArrayLen(self, nums, k):
        first = {0: -1}
        s = best = 0
        for i, x in enumerate(nums):
            s += x
            if s - k in first:
                best = max(best, i - first[s - k])
            first.setdefault(s, i)
        return best
```

## C++ 与 Java 的实现细节

当前前缀和减去目标值，就是所需历史前缀和。每个和只保留最早下标，才能得到最长区间。用 64 位存放累积结果，期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maxSubArrayLen(vector<int>& nums, int k) {
        unordered_map<long long, int> first{{0, -1}};
        long long s = 0;
        int ans = 0;
        for (int i = 0; i < nums.size(); i++) {
            s += nums[i];
            auto p = first.find(s - k);
            if (p != first.end()) ans = max(ans, i - p->second);
            first.emplace(s, i);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int maxSubArrayLen(int[] nums, int k) {
        Map<Long, Integer> first = new HashMap<>();
        first.put(0L, -1);
        long s = 0;
        int ans = 0;
        for (int i = 0; i < nums.length; i++) {
            s += nums[i];
            Integer j = first.get(s - k);
            if (j != null) ans = Math.max(ans, i - j);
            first.putIfAbsent(s, i);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 300 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
