# 164. 最大间距

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-gap/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../163/README.md) · [下一题](../165/README.md)

在线性时间内计算排序后相邻元素的最大差值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximum-gap/submissions/764038681/) | 46/46 | 122 ms | 98.48% | 31.2 MB | 83.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按平均间距向上取整分桶

桶宽取极差除以 n−1 后的向上取整值。每桶只记最小和最大值，依次计算相邻非空桶的首尾差。

### 为什么成立

所有相邻间距之和等于极差，其中最大者至少等于桶宽。整数落在同一桶内的差严格小于桶宽，因此答案必然出现在两个非空桶之间，且桶数最多为 n。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

全相等时直接返回零，避免桶宽为零。跨过空桶时必须保留上一个非空桶的最大值。

### Python 3

```python
class Solution:
    def maximumGap(self, nums):
        n = len(nums)
        if n < 2:
            return 0
        low, high = min(nums), max(nums)
        if low == high:
            return 0
        width = (high - low + n - 2) // (n - 1)
        size = (high - low) // width + 1
        mins, maxs = [high + 1] * size, [low - 1] * size
        for x in nums:
            i = (x - low) // width
            if x < mins[i]:
                mins[i] = x
            if x > maxs[i]:
                maxs[i] = x
        prev = low
        ans = 0
        for a, b in zip(mins, maxs):
            if a <= b:
                ans = max(ans, a - prev)
                prev = b
        return ans
```

## C++ 与 Java 的实现细节

以平均间距上取整作为桶宽。桶内最大差严格小于桶宽，因此全局最大间距只会出现在相邻非空桶之间。每桶只需最小值和最大值，时间和空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maximumGap(vector<int>& nums) {
        int n = nums.size();
        if (n < 2) return 0;
        int low = nums[0], high = nums[0];
        for (int v : nums) {
            low = min(low, v);
            high = max(high, v);
        }
        if (low == high) return 0;
        int width = (high - low - 1) / (n - 1) + 1, count = (high - low) / width + 1;
        vector<int> lo(count, INT_MAX), hi(count, INT_MIN);
        for (int x : nums) {
            int k = (x - low) / width;
            lo[k] = min(lo[k], x);
            hi[k] = max(hi[k], x);
        }
        int best = 0, prev = low;
        for (int i = 0; i < count; i++)
            if (lo[i] != INT_MAX) {
                best = max(best, lo[i] - prev);
                prev = hi[i];
            }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int maximumGap(int[] nums) {
        int n = nums.length;
        if (n < 2)
            return 0;
        int low = nums[0], high = nums[0];
        for (int v : nums) {
            low = Math.min(low, v);
            high = Math.max(high, v);
        }
        if (low == high)
            return 0;
        int width = (high - low - 1) / (n - 1) + 1, count = (high - low) / width + 1;
        int[] lo = new int[count], hi = new int[count];
        Arrays.fill(lo, Integer.MAX_VALUE);
        Arrays.fill(hi, Integer.MIN_VALUE);
        for (int x : nums) {
            int k = (x - low) / width;
            lo[k] = Math.min(lo[k], x);
            hi[k] = Math.max(hi[k], x);
        }
        int best = 0, prev = low;
        for (int i = 0; i < count; i++)
            if (lo[i] != Integer.MAX_VALUE) {
                best = Math.max(best, lo[i] - prev);
                prev = hi[i];
            }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 101 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
