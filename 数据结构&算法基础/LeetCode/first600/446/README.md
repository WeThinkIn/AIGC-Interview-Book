# 446. 等差数列划分 II - 子序列

困难 · 算法 · [原题](https://leetcode.cn/problems/arithmetic-slices-ii-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../445/README.md) · [下一题](../447/README.md)

统计长度至少为三且公差一致的所有下标子序列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/arithmetic-slices-ii-subsequence/submissions/764049790/) | 101/101 | 374 ms | 91.94% | 56.2 MB | 85.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按末下标和公差累计可延长的序列

令每个位置的字典记录以本位结尾、长度至少为二的各公差序列数量。枚举前一个位置，延长对应公差的已有序列，并新增一条二元序列。

### 为什么成立

每条长度至少三的等差子序列都有唯一的最后两个下标。去掉末项后恰好落入前一位置的对应公差状态，因此每条会在延长时计入一次。

时间复杂度为 `O(n²)`，辅助空间为 `O(n²)`。

### 边界条件

新形成的二元序列只作后续状态，不能立刻计入总数。零公差与负公差同样有效。

### Python 3

```python
class Solution:
    def numberOfArithmeticSlices(self, nums):
        dp = [{} for _ in nums]
        total = 0
        for i, x in enumerate(nums):
            row = dp[i]
            for j in range(i):
                d = x - nums[j]
                extend = dp[j].get(d, 0)
                total += extend
                row[d] = row.get(d, 0) + extend + 1
        return total
```

## C++ 与 Java 的实现细节

以末尾下标和公差作为状态。新的一对数字本身贡献一个长度二状态，只有从之前状态延长的部分才计入答案。用 64 位保存公差和中间计数，期望时间、空间 O(n²)。

### C++

```cpp
class Solution {
public:
    int numberOfArithmeticSlices(vector<int>& nums) {
        int n = nums.size();
        vector<unordered_map<long long, long long>> dp(n);
        long long ans = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++) {
                long long d = (long long)nums[i] - nums[j];
                auto pos = dp[j].find(d);
                long long count = pos == dp[j].end() ? 0 : pos->second;
                dp[i][d] += count + 1;
                ans += count;
            }
        return (int)ans;
    }
};
```

### Java

```java
class Solution {
    public int numberOfArithmeticSlices(int[] nums) {
        int n = nums.length;
        Map<Long, Long>[] dp = new Map[n];
        long ans = 0;
        for (int i = 0; i < n; i++) {
            dp[i] = new HashMap<>();
            for (int j = 0; j < i; j++) {
                long d = (long) nums[i] - nums[j];
                long count = dp[j].getOrDefault(d, 0L);
                dp[i].put(d, dp[i].getOrDefault(d, 0L) + count + 1);
                ans += count;
            }
        }
        return (int) ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
