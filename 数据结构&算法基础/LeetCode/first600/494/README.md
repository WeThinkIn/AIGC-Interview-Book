# 494. 目标和

中等 · 算法 · [原题](https://leetcode.cn/problems/target-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../493/README.md) · [下一题](../495/README.md)

为每个数独立选择正号或负号，统计能得到目标和的方案数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/target-sum/submissions/764052267/) | 146/146 | 14 ms | 96.18% | 18.9 MB | 99.85% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把正负号分配转成较小一侧的子集计数

总和减去目标绝对值再除以二，就是较小一组的数值和 G。若差值为负或为奇数则无解。用倒序背包统计子集和。

### 为什么成立

目标非负时统计负号组，目标为负时统计正号组。组内下标一旦确定，其他下标的符号随之确定。

时间复杂度为 `O(n(G+1))`，辅助空间为 `O(G+1)`。

### 边界条件

相同数值位于不同下标时分别计数，零也有两种符号。遇到零时原有计数应翻倍。

### Python 3

```python
class Solution:
    def findTargetSumWays(self, nums, target):
        rest = sum(nums) - abs(target)
        if rest < 0 or rest % 2:
            return 0
        goal = rest // 2
        dp = [1] + [0] * goal
        for x in nums:
            for j in range(goal, x - 1, -1):
                dp[j] += dp[j - x]
        return dp[-1]
```

## C++ 与 Java 的实现细节

利用正负号对称性，只统计和为总和减目标绝对值后再除二的子集。容量倒序更新以免重复使用同一位置，零元素会把每个方案数翻倍。目标容量为 B 时，时间 O(n(B+1))，空间 O(B+1)。

### C++

```cpp
class Solution {
public:
    int findTargetSumWays(vector<int>& nums, int target) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        int diff = sum - abs(target);
        if (diff < 0 || diff % 2 != 0) return 0;
        int half = diff / 2;
        vector<int> dp(half + 1);
        dp[0] = 1;
        for (int x : nums)
            for (int j = half; j >= x; j--)
                dp[j] += dp[j - x];
        return dp[half];
    }
};
```

### Java

```java
class Solution {
    public int findTargetSumWays(int[] nums, int target) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        int diff = sum - Math.abs(target);
        if (diff < 0 || diff % 2 != 0) return 0;
        int half = diff / 2;
        int[] dp = new int[half + 1];
        dp[0] = 1;
        for (int x : nums)
            for (int j = half; j >= x; j--)
                dp[j] += dp[j - x];
        return dp[half];
    }
}
```

## 本地复核

Python 3 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
