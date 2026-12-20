# 377. 组合总和 Ⅳ

中等 · 算法 · [原题](https://leetcode.cn/problems/combination-sum-iv/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../376/README.md) · [下一题](../378/README.md)

用可重复使用的不同正整数构成总和为目标 t 的有序序列，求序列个数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/combination-sum-iv/submissions/764046460/) | 18/18 | 9 ms | 15.58% | 19.1 MB | 55.17% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/combination-sum-iv/submissions/764146611/) | 18/18 | 2 ms | 97.32% | 18.9 MB | 97.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 枚举有序序列的最后一个数

先规定凑出零的空序列恰好有一种。按目标和由小到大计算，依次尝试末尾元素 x，把和为当前值减 x 的已有方案计入。

### 为什么成立

每个非空序列只有一个确定的末尾元素。移除它得到前面已统计的较小和的序列，追加它则恢复原方案。

时间复杂度为 `O(nt)`，辅助空间为 `O(t)`。

### 边界条件

外层必须枚举总和。若外层枚举元素，会合并顺序不同的方案。

### Python 3 · 基础解

```python
class Solution:
    def combinationSum4(self, nums, target):
        dp = [1] + [0] * target
        for value in range(1, target + 1):
            dp[value] = sum(dp[value - x] for x in nums if x <= value)
        return dp[target]
```

## 将候选排序并在超过目标时停止枚举

先去掉大于 T 的数，再按从小到大的顺序枚举末项，遇到超过当前总和的数就停止。把空序列计作凑成零的一种方案。

按末项划分得到互不相交的方案组。删去末项 x 后恰好是和为 total−x 的任意序列，反向追加也总是有效。

时间为 O(n log n + nT)，辅助空间为 O(n+T)。只在候选全为正数时成立。有零或负数时可能无限追加抵消项，需要先限制长度。

### Python 3 · 对照解

```python
class Solution:
    def combinationSum4(self, nums, target):
        parts = sorted(x for x in nums if x <= target)
        dp = [1] + [0] * target
        for total in range(1, target + 1):
            count = 0
            for x in parts:
                if x > total:
                    break
                count += dp[total - x]
            dp[total] = count
        return dp[target]
```

## C++ 与 Java 的实现细节

枚举目标和，再枚举最后加入的数，区分排列顺序。子问题的计数可能超过最终题目承诺的范围，因此用宽整数累计并把每项封顶到 int 最大值。递推只有非负加法，封顶不会影响范围内的答案。时间 O(n·target)，空间 O(target)。

### C++

```cpp
class Solution {
public:
    int combinationSum4(vector<int>& nums, int target) {
        vector<int> dp(target + 1);
        dp[0] = 1;
        for (int i = 1; i <= target; i++) {
            long long total = 0;
            for (int x : nums)
                if (x <= i) total += dp[i - x];
            dp[i] = (int)min(total, (long long)INT_MAX);
        }
        return dp[target];
    }
};
```

### Java

```java
class Solution {
    public int combinationSum4(int[] nums, int target) {
        int[] dp = new int[target + 1];
        dp[0] = 1;
        for (int i = 1; i <= target; i++) {
            long total = 0;
            for (int x : nums)
                if (x <= i) total += dp[i - x];
            dp[i] = (int) Math.min(total, Integer.MAX_VALUE);
        }
        return dp[target];
    }
}
```

## 本地复核

基础解 通过 2 + 85 组、对照解 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
