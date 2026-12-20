# 486. 预测赢家

中等 · 算法 · [原题](https://leetcode.cn/problems/predict-the-winner/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../485/README.md) · [下一题](../487/README.md)

双方轮流从数组两端取数并累加，判断在最优策略下先手能否至少打平。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/predict-the-winner/submissions/764051995/) | 67/67 | 0 ms | 100.00% | 19 MB | 89.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 滚动维护当前玩家能取得的净胜分

定义区间状态为轮到的人相对另一方能得到的最大分差。选择一个端点后换对方行动，所得分差为该端点值减去剩余区间的状态。

### 为什么成立

每步合法行动只有左右两种，且对手也会让自己的分差最大。因此两种净收益的最大值准确表示最优策略。单元素区间的分差是该元素自身。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)`。

### 边界条件

左端点倒序、右端点正序更新一维表。最终分差为零时按题意先手也获胜。

### Python 3

```python
class Solution:
    def predictTheWinner(self, nums):
        dp = nums[:]
        for left in range(len(nums) - 2, -1, -1):
            dp[left] = nums[left]
            for right in range(left + 1, len(nums)):
                dp[right] = max(nums[left] - dp[right], nums[right] - dp[right - 1])
        return dp[-1] >= 0
```

## C++ 与 Java 的实现细节

区间状态表示当前玩家相对对手的最大净胜分。选择一端后轮次互换，所以要减去剩余区间的净胜分。按左端递减、右端递增更新一维数组，时间 O(n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool predictTheWinner(vector<int>& nums) {
        vector<int> dp = nums;
        for (int l = (int)nums.size() - 2; l >= 0; l--)
            for (int r = l + 1; r < nums.size(); r++)
                dp[r] = max(nums[l] - dp[r], nums[r] - dp[r - 1]);
        return dp.back() >= 0;
    }
};
```

### Java

```java
class Solution {
    public boolean predictTheWinner(int[] nums) {
        int[] dp = nums.clone();
        for (int l = nums.length - 2; l >= 0; l--)
            for (int r = l + 1; r < nums.length; r++)
                dp[r] = Math.max(nums[l] - dp[r], nums[r] - dp[r - 1]);
        return dp[nums.length - 1] >= 0;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
