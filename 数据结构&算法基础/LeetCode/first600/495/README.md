# 495. 提莫攻击

简单 · 算法 · [原题](https://leetcode.cn/problems/teemo-attacking/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../494/README.md) · [下一题](../496/README.md)

给定按时间排列、持续时长相同的若干效果区间，求至少一个效果生效的总时长。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/teemo-attacking/submissions/764052339/) | 40/40 | 16 ms | 47.92% | 20.5 MB | 40.83% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/teemo-attacking/submissions/764160657/) | 40/40 | 9 ms | 89.43% | 20.3 MB | 99.59% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 由相邻起点间隔累计时间区间并集

每个起点只计算到本次效果结束或下次开始之中较早的位置。对末尾区间直接加上完整持续时间。

### 为什么成立

所有区间等长，较晚开始的区间也较晚结束。若发生重叠，把重叠部分留给下一段计数，就能将并集划分为互不重叠的连续部分。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

两个起点相同时前一段贡献为零。持续时间为零时总时长也为零。

### Python 3 · 基础解

```python
class Solution:
    def findPoisonedDuration(self, timeSeries, duration):
        if not timeSeries or duration == 0:
            return 0
        return duration + sum(
            min(duration, timeSeries[i] - timeSeries[i - 1])
            for i in range(1, len(timeSeries))
        )
```

## 把每次中毒视为半开区间，只累加新增尾部

记录此前覆盖到的结束时刻。每次攻击形成一个固定长度的半开区间，只把超过旧终点且不早于当前起点的部分加入答案。

攻击起点非递减且持续时间相同，新结束时刻也不会回退。与旧区间重合时旧终点以前的部分已计入，没有重合时整段都是新增时间。

时间为 O(n)，辅助空间为 O(1)。同一时刻的重复攻击不会重复计数，持续时间为零时结果也为零。

### Python 3 · 对照解

```python
class Solution:
    def findPoisonedDuration(self, timeSeries, duration):
        if not timeSeries:
            return 0
        end = timeSeries[0]
        total = 0
        for start in timeSeries:
            next_end = start + duration
            total += next_end - (start if start > end else end)
            end = next_end
        return total
```

## C++ 与 Java 的实现细节

每次攻击能独占的时间不超过持续时间，也不会超过与下一次攻击的间隔。最后一次单独贡献完整持续时间。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findPoisonedDuration(vector<int>& timeSeries, int duration) {
        int ans = duration;
        for (int i = 1; i < timeSeries.size(); i++)
            ans += min(duration, timeSeries[i] - timeSeries[i - 1]);
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findPoisonedDuration(int[] timeSeries, int duration) {
        int ans = duration;
        for (int i = 1; i < timeSeries.length; i++)
            ans += Math.min(duration, timeSeries[i] - timeSeries[i - 1]);
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
