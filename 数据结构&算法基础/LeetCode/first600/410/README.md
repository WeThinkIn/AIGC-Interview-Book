# 410. 分割数组的最大值

困难 · 算法 · [原题](https://leetcode.cn/problems/split-array-largest-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../409/README.md) · [下一题](../411/README.md)

把非负数组分为恰好 k 个连续非空子数组，让其中最大的子数组和最小。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/split-array-largest-sum/submissions/764048357/) | 35/35 | 2 ms | 81.57% | 19.1 MB | 89.25% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二分最大段和并贪心检查段数

在最大单项和全数组总和之间二分允许上限。按顺序尽量把元素装入当前段，超过上限才新开一段，统计所需最少段数。

### 为什么成立

元素非负，贪心的每段末端都不会早于其他合法划分对应的末端，因此段数最少。若段数不足 k，还可继续分割且不会增大段和。

时间复杂度为 `O(n log(S+1))，S 为元素总和`，辅助空间为 `O(1)`。

### 边界条件

只在超过上限时新开段。若允许负数，延长区间可能降低总和，这套检查就不成立。

### Python 3

```python
class Solution:
    def splitArray(self, nums, k):
        lo, hi = max(nums), sum(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            parts = 1
            total = 0
            for x in nums:
                if total + x > mid:
                    parts += 1
                    if parts > k:
                        break
                    total = 0
                total += x
            if parts <= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

## C++ 与 Java 的实现细节

每一段的和都不超过上限时，贪心尽量延长当前段就能最少分段。元素非负，多分几段不会增加最大和，因此能分为至多 k 段便可行。在最大元素到总和之间二分。总和为 S 时耗时 O(n log(S+2))，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int splitArray(vector<int>& nums, int k) {
        int lo = 0, hi = 0;
        for (int x : nums) {
            lo = max(lo, x);
            hi += x;
        }
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2, count = 1, sum = 0;
            for (int x : nums) {
                if (sum + x > mid) {
                    count++;
                    sum = 0;
                }
                sum += x;
            }
            if (count <= k)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
};
```

### Java

```java
class Solution {
    public int splitArray(int[] nums, int k) {
        int lo = 0, hi = 0;
        for (int x : nums) {
            lo = Math.max(lo, x);
            hi += x;
        }
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2, count = 1, sum = 0;
            for (int x : nums) {
                if (sum + x > mid) {
                    count++;
                    sum = 0;
                }
                sum += x;
            }
            if (count <= k)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
