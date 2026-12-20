# 327. 区间和的个数

困难 · 算法 · [原题](https://leetcode.cn/problems/count-of-range-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../326/README.md) · [下一题](../328/README.md)

求元素和位于给定闭区间内的非空连续子数组数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/count-of-range-sum/submissions/764044681/) | 68/68 | 1317 ms | 88.46% | 42.6 MB | 57.05% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 统计落在指定值域中的历史前缀和

顺序扫描前缀和 s，在此前出现的前缀中查找数值介于 s−upper 和 s−lower 之间的个数。对前缀和离散化后，用树状数组维护频数。

### 为什么成立

每个非空子数组唯一对应一对先后出现的前缀和。把两者之差的限制移项，正好得到查询区间。先查询再插入可以保证起点早于终点。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

零前缀也要参与扫描。下边界用左插入点，上边界用右插入点，才能把两个端点都包括在内。

### Python 3

```python
from itertools import accumulate
from bisect import bisect_left, bisect_right


class Solution:
    def countRangeSum(self, nums, lower, upper):
        sums = list(accumulate(nums, initial=0))
        order = sorted(set(sums))
        positions = {v: i for i, v in enumerate(order, 1)}
        bit = [0] * (len(order) + 1)

        def query(i):
            total = 0
            while i:
                total += bit[i]
                i -= i & -i
            return total

        ans = 0
        for s in sums:
            hi = bisect_right(order, s - lower)
            lo = bisect_left(order, s - upper)
            ans += query(hi) - query(lo)
            i = positions[s]
            while i < len(bit):
                bit[i] += 1
                i += i & -i
        return ans
```

## C++ 与 Java 的实现细节

前缀和按原下标分治，合并前两边已经各自有序。针对左侧的每个起点，右侧两个单调指针分别找第一个不小于下界和第一个超过上界的位置。64 位前缀和避免溢出，时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
    int solve(vector<long long>& s, vector<long long>& tmp, int l, int r, int lo, int hi) {
        if (r - l <= 1) return 0;
        int mid = l + (r - l) / 2;
        int ans = solve(s, tmp, l, mid, lo, hi) + solve(s, tmp, mid, r, lo, hi);
        int a = mid, b = mid;
        for (int i = l; i < mid; i++) {
            while (a < r && s[a] - s[i] < lo)
                a++;
            while (b < r && s[b] - s[i] <= hi)
                b++;
            ans += b - a;
        }
        int i = l, j = mid;
        for (int k = l; k < r; k++)
            tmp[k] = (j == r || (i < mid && s[i] <= s[j])) ? s[i++] : s[j++];
        copy(tmp.begin() + l, tmp.begin() + r, s.begin() + l);
        return ans;
    }

public:
    int countRangeSum(vector<int>& nums, int lower, int upper) {
        int n = nums.size();
        vector<long long> s(n + 1), tmp(n + 1);
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        return solve(s, tmp, 0, n + 1, lower, upper);
    }
};
```

### Java

```java
class Solution {
    private int solve(long[] s, long[] tmp, int l, int r, int lo, int hi) {
        if (r - l <= 1) return 0;
        int mid = l + (r - l) / 2;
        int ans = solve(s, tmp, l, mid, lo, hi) + solve(s, tmp, mid, r, lo, hi);
        int a = mid, b = mid;
        for (int i = l; i < mid; i++) {
            while (a < r && s[a] - s[i] < lo)
                a++;
            while (b < r && s[b] - s[i] <= hi)
                b++;
            ans += b - a;
        }
        int i = l, j = mid;
        for (int k = l; k < r; k++)
            tmp[k] = (j == r || (i < mid && s[i] <= s[j])) ? s[i++] : s[j++];
        System.arraycopy(tmp, l, s, l, r - l);
        return ans;
    }
    public int countRangeSum(int[] nums, int lower, int upper) {
        int n = nums.length;
        long[] s = new long[n + 1];
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        return solve(s, new long[n + 1], 0, n + 1, lower, upper);
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
