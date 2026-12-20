# 300. 最长递增子序列

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-increasing-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../299/README.md) · [下一题](../301/README.md)

求原数组中严格递增子序列的最大长度，允许跳过元素。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764030679/) | 57/57 | 4 ms | 92.53% | 19.2 MB | 58.53% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每种长度只保存最小可能结尾

tails[i] 表示长度 i+1 的递增子序列可能拥有的最小结尾。新值更大时直接追加，否则二分查找第一个大于等于它的位置并替换。

### 为什么成立

相同长度下，结尾越小，未来能接上的元素就越多。替换点左边的结尾严格更小，因此新值确实可以构成该长度的子序列。替换不会破坏更长序列已经存在的事实。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

重复值应使用左边界。tails 中各位置可能来自不同的历史序列，它本身未必是原数组的一个子序列。

### Python 3

```python
from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums):
        tails = []
        for x in nums:
            if not tails or x > tails[-1]:
                tails.append(x)
            else:
                tails[bisect_left(tails, x)] = x
        return len(tails)
```

## C++ 与 Java 的实现细节

每个长度只保留可达到的最小末尾。二分找首个不小于当前值的位置替换，重复值不会增加严格递增长度。时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        vector<int> tail;
        tail.reserve(nums.size());
        for (int x : nums) {
            auto p = lower_bound(tail.begin(), tail.end(), x);
            if (p == tail.end())
                tail.push_back(x);
            else
                *p = x;
        }
        return tail.size();
    }
};
```

### Java

```java
class Solution {
    public int lengthOfLIS(int[] nums) {
        int[] tail = new int[nums.length];
        int n = 0;
        for (int x : nums) {
            int lo = 0, hi = n;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (tail[mid] < x)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            tail[lo] = x;
            if (lo == n)
                n++;
        }
        return n;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
