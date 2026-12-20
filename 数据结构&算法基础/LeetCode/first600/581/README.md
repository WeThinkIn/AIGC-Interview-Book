# 581. 最短无序连续子数组

中等 · 算法 · [原题](https://leetcode.cn/problems/shortest-unsorted-continuous-subarray/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../580/README.md) · [下一题](../582/README.md)

找只需内部排序就能让整个数组有序的最短连续区间。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/shortest-unsorted-continuous-subarray/submissions/764148501/) | 307/307 | 8 ms | 75.24% | 20.1 MB | 98.46% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 双向扫描逆序对的最外端点

正向保留最大值，记录最后一个比它小的数。反向保留最小值，记录最左一个比它大的数。

### 为什么成立

所有逆序对的两个端点都必须位于要排序的区间。找到的左右界恰好包含这些端点，区间外没有任何逆序冲突，排好内部便已足够。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

相等的值允许相邻。正向扫描没有发现逆序时返回零。

### Python 3

```python
class Solution:
    def findUnsortedSubarray(self, nums):
        hi, lo = nums[0], nums[-1]
        end = -1
        start = 0
        for i, x in enumerate(nums):
            if x < hi:
                end = i
            else:
                hi = x
        if end < 0:
            return 0
        for i in range(len(nums) - 1, -1, -1):
            if nums[i] > lo:
                start = i
            else:
                lo = nums[i]
        return end - start + 1
```

## C++ 与 Java 的实现细节

从左向右维护前缀最大值，最后一个小于它的位置确定右界。反向用后缀最小值确定左界。全程没有逆序时直接返回零。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findUnsortedSubarray(vector<int>& nums) {
        int n = nums.size(), hi = INT_MIN, lo = INT_MAX, left = n, right = -1;
        for (int i = 0; i < n; i++) {
            int j = n - 1 - i;
            hi = max(hi, nums[i]);
            lo = min(lo, nums[j]);
            if (nums[i] < hi) right = i;
            if (nums[j] > lo) left = j;
        }
        return right < 0 ? 0 : right - left + 1;
    }
};
```

### Java

```java
class Solution {
    public int findUnsortedSubarray(int[] nums) {
        int n = nums.length, hi = Integer.MIN_VALUE, lo = Integer.MAX_VALUE, left = n, right = -1;
        for (int i = 0; i < n; i++) {
            int j = n - 1 - i;
            hi = Math.max(hi, nums[i]);
            lo = Math.min(lo, nums[j]);
            if (nums[i] < hi) right = i;
            if (nums[j] > lo) left = j;
        }
        return right < 0 ? 0 : right - left + 1;
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
